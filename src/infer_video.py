"""
infer_video.py

Usage:
  python infer_video.py --video PATH_TO_VIDEO [--checkpoint PATH] [--output OUT.mp4] [--window 30] [--stride 1] [--threshold 0.5]

What it does:
  - Loads MoveNet extractor and the trained CNN+BiLSTM model
  - Extracts MoveNet 17-keypoint (51-d) per frame
  - Builds sliding windows of `window` frames, preprocesses and runs model
  - Assigns the window's predicted fall probability to the center frame
  - Overlays probabilities on the video and writes an output video + CSV

"""

import argparse
import os
import sys
from pathlib import Path

# ensure training module imports work when script runs inside training/
HERE = Path(__file__).parent.resolve()
sys.path.insert(0, str(HERE))

import cv2
import numpy as np
import torch
from tqdm import tqdm

from model import build_model
from prepare_data import MoveNetExtractor
from normalize import preprocess_sequence


def load_checkpoint(model, ckpt_path, device):
    # Try to use the safer weights_only option if available (newer PyTorch).
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    except TypeError:
        # Older torch versions don't support weights_only
        ckpt = torch.load(ckpt_path, map_location=device)

    # Handle multiple checkpoint dict formats used in this project
    state = None
    if isinstance(ckpt, dict):
        for key in ('model_state_dict', 'model_state', 'state_dict', 'model'):
            if key in ckpt:
                state = ckpt[key]
                break
        if state is None:
            # pick the largest dict-like entry if present
            candidates = [v for v in ckpt.values() if isinstance(v, dict)]
            if candidates:
                state = max(candidates, key=lambda d: len(d))
            else:
                state = ckpt
    else:
        state = ckpt

    # Attempt strict loading first, fall back to non-strict and report mismatches
    try:
        model.load_state_dict(state)
    except RuntimeError as e:
        print('Strict state_dict load failed:', e)
        print('Attempting non-strict load (missing/unexpected keys will be ignored).')
        model.load_state_dict(state, strict=False)
        model_keys = set(model.state_dict().keys())
        state_keys = set(state.keys()) if isinstance(state, dict) else set()
        missing = model_keys - state_keys
        unexpected = state_keys - model_keys
        print(f'Missing keys in checkpoint: {len(missing)}')
        if missing:
            print('  Sample missing keys:', list(missing)[:20])
        print(f'Unexpected keys in checkpoint: {len(unexpected)}')
        if unexpected:
            print('  Sample unexpected keys:', list(unexpected)[:20])

    return ckpt


def build_model_from_checkpoint(ckpt, fallback_model='cnn_bilstm', fallback_variant='default'):
    cfg = ckpt.get('config', {}) if isinstance(ckpt, dict) else {}
    model_type = cfg.get('model_type', fallback_model)
    variant = cfg.get('variant', fallback_variant)
    return build_model(variant, model_type), model_type, variant


UPPER_BODY_KEYPOINTS = [0, 1, 2, 3, 4, 5, 6, 9, 10]  # nose, eyes, ears, shoulders, wrists

def upper_body_visible(frame_51, conf_thresh=0.3, min_visible=4):
    kp = frame_51.reshape(17, 3)
    visible = np.sum(kp[UPPER_BODY_KEYPOINTS, 2] >= conf_thresh)
    return visible >= min_visible


def smooth_probs(probs, window=5):
    if window <= 1:
        return probs
    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(probs, kernel, mode='same')


def apply_consecutive_filter(binary, min_consecutive=3):
    if min_consecutive <= 1:
        return binary
    result = binary.copy()
    n = len(binary)
    start = 0
    while start < n:
        if not binary[start]:
            start += 1
            continue
        end = start
        while end < n and binary[end]:
            end += 1
        length = end - start
        if length < min_consecutive:
            result[start:end] = False
        start = end
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--video', required=True, help='path to input video')
    p.add_argument('--checkpoint', default=str(HERE / 'checkpoints' / 'cnn_bilstm_fall_best.pth'))
    p.add_argument('--movenet', default=None, help='optional MoveNet tflite path')
    p.add_argument('--output', default=None, help='output annotated video path')
    p.add_argument('--csv', default=None, help='output CSV path (frame,prob)')
    p.add_argument('--window', type=int, default=30, help='temporal window length')
    p.add_argument('--stride', type=int, default=1, help='sliding stride for windows')
    p.add_argument('--threshold', type=float, default=0.5, help='fall probability threshold for overlay')
    p.add_argument('--smooth_window', type=int, default=5, help='probability smoothing window length')
    p.add_argument('--min_consecutive', type=int, default=3, help='minimum consecutive fall frames to keep prediction')
    p.add_argument('--upper_conf_thresh', type=float, default=0.3, help='upper-body keypoint confidence threshold')
    p.add_argument('--upper_min_visible', type=int, default=4, help='minimum visible upper-body keypoints to consider person visible')
    p.add_argument('--upper_prob_factor', type=float, default=0.2, help='probability reduction factor when upper body is not visible')
    args = p.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print('Video not found:', video_path)
        return

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Device:', device)

    # Load MoveNet
    movenet_path = args.movenet if args.movenet else None
    try:
        extractor = MoveNetExtractor(model_path=movenet_path) if movenet_path else MoveNetExtractor()
    except Exception as e:
        print('Failed to load MoveNet:', e)
        return

    # Build model and load checkpoint
    if not Path(args.checkpoint).exists():
        print('Checkpoint not found:', args.checkpoint)
        return
    print('Loading checkpoint:', args.checkpoint)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model, model_type, variant = build_model_from_checkpoint(ckpt, 'cnn_bilstm', 'default')
    print(f'Using model_type={model_type}, variant={variant}')
    model.to(device)
    load_checkpoint(model, args.checkpoint, device)
    model.eval()

    # Video I/O
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print('Cannot open video')
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = args.output if args.output else str(video_path.with_name(video_path.stem + '_annotated.mp4'))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    csv_path = args.csv if args.csv else str(video_path.with_name(video_path.stem + '_preds.csv'))

    window = args.window
    stride = args.stride
    threshold = args.threshold

    # Extract keypoints for all frames (keep in memory)
    print('Extracting keypoints from video...')
    kp_list = []  # index 0 -> frame 1
    frames = []
    ret = True
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame.copy())
        kp = extractor.extract(frame)
        kp_list.append(kp)
    cap.release()

    total_frames = len(kp_list)
    print(f'Frames: {total_frames}, Window: {window}, Stride: {stride}')

    # For each sliding window compute prediction; assign to center frame index
    probs = np.zeros((total_frames,), dtype=np.float32)  # fall prob per frame
    counts = np.zeros((total_frames,), dtype=np.int32)   # to average if multiple windows map same frame

    indices = list(range(0, max(1, total_frames - window + 1), stride)) if total_frames >= window else [0]

    batch_inputs = []
    batch_centers = []
    BATCH = 32

    for start in tqdm(indices, desc='Building windows'):
        window_kp = np.stack(kp_list[start:start+window], axis=0)  # shape (window,51)
        proc = preprocess_sequence(window_kp, target_len=window)
        batch_inputs.append(proc)
        center_idx = start + window // 2
        batch_centers.append(center_idx)

        if len(batch_inputs) >= BATCH:
            inp = np.stack(batch_inputs, axis=0)  # [B, T, 51]
            inp_t = torch.from_numpy(inp).float().to(device)
            with torch.no_grad():
                out = model.predict_proba(inp_t)
            fall_probs = out[:, 1].cpu().numpy()
            for c, p in zip(batch_centers, fall_probs):
                probs[c] += p
                counts[c] += 1
            batch_inputs = []
            batch_centers = []

    # remaining
    if batch_inputs:
        inp = np.stack(batch_inputs, axis=0)
        inp_t = torch.from_numpy(inp).float().to(device)
        with torch.no_grad():
            out = model.predict_proba(inp_t)
        fall_probs = out[:, 1].cpu().numpy()
        for c, p in zip(batch_centers, fall_probs):
            probs[c] += p
            counts[c] += 1

    # average
    nonzero = counts > 0
    probs[nonzero] = probs[nonzero] / counts[nonzero]

    # For frames without any window mapping (edges when total_frames < window), fill using nearest averaged value
    if not nonzero.all():
        last = 0.0
        for i in range(total_frames):
            if counts[i] > 0:
                last = probs[i]
            else:
                probs[i] = last

    # If upper body is not visible, reduce fall probability to avoid false positives
    visible_mask = np.array([
        upper_body_visible(kp, conf_thresh=args.upper_conf_thresh, min_visible=args.upper_min_visible)
        for kp in kp_list
    ], dtype=bool)
    probs[~visible_mask] *= args.upper_prob_factor

    # Smooth the frame-level probabilities to remove short spikes
    probs = smooth_probs(probs, window=args.smooth_window)

    # Apply a consecutive-frame rule: only keep fall predictions that last long enough
    fall_binary = probs >= threshold
    fall_binary = apply_consecutive_filter(fall_binary, min_consecutive=args.min_consecutive)

    # Write annotated video and CSV
    import csv
    with open(csv_path, 'w', newline='', encoding='utf-8') as cf:
        writer_csv = csv.writer(cf)
        writer_csv.writerow(['frame', 'fall_prob', 'fall_label'])
        for i, frame in enumerate(tqdm(frames, desc='Writing output')):
            prob = float(probs[i])
            label = 'FALL' if fall_binary[i] else 'ADL'
            color = (0, 0, 255) if fall_binary[i] else (0, 255, 0)
            # overlay
            txt = f"{label} {prob:.3f}"
            cv2.putText(frame, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
            # optional: draw small bar
            cv2.rectangle(frame, (10, 40), (10 + int(prob*200), 60), color, -1)
            writer.write(frame)
            writer_csv.writerow([i+1, f"{prob:.6f}", label])

    writer.release()
    print('Annotated video saved to:', out_path)
    print('CSV saved to:', csv_path)


if __name__ == '__main__':
    main()
