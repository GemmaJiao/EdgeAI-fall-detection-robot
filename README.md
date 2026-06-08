# EdgeAI ROS Fall Detection Robot

EdgeAI is an edge-computing fall-detection and person-following robot project for indoor assisted-care scenarios. The system runs on a ROSMASTER R2 robot with a Raspberry Pi 4B, ROS1 Melodic, an Astra Pro+ RGB-D camera, and an A1 LiDAR.

The robot estimates human pose with TensorFlow MoveNet SinglePose Lightning INT8, tracks a moving person, follows the target at approximately 2 m, detects falls from MoveNet keypoint sequences with a CNN + BiLSTM model, applies LiDAR-based safety arbitration, and sends local or LAN alerts when a fall is detected.

## Main Features

- Local edge inference without cloud dependency.
- TensorFlow Lite INT8 MoveNet pose estimation.
- CNN + BiLSTM keypoint-sequence fall detector.
- RGB-D distance estimation for 2 m following.
- LiDAR safety arbitration before publishing velocity commands.
- ROS topic integration for camera, LiDAR, robot base, and status outputs.
- Local and LAN-based fall alerts.

## Project Structure

```text
EdgeAI/
├── config/
│   └── config.yaml
├── docs/
│   ├── assets/
│   │   ├── fall.jpg
│   │   ├── frame.jpg
│   │   ├── stand.jpg
│   │   └── walk.jpg
│   ├── actual_model_comparison_data.csv
│   ├── project_report.pdf
│   ├── project_report.tex
│   └── training_dataset_b_frame_data.csv
├── models/
│   ├── cnn_bilstm_fall_best.pth
│   ├── cnn_bilstm_fall_int8.onnx
│   ├── cnn_bilstm_model_info.json
│   └── movenet_lightning_int8.tflite
├── scripts/
│   ├── lan_alert_receiver.py
│   └── test_network_alert.py
├── src/
│   ├── alert_manager.py
│   ├── distance_estimator.py
│   ├── fall_detector.py
│   ├── infer_video.py
│   ├── main_integration.py
│   ├── person_detector.py
│   ├── tracking_controller.py
│   └── utils.py
├── training/
│   ├── dataset.py
│   ├── export_onnx.py
│   ├── model.py
│   ├── normalize.py
│   ├── prepare_data.py
│   └── train.py
├── README.md
└── requirements_rpi.txt
```

## Runtime Platform

| Component | Configuration |
| --- | --- |
| Mobile platform | ROSMASTER R2 |
| Main board | Raspberry Pi 4B |
| Middleware | ROS1 Melodic |
| RGB-D sensor | Astra Pro+ |
| Safety sensor | A1 LiDAR |
| Pose model | MoveNet SinglePose Lightning INT8 TFLite |
| Fall model | CNN + BiLSTM INT8 ONNX |
| Training GPU | NVIDIA GeForce RTX 3070 |

## Raspberry Pi Startup Workflow

Run the robot with five terminals on the Raspberry Pi.

```bash
# Terminal 1: ROS master
source /opt/ros/melodic/setup.bash
roscore

# Terminal 2: mobile base
source /opt/ros/melodic/setup.bash
export R2_WS=~/ROS/R2/yahboomcar_ws
source $R2_WS/devel/setup.bash
roslaunch yahboomcar_bringup bringup.launch

# Terminal 3: Astra Pro+ camera
source /opt/ros/melodic/setup.bash
export R2_WS=~/ROS/R2/yahboomcar_ws
source $R2_WS/devel/setup.bash
roslaunch astra_camera astraproplus.launch

# Terminal 4: A1 LiDAR
roslaunch rplidar_ros rplidar.launch

# Terminal 5: EdgeAI runtime
cd ~/EdgeAIProject
source .venv/bin/activate
python3 src/main_integration.py
```

## Installation on Raspberry Pi

```bash
cd ~/EdgeAIProject
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements_rpi.txt
```

Check `config/config.yaml` before running the system. Important fields include camera topics, depth topics, `/cmd_vel`, model paths, fall confidence thresholds, target following distance, and alert settings.

## Training and Export

The fall detector is trained from MoveNet keypoint sequences with shape `[T, 51]`, where each frame contains 17 keypoints and each keypoint has `(y, x, confidence)`.

Typical workflow:

```bash
python training/prepare_data.py
python training/train.py
python training/export_onnx.py
```

The deployed model is:

```text
models/cnn_bilstm_fall_int8.onnx
```

The MoveNet model is:

```text
models/movenet_lightning_int8.tflite
```

## Report

The IEEE-style project report is available at:

```text
docs/project_report.pdf
```

The LaTeX source is:

```text
docs/project_report.tex
```

## GitHub Upload Steps

This directory is currently prepared as a clean project folder. To upload it to GitHub:

1. Open PowerShell in the project root.

```powershell
cd E:\PythonProgram\EdgeAI
```

2. Initialize Git.

```powershell
git init
```

3. Check the files that will be committed.

```powershell
git status
```

4. Add all project files.

```powershell
git add .
```

5. Create the first commit.

```powershell
git commit -m "Initial EdgeAI fall detection robot project"
```

6. Create a new empty repository on GitHub.

Recommended repository name:

```text
edgeai-ros-fall-detection-robot
```

Do not initialize the GitHub repository with a README, license, or `.gitignore`, because this local project already contains them.

7. Connect the local repository to GitHub.

```powershell
git remote add origin https://github.com/<your-username>/edgeai-ros-fall-detection-robot.git
```

8. Rename the main branch if needed.

```powershell
git branch -M main
```

9. Push the project.

```powershell
git push -u origin main
```

10. If GitHub asks for authentication, use GitHub login in the browser or a personal access token.

## Notes for Large Files

All remaining model files are below GitHub's 100 MB single-file limit. If future models exceed that limit, use Git LFS:

```powershell
git lfs install
git lfs track "*.pth"
git lfs track "*.onnx"
git add .gitattributes
git add models/
git commit -m "Track model files with Git LFS"
```

## License

Add a license before public release if the repository will be shared outside the project team.
