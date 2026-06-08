#!/usr/bin/env python3
"""English documentation."""

import numpy as np 
import cv2 
from pathlib import Path 
import json 
import time 


# English note.
_MEAN =np .array ([0.485 ,0.456 ,0.406 ],dtype =np .float32 )
_STD =np .array ([0.229 ,0.224 ,0.225 ],dtype =np .float32 )
_INPUT_SIZE =224 


def _preprocess_image (crop_bgr :np .ndarray )->np .ndarray :
    """English documentation."""
    img =cv2 .resize (crop_bgr ,(_INPUT_SIZE ,_INPUT_SIZE ),interpolation =cv2 .INTER_LINEAR )
    img =img [:,:,::-1 ].astype (np .float32 )/255.0 # BGR→RGB, [0,1]
    img =(img -_MEAN )/_STD # English note.
    img =img .transpose (2 ,0 ,1 )[np .newaxis ]# HWC→NCHW (1,3,224,224)
    return np .ascontiguousarray (img )


class FallDetector :
    """English documentation."""

    def __init__ (self ,model_path :str =None ,
    confidence_threshold :float =0.7 ,
    model_format :str ='onnx'):
        """English documentation."""
        if model_path is None :
            default =Path (__file__ ).parent .parent /'models'/'mobilenetv2_fall.onnx'
            model_path =str (default )

        self .model_path =str (model_path )
        self .confidence_threshold =confidence_threshold 

        # English note.
        info_path =Path (model_path ).parent /'mobilenetv2_model_info.json'
        if info_path .exists ():
            with open (info_path )as f :
                self ._info =json .load (f )
            print ("English message.")

        self ._smooth_prob =0.0 
        self ._smoothing =0.6 # English note.

        self ._ort_session =None 
        self ._load_model ()

        # ------------------------------------------------------------------
    def _load_model (self ):
        path =Path (self .model_path )
        if not path .exists ():
            raise FileNotFoundError (
            "English message."
            "English message."
            )
        try :
            import onnxruntime as ort 
        except ImportError :
            raise ImportError (
            "English message."
            "English message."
            )

        sess_opts =ort .SessionOptions ()
        sess_opts .intra_op_num_threads =4 
        sess_opts .inter_op_num_threads =1 
        sess_opts .graph_optimization_level =ort .GraphOptimizationLevel .ORT_ENABLE_ALL 

        self ._ort_session =ort .InferenceSession (
        str (path ),
        sess_options =sess_opts ,
        providers =['CPUExecutionProvider'],
        )
        size_mb =path .stat ().st_size /1024 /1024 
        print ("English message.")
        print ("English message.")

        # ------------------------------------------------------------------
    def detect (self ,person_crop_bgr :np .ndarray )->tuple :
        """English documentation."""
        try :
            if person_crop_bgr is None or person_crop_bgr .size ==0 :
                return False ,0.0 

            inp =_preprocess_image (person_crop_bgr )# (1,3,224,224)

            logits =self ._ort_session .run (
            ['logits'],{'image':inp }
            )[0 ][0 ]# (2,)

            # Softmax
            e =np .exp (logits -logits .max ())
            fall_prob =float (e [1 ]/e .sum ())# class 1 = fall

            # English note.
            self ._smooth_prob =(self ._smoothing *fall_prob +
            (1 -self ._smoothing )*self ._smooth_prob )

            is_fall =self ._smooth_prob >self .confidence_threshold 
            return bool (is_fall ),float (self ._smooth_prob )

        except Exception as e :
            print ("English message.")
            import traceback ;traceback .print_exc ()
            return False ,0.0 

            # ------------------------------------------------------------------
    @staticmethod 
    def crop_person (frame_bgr :np .ndarray ,bbox ,padding :float =0.1 )->np .ndarray :
        """English documentation."""
        h ,w =frame_bgr .shape [:2 ]
        x1 ,y1 ,x2 ,y2 =[int (v )for v in bbox ]
        pw =int ((x2 -x1 )*padding )
        ph =int ((y2 -y1 )*padding )
        x1 ,y1 =max (0 ,x1 -pw ),max (0 ,y1 -ph )
        x2 ,y2 =min (w ,x2 +pw ),min (h ,y2 +ph )
        return frame_bgr [y1 :y2 ,x1 :x2 ]

    def reset (self ):
        """English documentation."""
        self ._smooth_prob =0.0 


        # ══════════════════════════════════════════════════════════════════════════════
        # English note.
        # ══════════════════════════════════════════════════════════════════════════════

        # English note.
_KP_LEFT_HIP =11 
_KP_RIGHT_HIP =12 
_KP_LEFT_SHOULDER =5 
_KP_RIGHT_SHOULDER =6 


def _interp_low_conf (seq :np .ndarray ,conf_thresh :float =0.3 )->np .ndarray :
    """English documentation."""
    T =seq .shape [0 ]
    result =seq .copy ()
    for kp_idx in range (17 ):
        y_col ,x_col ,c_col =kp_idx *3 ,kp_idx *3 +1 ,kp_idx *3 +2 
        conf =result [:,c_col ]
        bad =np .where (conf <conf_thresh )[0 ]
        good =np .where (conf >=conf_thresh )[0 ]
        if len (good )==0 :
            result [:,y_col ]=0.0 
            result [:,x_col ]=0.0 
        elif len (bad )>0 :
            result [:,y_col ]=np .interp (np .arange (T ),good ,result [good ,y_col ])
            result [:,x_col ]=np .interp (np .arange (T ),good ,result [good ,x_col ])
    return result 


def _normalize_hip_torso (seq :np .ndarray )->np .ndarray :
    """English documentation."""
    T =seq .shape [0 ]
    result =seq .copy ()

    # English note.
    for t in range (T ):
        kp =result [t ].reshape (17 ,3 )# (17, 3)：[y, x, conf]
        hip_center =(kp [_KP_LEFT_HIP ,:2 ]+kp [_KP_RIGHT_HIP ,:2 ])/2.0 
        kp [:,:2 ]-=hip_center # English note.
        result [t ]=kp .reshape (-1 )

        # English note.
    lengths =[]
    for t in range (T ):
        kp =result [t ].reshape (17 ,3 )
        hip_c =(kp [_KP_LEFT_HIP ,:2 ]+kp [_KP_RIGHT_HIP ,:2 ])/2.0 
        sh_c =(kp [_KP_LEFT_SHOULDER ,:2 ]+kp [_KP_RIGHT_SHOULDER ,:2 ])/2.0 
        lengths .append (float (np .linalg .norm (sh_c -hip_c )))
    scale =float (np .median (lengths ))
    if scale <1e-6 :
        scale =1.0 # English note.
    for t in range (T ):
        kp =result [t ].reshape (17 ,3 )
        kp [:,:2 ]/=scale 
        result [t ]=kp .reshape (-1 )

    return result 


def _smooth_keypoints (seq :np .ndarray ,window :int =5 )->np .ndarray :
    """English documentation."""
    T =seq .shape [0 ]
    if T <window :
        return seq # English note.

    result =seq .copy ()
    coord_cols =[]
    for kp_idx in range (17 ):
        coord_cols +=[kp_idx *3 ,kp_idx *3 +1 ]# English note.

    try :
        from scipy .signal import savgol_filter 
        for col in coord_cols :
            result [:,col ]=savgol_filter (seq [:,col ],window_length =window ,polyorder =2 )
    except ImportError :
    # English note.
        kernel =np .ones (window ,dtype =np .float32 )/window 
        for col in coord_cols :
            result [:,col ]=np .convolve (seq [:,col ],kernel ,mode ='same')

    return result 


def _align_length (seq :np .ndarray ,target_len :int =30 )->np .ndarray :
    """English documentation."""
    T =seq .shape [0 ]
    if T >=target_len :
        start =(T -target_len )//2 
        return seq [start :start +target_len ]
    else :
        pad =seq [-1 :].repeat (target_len -T ,axis =0 )
        return np .concatenate ([seq ,pad ],axis =0 )


class KeypointFallDetector :
    """English documentation."""

    def __init__ (self ,
    model_path :str =None ,
    confidence_threshold :float =0.7 ,
    smoothing :float =0.6 ,
    target_len :int =30 ):
        """English documentation."""
        if model_path is None :
            model_path =str (
            Path (__file__ ).parent .parent /'models'/'cnn_bilstm_fall_int8.onnx'
            )
        self .model_path =str (model_path )
        self .confidence_threshold =confidence_threshold 
        self .smoothing =smoothing 
        self .target_len =target_len 

        self ._smooth_prob =0.0 # English note.
        self ._ort_session =None 
        self .last_total_latency_ms =0.0 
        self .last_preprocess_latency_ms =0.0 
        self .last_model_latency_ms =0.0 

        # English note.
        info_path =Path (model_path ).parent /'cnn_bilstm_model_info.json'
        if info_path .exists ():
            with open (info_path ,encoding ='utf-8')as f :
                self ._info =json .load (f )
            print ("English message.")
        else :
            self ._info ={}

        self ._load_model ()

        # ------------------------------------------------------------------
    def _load_model (self ):
        path =Path (self .model_path )
        if not path .exists ():
            raise FileNotFoundError (
            "English message."
            "English message."
            "English message."
            )
        try :
            import onnxruntime as ort 
        except ImportError :
            raise ImportError ("English message.")

        opts =ort .SessionOptions ()
        opts .intra_op_num_threads =4 # English note.
        opts .inter_op_num_threads =1 
        opts .graph_optimization_level =ort .GraphOptimizationLevel .ORT_ENABLE_ALL 

        self ._ort_session =ort .InferenceSession (
        str (path ),
        sess_options =opts ,
        providers =['CPUExecutionProvider'],
        )
        size_mb =path .stat ().st_size /1024 /1024 
        print ("English message.")
        print ("English message.")

        # ------------------------------------------------------------------
    def detect (self ,keypoint_seq :np .ndarray )->tuple :
        """English documentation."""
        try :
            total_start =time .perf_counter ()
            if keypoint_seq is None or keypoint_seq .shape [0 ]<10 :
            # English note.
                return False ,0.0 

            seq =keypoint_seq .astype (np .float32 )

            # English note.
            preprocess_start =time .perf_counter ()
            seq =_interp_low_conf (seq )# English note.
            seq =_normalize_hip_torso (seq )# English note.
            seq =_smooth_keypoints (seq )# English note.
            seq =_align_length (seq ,self .target_len )# English note.
            self .last_preprocess_latency_ms =(
            time .perf_counter ()-preprocess_start 
            )*1000.0 

            # English note.
            inp =seq [np .newaxis ]# (1, 30, 51)
            model_start =time .perf_counter ()
            logits =self ._ort_session .run (
            ['logits'],{'keypoints':inp }
            )[0 ][0 ]# (2,)
            self .last_model_latency_ms =(
            time .perf_counter ()-model_start 
            )*1000.0 

            # English note.
            e =np .exp (logits -logits .max ())
            fall_prob =float (e [1 ]/e .sum ())# class 1 = fall

            # English note.
            self ._smooth_prob =(self .smoothing *fall_prob +
            (1 -self .smoothing )*self ._smooth_prob )

            is_fall =self ._smooth_prob >self .confidence_threshold 
            self .last_total_latency_ms =(
            time .perf_counter ()-total_start 
            )*1000.0 
            return bool (is_fall ),float (self ._smooth_prob )

        except Exception as e :
            print ("English message.")
            import traceback ;traceback .print_exc ()
            return False ,0.0 

            # ------------------------------------------------------------------
    def reset (self ):
        """English documentation."""
        self ._smooth_prob =0.0 


        # ------------------------------------------------------------------
if __name__ =='__main__':
    import os 
    model_p =os .path .join (os .path .dirname (__file__ ),'..','models','mobilenetv2_fall.onnx')
    detector =FallDetector (model_path =model_p ,confidence_threshold =0.7 )

    dummy_crop =np .random .randint (0 ,255 ,(200 ,100 ,3 ),dtype =np .uint8 )
    for i in range (5 ):
        is_fall ,conf =detector .detect (dummy_crop )
        print (f"frame {i}: is_fall={is_fall}, conf={conf:.3f}")
    print ("English message.")
