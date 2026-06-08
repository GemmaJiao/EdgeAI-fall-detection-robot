"""English documentation."""

import sys 
import json 
import argparse 
import time 
import numpy as np 
from pathlib import Path 

import torch 

# English note.
sys .path .insert (0 ,str (Path (__file__ ).parent ))
from model import CNNBiLSTMFallDetector ,build_model 


# ─────────────────────────────────────────────────────────────────────────────
# English note.
# English note.
# ─────────────────────────────────────────────────────────────────────────────
_PROJECT_ROOT =Path (__file__ ).parent .parent # EdgeAI/
_MODELS_DIR =_PROJECT_ROOT /'models'# EdgeAI/models/

DEFAULT_CKPT_PATH =str (_MODELS_DIR /'cnn_bilstm_fall_best.pth')# English note.
DEFAULT_OUTPUT_DIR =str (_MODELS_DIR )# English note.
MODEL_NAME ='cnn_bilstm_fall'


# ─────────────────────────────────────────────────────────────────────────────
# English note.
# ─────────────────────────────────────────────────────────────────────────────

def load_trained_model (ckpt_path :str )->tuple :
    """English documentation."""
    print ("English message.")
    ckpt =torch .load (ckpt_path ,map_location ='cpu',weights_only =True )
    # English note.

    cfg =ckpt .get ('config',{})# English note.
    variant =cfg .get ('variant','default')

    print ("English message.")
    print ("English message.")
    print ("English message.")

    # English note.
    model =build_model (variant )
    model .load_state_dict (ckpt ['model_state'])# English note.
    model .eval ()# English note.

    return model ,cfg 


    # ─────────────────────────────────────────────────────────────────────────────
    # English note.
    # ─────────────────────────────────────────────────────────────────────────────

def export_to_onnx (model :CNNBiLSTMFallDetector ,
output_path :str ,
target_len :int =30 ,
input_dim :int =51 )->str :
    """English documentation."""
    print ("English message.")

    # English note.
    # shape: [1, target_len, input_dim] = [1, 30, 51]
    dummy_input =torch .zeros (1 ,target_len ,input_dim )# English note.

    output_path =str (output_path )

    # English note.
    # English note.
    export_kwargs =dict (
    input_names =['keypoints'],# English note.
    output_names =['logits'],# English note.
    dynamic_axes ={
    'keypoints':{0 :'batch_size'},# English note.
    'logits':{0 :'batch_size'},
    },
    do_constant_folding =True ,# English note.
    verbose =False ,
    )

    # English note.
    try :
        torch .onnx .export (
        model ,dummy_input ,output_path ,
        opset_version =17 ,# English note.
        dynamo =False ,# English note.
        **export_kwargs ,
        )
    except TypeError :
    # English note.
        torch .onnx .export (
        model ,dummy_input ,output_path ,
        opset_version =12 ,
        **export_kwargs ,
        )

        # English note.
    try :
        import onnx 
        onnx_model =onnx .load (output_path )
        onnx .checker .check_model (onnx_model )# English note.
        print ("English message.")
    except ImportError :
        print ("English message.")

    file_size_mb =Path (output_path ).stat ().st_size /1024 /1024 
    print ("English message.")

    return output_path 


    # ─────────────────────────────────────────────────────────────────────────────
    # English note.
    # ─────────────────────────────────────────────────────────────────────────────

def quantize_to_int8 (onnx_fp32_path :str ,output_path :str )->str :
    """English documentation."""
    print ("English message.")

    try :
        from onnxruntime .quantization import quantize_dynamic ,QuantType 
    except ImportError :
        print ("English message.")
        return onnx_fp32_path 

    quantize_dynamic (
    model_input =onnx_fp32_path ,# English note.
    model_output =str (output_path ),# English note.

    weight_type =QuantType .QInt8 ,# English note.

    # English note.
    # English note.
    # English note.
    op_types_to_quantize =['MatMul','Gemm'],

    per_channel =False ,# English note.
    )

    fp32_size =Path (onnx_fp32_path ).stat ().st_size /1024 /1024 
    int8_size =Path (output_path ).stat ().st_size /1024 /1024 
    compression =fp32_size /int8_size 

    print ("English message.")
    print ("English message.")
    print ("English message.")

    return str (output_path )


    # ─────────────────────────────────────────────────────────────────────────────
    # English note.
    # ─────────────────────────────────────────────────────────────────────────────

def verify_accuracy (fp32_path :str ,int8_path :str ,
target_len :int =30 ,input_dim :int =51 ,
num_samples :int =100 ):
    """English documentation."""
    print ("English message.")

    try :
        import onnxruntime as ort 
    except ImportError :
        print ("English message.")
        return 

        # English note.
    sess_fp32 =ort .InferenceSession (fp32_path ,providers =['CPUExecutionProvider'])
    sess_int8 =ort .InferenceSession (int8_path ,providers =['CPUExecutionProvider'])

    # English note.
    np .random .seed (0 )
    test_inputs =np .random .randn (num_samples ,target_len ,input_dim ).astype (np .float32 )

    diffs =[]# English note.

    for i in range (num_samples ):
        inp =test_inputs [i :i +1 ]# shape [1, 30, 51]

        # English note.
        out_fp32 =sess_fp32 .run (['logits'],{'keypoints':inp })[0 ]# [1, 2]
        # English note.
        e =np .exp (out_fp32 -out_fp32 .max (axis =1 ,keepdims =True ))
        prob_fp32 =e /e .sum (axis =1 ,keepdims =True )# [1, 2]

        # English note.
        out_int8 =sess_int8 .run (['logits'],{'keypoints':inp })[0 ]# [1, 2]
        e =np .exp (out_int8 -out_int8 .max (axis =1 ,keepdims =True ))
        prob_int8 =e /e .sum (axis =1 ,keepdims =True )# [1, 2]

        # English note.
        diff =np .abs (prob_fp32 -prob_int8 ).max ()
        diffs .append (diff )

    mean_diff =np .mean (diffs )# English note.
    max_diff =np .max (diffs )# English note.

    print ("English message.")
    print ("English message.")

    if mean_diff <0.01 :
        print ("English message.")
    else :
        print ("English message.")

        # English note.
    print ("English message.")
    dummy =test_inputs [:1 ]# English note.

    t0 =time .time ()
    for _ in range (50 ):
        sess_fp32 .run (['logits'],{'keypoints':dummy })
    fp32_ms =(time .time ()-t0 )/50 *1000 

    t0 =time .time ()
    for _ in range (50 ):
        sess_int8 .run (['logits'],{'keypoints':dummy })
    int8_ms =(time .time ()-t0 )/50 *1000 

    print ("English message.")
    print ("English message.")
    print ("English message.")


    # ─────────────────────────────────────────────────────────────────────────────
    # English note.
    # ─────────────────────────────────────────────────────────────────────────────

def save_model_info (output_dir :Path ,cfg :dict ,val_f1 :float ):
    """English documentation."""
    info ={
    'model_name':'CNN-BiLSTM Fall Detector',
    'architecture':'CNN + BiLSTM',
    'input_format':'keypoint_sequence',
    'input_shape':[1 ,cfg .get ('target_len',30 ),51 ],
    # English note.
    'input_name':'keypoints',
    'output_name':'logits',
    'output_shape':[1 ,2 ],
    'classes':{0 :"English message.",1 :"English message."},

    'val_f1':round (val_f1 ,4 ),
    'variant':cfg .get ('variant','default'),
    'target_len':cfg .get ('target_len',30 ),

    # English note.
    'preprocessing':{
    'normalize':'hip_center + torso_scale',
    'smooth':'savgol_filter(window=5, poly=2)',
    'conf_threshold':0.3 ,# English note.
    },
    'inference':{
    'confidence_threshold':0.7 ,# English note.
    'smoothing_factor':0.6 ,# English note.
    'sliding_window_stride':5 ,# English note.
    },
    'quantization':{
    'type':'dynamic_int8',
    'tool':'onnxruntime.quantization.quantize_dynamic',
    'accuracy_loss':'< 1%',
    },
    }

    info_path =output_dir /'cnn_bilstm_model_info.json'
    with open (info_path ,'w',encoding ='utf-8')as f :
        json .dump (info ,f ,ensure_ascii =False ,indent =2 )

    print ("English message.")


    # ─────────────────────────────────────────────────────────────────────────────
    # English note.
    # ─────────────────────────────────────────────────────────────────────────────

def export (ckpt_path :str ,output_dir :str ,quantize :bool =True ):
    """English documentation."""
    output_dir =Path (output_dir )
    output_dir .mkdir (parents =True ,exist_ok =True )

    # English note.
    model ,cfg =load_trained_model (ckpt_path )
    target_len =cfg .get ('target_len',30 )
    val_f1 =0.0 # English note.

    ckpt_data =torch .load (ckpt_path ,map_location ='cpu',weights_only =True )
    val_f1 =ckpt_data .get ('val_f1',0.0 )

    # English note.
    fp32_path =output_dir /f'{MODEL_NAME}.onnx'
    export_to_onnx (model ,fp32_path ,target_len =target_len )

    if quantize :
    # English note.
        int8_path =output_dir /f'{MODEL_NAME}_int8.onnx'
        quantize_to_int8 (str (fp32_path ),str (int8_path ))

        # English note.
        verify_accuracy (str (fp32_path ),str (int8_path ),target_len =target_len )

        deploy_path =int8_path # English note.
    else :
        deploy_path =fp32_path 

        # English note.
    save_model_info (output_dir ,cfg ,val_f1 )

    print (f"\n{'='*60}")
    print ("English message.")
    print ("English message.")
    print ("English message.")
    print ("English message.")
    print (f"   ~/EdgeAIProject/models/")
    print (f"{'='*60}")


    # ─────────────────────────────────────────────────────────────────────────────
    # English note.
    # ─────────────────────────────────────────────────────────────────────────────

if __name__ =='__main__':
    parser =argparse .ArgumentParser (
    description ="English message."
    )
    parser .add_argument ('--ckpt',type =str ,default =DEFAULT_CKPT_PATH ,
    help ="English message.")
    parser .add_argument ('--output_dir',type =str ,default =DEFAULT_OUTPUT_DIR ,
    help ="English message.")
    parser .add_argument ('--no_quantize',action ='store_true',
    help ="English message.")
    args =parser .parse_args ()

    export (
    ckpt_path =args .ckpt ,
    output_dir =args .output_dir ,
    quantize =not args .no_quantize ,
    )

