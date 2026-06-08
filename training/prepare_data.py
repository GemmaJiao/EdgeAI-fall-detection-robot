"""English documentation."""

import sys 
import re 
import argparse 
from pathlib import Path 
from collections import Counter ,defaultdict 

import cv2 
import numpy as np 

# English note.
_TRAINING_DIR =Path (__file__ ).parent 
_PROJECT_ROOT =_TRAINING_DIR .parent 
sys .path .insert (0 ,str (_TRAINING_DIR ))

# English note.
MOVENET_PATH =str (_PROJECT_ROOT /'models'/'movenet_lightning_int8.tflite')

# English note.
OUTPUT_DIR =_TRAINING_DIR /'data'

# English note.
MOVENET_INPUT_SIZE =192 

# English note.
ACTION_NORMAL =1 # English note.
ACTION_FALLING =8 # English note.
ACTION_FALLEN =7 # English note.

# English note.
VIDEO_EXTENSIONS ={'.mp4','.avi','.mov','.mkv','.wmv','.flv'}


# ─────────────────────────────────────────────────────────────────────────────
# English note.
# ─────────────────────────────────────────────────────────────────────────────

class MoveNetExtractor :
    """English documentation."""

    def __init__ (self ,model_path :str =MOVENET_PATH ):
        if not Path (model_path ).exists ():
            raise FileNotFoundError (
            "English message."
            "English message."
            )

            # English note.
        try :
            import tflite_runtime .interpreter as tflite 
            self ._interp =tflite .Interpreter (model_path =model_path ,num_threads =4 )
            print (f"[MoveNet] tflite-runtime ← {Path(model_path).name}")
        except ImportError :
            try :
                import tensorflow as tf 
                self ._interp =tf .lite .Interpreter (model_path =model_path ,num_threads =4 )
                print (f"[MoveNet] tensorflow.lite ← {Path(model_path).name}")
            except ImportError :
                raise ImportError (
                "English message."
                "English message."
                "English message."
                )

        self ._interp .allocate_tensors ()
        inp =self ._interp .get_input_details ()[0 ]
        out =self ._interp .get_output_details ()[0 ]
        self ._inp_idx =inp ['index']
        self ._out_idx =out ['index']
        self ._inp_dtype =inp ['dtype']# English note.
        print ("English message.")

    def extract (self ,frame_bgr :np .ndarray )->np .ndarray :
        """English documentation."""
        rgb =cv2 .cvtColor (frame_bgr ,cv2 .COLOR_BGR2RGB )
        resized =cv2 .resize (rgb ,(MOVENET_INPUT_SIZE ,MOVENET_INPUT_SIZE ),
        interpolation =cv2 .INTER_LINEAR )

        if self ._inp_dtype ==np .uint8 :
            inp =resized .astype (np .uint8 )# English note.
        else :
            inp =(resized /255.0 ).astype (np .float32 )# English note.

        self ._interp .set_tensor (self ._inp_idx ,inp [np .newaxis ])# English note.
        self ._interp .invoke ()

        # English note.
        raw =self ._interp .get_tensor (self ._out_idx )
        return raw [0 ,0 ].reshape (-1 ).astype (np .float32 )

    def extract_with_bbox (self ,frame_bgr :np .ndarray ,
    bbox :tuple ,padding :float =0.1 )->np .ndarray :
        """English documentation."""
        h ,w =frame_bgr .shape [:2 ]
        x1 ,y1 ,x2 ,y2 =[int (v )for v in bbox ]

        # English note.
        px =int ((x2 -x1 )*padding )
        py =int ((y2 -y1 )*padding )
        cx1 ,cy1 =max (0 ,x1 -px ),max (0 ,y1 -py )
        cx2 ,cy2 =min (w ,x2 +px ),min (h ,y2 +py )

        crop =frame_bgr [cy1 :cy2 ,cx1 :cx2 ]
        if crop .size ==0 :
            return self .extract (frame_bgr )# English note.

        kp =self .extract (crop )# English note.

        # English note.
        ch ,cw =cy2 -cy1 ,cx2 -cx1 
        for i in range (17 ):
            kp [i *3 ]=(kp [i *3 ]*ch +cy1 )/h # y
            kp [i *3 +1 ]=(kp [i *3 +1 ]*cw +cx1 )/w # x

        return kp # shape (51,)


        # ─────────────────────────────────────────────────────────────────────────────
        # English note.
        # ─────────────────────────────────────────────────────────────────────────────

def parse_annotation (txt_path :str )->dict :
    """English documentation."""
    with open (txt_path ,'r')as f :
        lines =[l .strip ()for l in f if l .strip ()]

    if len (lines )<3 :
        raise ValueError ("English message.")

    fall_start =int (lines [0 ])
    fall_end =int (lines [1 ])

    activity_map ,bbox_map ={},{}
    for line in lines [2 :]:
        parts =line .split (',')
        if len (parts )!=6 :
            continue 
        fid =int (parts [0 ])
        activity_map [fid ]=int (parts [1 ])
        bbox_map [fid ]=(int (parts [2 ]),int (parts [3 ]),
        int (parts [4 ]),int (parts [5 ]))

    return {
    'fall_start':fall_start ,
    'fall_end':fall_end ,
    'activity_map':activity_map ,
    'bbox_map':bbox_map ,
    'max_frame':max (activity_map .keys ())if activity_map else 0 ,
    }


    # ─────────────────────────────────────────────────────────────────────────────
    # English note.
    # ─────────────────────────────────────────────────────────────────────────────

def extract_keypoints_from_video (video_path :str ,
extractor :MoveNetExtractor ,
frame_indices :list ,
bbox_map :dict =None )->dict :
    """English documentation."""
    cap =cv2 .VideoCapture (str (video_path ))
    if not cap .isOpened ():
        raise RuntimeError ("English message.")

    total =int (cap .get (cv2 .CAP_PROP_FRAME_COUNT ))
    fps =cap .get (cv2 .CAP_PROP_FPS )
    print ("English message.")

    needed =set (frame_indices )
    results ={}
    fid =0 

    while True :
        ret ,frame =cap .read ()
        if not ret :
            break 
        fid +=1 
        if fid not in needed :
            continue 

            # English note.
        bbox =None 
        if bbox_map and fid in bbox_map :
            b =bbox_map [fid ]
            if b [2 ]>b [0 ]and b [3 ]>b [1 ]and (b [2 ]-b [0 ])*(b [3 ]-b [1 ])>100 :
                bbox =b 

        results [fid ]=(extractor .extract_with_bbox (frame ,bbox )
        if bbox else extractor .extract (frame ))

        if fid %50 ==0 :
            print ("English message.",end ='')

    cap .release ()
    print ("English message.")
    return results 


def build_sequence (kp_dict :dict ,frame_ids :list )->np .ndarray :
    """English documentation."""
    seq =np .zeros ((len (frame_ids ),51 ),dtype =np .float32 )
    for i ,fid in enumerate (frame_ids ):
        if fid in kp_dict :
            seq [i ]=kp_dict [fid ]
    return seq 


def safe_name (s :str )->str :
    """English documentation."""
    return re .sub (r'[^a-zA-Z0-9_]','_',s )


    # ─────────────────────────────────────────────────────────────────────────────
    # English note.
    # ─────────────────────────────────────────────────────────────────────────────

def process_dataset_b (dataset_dir :str ,
extractor :MoveNetExtractor ,
output_dir :Path ,
pre_fall_margin :int =20 ,
post_fall_margin :int =10 ,
adl_window :int =30 ,
adl_stride :int =15 ,
safety_margin :int =10 )->tuple :
    """English documentation."""
    dataset_dir =Path (dataset_dir )
    fall_dir =output_dir /'fall'
    nonfail_dir =output_dir /'non_fall'
    fall_dir .mkdir (parents =True ,exist_ok =True )
    nonfail_dir .mkdir (parents =True ,exist_ok =True )

    # English note.
    # English note.
    # English note.
    # English note.
    paired =[]
    for vext in VIDEO_EXTENSIONS :
        for vpath in sorted (dataset_dir .rglob (f'*{vext}')):
            txt_path =vpath .with_suffix ('.txt')
            if not txt_path .exists ():
                print ("English message.")
                continue 
            rel_parts =vpath .relative_to (dataset_dir ).parts 
            scene_name =rel_parts [0 ]if len (rel_parts )>1 else 'root'
            paired .append ((vpath ,txt_path ,scene_name ))

    if not paired :
        print ("English message.")
        return 0 ,0 

        # English note.
    scene_counts =Counter (s for _ ,_ ,s in paired )
    print ("English message.")
    for scene ,cnt in sorted (scene_counts .items ()):
        print ("English message.")

    fall_count ,nonfail_count =0 ,0 

    for vid_idx ,(vpath ,txt_path ,scene_name )in enumerate (paired ):
        vid_name =vpath .stem # English note.
        # English note.
        # scene1/video1 → b_scene1_video1_...
        # English note.
        prefix =f"b_{safe_name(scene_name)}_{safe_name(vid_name)}"

        print (f"\n[{vid_idx+1}/{len(paired)}] {scene_name}/{vpath.name}")

        # English note.
        try :
            anno =parse_annotation (str (txt_path ))
        except Exception as e :
            print ("English message.")
            continue 

        fall_start =anno ['fall_start']
        fall_end =anno ['fall_end']
        max_frame =anno ['max_frame']
        print ("English message."
        "English message.")

        # English note.
        # English note.
        fall_start_ext =max (1 ,fall_start -pre_fall_margin )
        fall_end_ext =min (max_frame ,fall_end +post_fall_margin )
        fall_frame_ids =list (range (fall_start_ext ,fall_end_ext +1 ))

        # English note.
        safe_boundary =fall_start -safety_margin 
        adl_frame_ids =sorted (
        fid for fid ,act in anno ['activity_map'].items ()
        if act ==ACTION_NORMAL and fid <safe_boundary 
        )

        all_needed =sorted (set (fall_frame_ids +adl_frame_ids ))
        if not all_needed :
            print ("English message.")
            continue 

            # English note.
        try :
            kp_dict =extract_keypoints_from_video (
            video_path =str (vpath ),
            extractor =extractor ,
            frame_indices =all_needed ,
            bbox_map =anno ['bbox_map'],
            )
        except Exception as e :
            print ("English message.")
            continue 

            # English note.
        if len (fall_frame_ids )>=10 :
            seq =build_sequence (kp_dict ,fall_frame_ids )
            fname =f"{prefix}_fall.npy"
            np .save (str (fall_dir /fname ),seq )
            fall_count +=1 
            print ("English message.")
        else :
            print ("English message.")

            # English note.
        n_adl =len (adl_frame_ids )
        if n_adl >=adl_window :
            saved =0 
            for win_start in range (0 ,n_adl -adl_window +1 ,adl_stride ):
                window =adl_frame_ids [win_start :win_start +adl_window ]
                seq =build_sequence (kp_dict ,window )
                fname =f"{prefix}_adl_{saved:03d}.npy"
                np .save (str (nonfail_dir /fname ),seq )
                nonfail_count +=1 
                saved +=1 
            print ("English message."
            "English message.")
        else :
            print ("English message."
            "English message.")

    print ("English message.")
    return fall_count ,nonfail_count 


    # ─────────────────────────────────────────────────────────────────────────────
    # English note.
    # ─────────────────────────────────────────────────────────────────────────────

def print_summary (output_dir :Path ):
    """English documentation."""
    fall_dir =output_dir /'fall'
    nonfail_dir =output_dir /'non_fall'

    fall_files =list (fall_dir .glob ('*.npy'))if fall_dir .exists ()else []
    nonfail_files =list (nonfail_dir .glob ('*.npy'))if nonfail_dir .exists ()else []

    print ("\n"+"="*60 )
    print ("English message.")
    print ("="*60 )
    print ("English message.")
    print ("English message.")
    print ("English message.")

    # English note.
    scene_fall ,scene_nonfail =defaultdict (int ),defaultdict (int )
    for f in fall_files :
        m =re .match (r'b_([^_]+)_',f .name )
        if m :scene_fall [m .group (1 )]+=1 
    for f in nonfail_files :
        m =re .match (r'b_([^_]+)_',f .name )
        if m :scene_nonfail [m .group (1 )]+=1 

    all_scenes =sorted (set (list (scene_fall .keys ())+list (scene_nonfail .keys ())))
    if all_scenes :
        print ("English message.")
        for s in all_scenes :
            print ("English message.")

    f ,n =len (fall_files ),len (nonfail_files )
    print ()
    if f >=1500 and n >=2000 :
        print ("English message.")
    elif f >=500 and n >=800 :
        print ("English message.")
        if n <f *1.3 :
            print ("English message.")
    else :
        print ("English message.")
        print ("English message.")
        print ("English message.")
        print ("English message.")
    print ("="*60 )


    # ─────────────────────────────────────────────────────────────────────────────
    # English note.
    # ─────────────────────────────────────────────────────────────────────────────

def parse_args ():
    p =argparse .ArgumentParser (
    description ="English message.",
    formatter_class =argparse .RawTextHelpFormatter ,
    )
    p .add_argument ('--dataset_b',type =str ,default =None ,
    help ="English message.")
    p .add_argument ('--output_dir',type =str ,default =str (OUTPUT_DIR ),
    help ="English message.")
    p .add_argument ('--movenet_path',type =str ,default =MOVENET_PATH ,
    help ="English message.")

    p .add_argument ('--pre_fall',type =int ,default =20 ,
    help ="English message.")
    p .add_argument ('--post_fall',type =int ,default =10 ,
    help ="English message.")
    p .add_argument ('--adl_stride',type =int ,default =15 ,
    help ="English message.")
    p .add_argument ('--safety_margin',type =int ,default =10 ,
    help ="English message.")

    p .add_argument ('--summary_only',action ='store_true',
    help ="English message.")
    return p .parse_args ()


if __name__ =='__main__':
    args =parse_args ()
    output_dir =Path (args .output_dir )

    if args .summary_only :
        print_summary (output_dir )
        sys .exit (0 )

    if args .dataset_b is None :
        print ("English message.")
        print ("English message.")
        print ("  python prepare_data.py --dataset_b raw_data/dataset_b")
        print ("  python prepare_data.py --dataset_b raw_data/dataset_b --adl_stride 5")
        sys .exit (1 )

    print ("English message.")
    extractor =MoveNetExtractor (model_path =args .movenet_path )

    process_dataset_b (
    dataset_dir =args .dataset_b ,
    extractor =extractor ,
    output_dir =output_dir ,
    pre_fall_margin =args .pre_fall ,
    post_fall_margin =args .post_fall ,
    adl_stride =args .adl_stride ,
    safety_margin =args .safety_margin ,
    )

    print_summary (output_dir )
