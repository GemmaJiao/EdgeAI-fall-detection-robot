#!/usr/bin/env python3
"""English documentation."""

import cv2 
import numpy as np 
from pathlib import Path 
# English note.
# English note.
# English note.


class PersonDetector :
    """English documentation."""

    # English note.
    KEYPOINT_NAMES =[
    'nose','left_eye','right_eye','left_ear','right_ear',
    'left_shoulder','right_shoulder','left_elbow','right_elbow',
    'left_wrist','right_wrist','left_hip','right_hip',
    'left_knee','right_knee','left_ankle','right_ankle'
    ]
    UPPER_BODY_KEYPOINTS =[0 ,1 ,2 ,3 ,4 ,5 ,6 ,9 ,10 ]

    def __init__ (self ,model_type ='movenet_lightning',device ='cpu'):
        """English documentation."""
        self .model_type =model_type 
        self .device =device 
        self .model =None 
        self .interpreter =None 

        self ._load_model ()

        # English note.
        # English note.
        # English note.
        # English note.

        # English note.
    MODEL_FILE_CANDIDATES ={
    'movenet_lightning':[
    'movenet_lightning_int8.tflite',# English note.
    'movenet_lightning_fp16.tflite',# FP16，~6MB
    'movenet_lightning.tflite',# FP32，~9MB
    ],
    'movenet_thunder':[
    'movenet_thunder_int8.tflite',
    'movenet_thunder_fp16.tflite',
    'movenet_thunder.tflite',
    ]
    }

    def _load_model (self ):
        """English documentation."""
        models_dir =Path (__file__ ).parent .parent /'models'
        candidates =self .MODEL_FILE_CANDIDATES .get (self .model_type ,[])

        for filename in candidates :
            model_path =models_dir /filename 
            if model_path .exists ():
                print ("English message.")
                self ._load_tflite_model (model_path )
                return 

                # English note.
        raise FileNotFoundError (
        "English message."
        "English message."
        "English message."
        "English message."
        "English message."
        )

    def _load_tflite_model (self ,model_path :Path ):
        """English documentation."""
        try :
        # English note.
            try :
                from tflite_runtime .interpreter import Interpreter 
                interpreter =Interpreter (str (model_path ))
                self ._runtime_name ="English message."
            except ImportError :
            # English note.
                import tensorflow as tf 
                interpreter =tf .lite .Interpreter (str (model_path ))
                self ._runtime_name ="English message."

            interpreter .allocate_tensors ()
            self .interpreter =interpreter 

            # English note.
            input_details =interpreter .get_input_details ()
            input_shape =input_details [0 ]['shape']# English note.

            print ("English message.")
            print ("English message.")
            print ("English message.")
            print ("English message.")

            # English note.
            self ._input_size =input_shape [1 ]# 192

        except Exception as e :
            print ("English message.")
            raise 

    def detect (self ,frame ):
        """English documentation."""
        try :
            frame_rgb =cv2 .cvtColor (frame ,cv2 .COLOR_BGR2RGB )
            h ,w =frame .shape [:2 ]

            # English note.
            size =getattr (self ,'_input_size',192 )
            input_image =cv2 .resize (frame_rgb ,(size ,size ))
            input_image =np .expand_dims (input_image ,axis =0 )# (1, size, size, 3)

            # English note.
            if self .interpreter is None :
                print ("English message.")
                return []

            input_details =self .interpreter .get_input_details ()
            output_details =self .interpreter .get_output_details ()

            # English note.
            dtype =input_details [0 ]['dtype']
            input_image =input_image .astype (dtype )

            self .interpreter .set_tensor (input_details [0 ]['index'],input_image )
            self .interpreter .invoke ()
            keypoints =self .interpreter .get_tensor (output_details [0 ]['index'])[0 ,0 ,:,:]# (17, 3)

            return self ._postprocess_keypoints (keypoints ,frame .shape )

        except Exception as e :
            print ("English message.")
            import traceback 
            traceback .print_exc ()
            return []

    def _postprocess_keypoints (self ,keypoints ,frame_shape ):
        """English documentation."""
        h ,w =frame_shape [:2 ]

        # English note.
        keypoints_scaled =[]
        for y ,x ,conf in keypoints :
            x_pixel =int (x *w )
            y_pixel =int (y *h )
            keypoints_scaled .append ((x_pixel ,y_pixel ,float (conf )))

            # English note.
        valid_keypoints =[kp for kp in keypoints_scaled if kp [2 ]>0.1 ]
        if len (valid_keypoints )<5 :
            return []# English note.

        x_coords =[kp [0 ]for kp in valid_keypoints ]
        y_coords =[kp [1 ]for kp in valid_keypoints ]

        x1 ,x2 =min (x_coords ),max (x_coords )
        y1 ,y2 =min (y_coords ),max (y_coords )

        # English note.
        margin =0.1 
        box_h =y2 -y1 
        box_w =x2 -x1 
        x1 =max (0 ,int (x1 -box_w *margin ))
        y1 =max (0 ,int (y1 -box_h *margin ))
        x2 =min (w ,int (x2 +box_w *margin ))
        y2 =min (h ,int (y2 +box_h *margin ))

        # English note.
        # English note.
        TORSO_IDX =[0 ,5 ,6 ,11 ,12 ]
        torso_confs =[keypoints_scaled [i ][2 ]for i in TORSO_IDX ]
        overall_confidence =float (np .mean (torso_confs ))
        upper_visible_count =sum (
        1 for i in self .UPPER_BODY_KEYPOINTS if keypoints_scaled [i ][2 ]>=0.3 
        )
        valid_keypoint_count =len (valid_keypoints )
        bbox_area_ratio =((x2 -x1 )*(y2 -y1 ))/float (w *h )

        detection ={
        'keypoints':keypoints_scaled ,
        # English note.
        # English note.
        'raw_keypoints':keypoints .reshape (-1 ).astype (np .float32 ),
        'bounding_box':(x1 ,y1 ,x2 ,y2 ),
        'confidence':overall_confidence ,
        'person_id':0 ,# English note.
        'center':((x1 +x2 )//2 ,(y1 +y2 )//2 ),
        'size':(x2 -x1 ,y2 -y1 ),
        'upper_body_visible_count':upper_visible_count ,
        'upper_body_visible':upper_visible_count >=4 ,
        'valid_keypoint_count':valid_keypoint_count ,
        'bbox_area_ratio':bbox_area_ratio 
        }

        return [detection ]# English note.

    def draw_keypoints (self ,frame ,keypoints ,confidence_threshold =0.3 ):
        """English documentation."""
        annotated_frame =frame .copy ()

        # English note.
        for i ,(x ,y ,conf )in enumerate (keypoints ):
            if conf >confidence_threshold :
                color =(0 ,255 ,0 )# English note.
                cv2 .circle (annotated_frame ,(x ,y ),5 ,color ,-1 )
                cv2 .putText (annotated_frame ,self .KEYPOINT_NAMES [i ],(x +5 ,y +5 ),
                cv2 .FONT_HERSHEY_SIMPLEX ,0.4 ,color ,1 )

                # English note.
        edges =[
        (0 ,1 ),(0 ,2 ),(1 ,3 ),(2 ,4 ),# English note.
        (5 ,6 ),(5 ,7 ),(7 ,9 ),(6 ,8 ),(8 ,10 ),# English note.
        (5 ,11 ),(6 ,12 ),(11 ,12 ),# English note.
        (11 ,13 ),(13 ,15 ),(12 ,14 ),(14 ,16 )# English note.
        ]

        for start_idx ,end_idx in edges :
            if (keypoints [start_idx ][2 ]>confidence_threshold and 
            keypoints [end_idx ][2 ]>confidence_threshold ):
                x1 ,y1 =keypoints [start_idx ][:2 ]
                x2 ,y2 =keypoints [end_idx ][:2 ]
                cv2 .line (annotated_frame ,(x1 ,y1 ),(x2 ,y2 ),(0 ,255 ,0 ),2 )

        return annotated_frame 


if __name__ =='__main__':
# English note.
    detector =PersonDetector (model_type ='movenet_lightning')

    # English note.
    frame =cv2 .imread ('test_image.jpg')
    if frame is None :
        print ("English message.")
    else :
        detections =detector .detect (frame )
        print ("English message.")

        for detection in detections :
            print ("English message.")
            print ("English message.")





