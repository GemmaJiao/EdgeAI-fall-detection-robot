#!/usr/bin/env python3
"""English documentation."""

import numpy as np 
import cv2 
from collections import deque 


class DistanceEstimator :
    """English documentation."""

    def __init__ (self ,config_or_method =None ,focal_length =570 ,baseline =0.1 ):
    # English note.
        if isinstance (config_or_method ,dict ):
            cfg =config_or_method 
            self .method =cfg .get ('method','depth_camera')
            self .focal_length =cfg .get ('focal_length',570 )
            self .baseline =cfg .get ('baseline',0.12 )
            self .reference_height_m =cfg .get ('reference_height_meters',1.7 )
            self ._depth_roi_ratio =cfg .get ('depth_roi_ratio',0.5 )
            self ._depth_percentile =cfg .get ('depth_percentile',20 )
            self ._depth_min_mm =cfg .get ('depth_min_mm',300 )
            self ._depth_max_mm =cfg .get ('depth_max_mm',8000 )
            smooth_win =cfg .get ('depth_smooth_window',5 )
        else :
        # English note.
            self .method =config_or_method or 'depth_camera'
            self .focal_length =focal_length 
            self .baseline =baseline 
            self .reference_height_m =1.7 
            self ._depth_roi_ratio =0.5 
            self ._depth_percentile =20 
            self ._depth_min_mm =300 
            self ._depth_max_mm =8000 
            smooth_win =5 

            # English note.
        self .reference_height_meters =self .reference_height_m 
        self .reference_height_pixels =200 # English note.

        # English note.
        self .camera_matrix =np .array ([
        [self .focal_length ,0 ,320 ],
        [0 ,self .focal_length ,240 ],
        [0 ,0 ,1 ]
        ],dtype =np .float32 )
        self .dist_coeffs =np .zeros (4 )

        # English note.
        self ._depth_frame =None # English note.

        # English note.
        self ._depth_history =deque (maxlen =smooth_win )

        print ("English message."
        "English message."
        "English message.")

        # ──────────────────────────────────────────────────────────────
        # English note.
        # ──────────────────────────────────────────────────────────────

    def update_depth (self ,depth_image :np .ndarray ):
        """English documentation."""
        if depth_image is not None :
            self ._depth_frame =depth_image .astype (np .uint16 )

    def estimate (self ,detection :dict ,frame :np .ndarray )->float :
        """English documentation."""
        try :
            if self .method =='depth_camera':
                return self ._estimate_depth_camera (detection )
            elif self .method =='monocular':
                return self ._estimate_monocular (detection )
            else :
                return self ._estimate_monocular (detection )
        except Exception as e :
            print ("English message.")
            return 2.0 # English note.

            # ──────────────────────────────────────────────────────────────
            # English note.
            # ──────────────────────────────────────────────────────────────

    def _estimate_depth_camera (self ,detection :dict )->float :
        """English documentation."""
        depth_m =None 

        if self ._depth_frame is not None :
            bbox =detection .get ('bounding_box')
            if bbox is not None :
                x1 ,y1 ,x2 ,y2 =[int (v )for v in bbox ]
                h_img ,w_img =self ._depth_frame .shape [:2 ]

                # English note.
                ratio =self ._depth_roi_ratio 
                cx ,cy =(x1 +x2 )//2 ,(y1 +y2 )//2 
                half_w =max (5 ,int ((x2 -x1 )*ratio /2 ))
                half_h =max (5 ,int ((y2 -y1 )*ratio /2 ))
                rx1 =max (0 ,cx -half_w )
                rx2 =min (w_img ,cx +half_w )
                ry1 =max (0 ,cy -half_h )
                ry2 =min (h_img ,cy +half_h )

                roi =self ._depth_frame [ry1 :ry2 ,rx1 :rx2 ]# (H_roi, W_roi) uint16

                # English note.
                valid =roi [(roi >=self ._depth_min_mm )&(roi <=self ._depth_max_mm )]

                if len (valid )>=5 :# English note.
                # English note.
                    raw_mm =float (np .percentile (valid ,self ._depth_percentile ))
                    depth_m =raw_mm /1000.0 # mm → m

        if depth_m is not None :
        # English note.
            self ._depth_history .append (depth_m )
            smoothed =float (np .median (list (self ._depth_history )))
            return float (np .clip (smoothed ,0.3 ,8.0 ))
        else :
        # English note.
            mono =self ._estimate_monocular (detection )
            # English note.
            self ._depth_history .append (mono )
            return float (np .median (list (self ._depth_history )))

            # ──────────────────────────────────────────────────────────────
            # English note.
            # ──────────────────────────────────────────────────────────────

    def _estimate_monocular (self ,detection :dict )->float :
        """English documentation."""
        height_px =0 
        real_height =self .reference_height_m 

        kps =detection .get ('keypoints',[])
        if len (kps )>=17 :
            sh_conf =[kps [5 ][2 ],kps [6 ][2 ]]
            ak_conf =[kps [15 ][2 ],kps [16 ][2 ]]
            if max (sh_conf )>0.3 and max (ak_conf )>0.2 :
                sh_y =min (kps [5 ][1 ],kps [6 ][1 ])
                ak_y =max (kps [15 ][1 ],kps [16 ][1 ])
                height_px =ak_y -sh_y 
                real_height =self .reference_height_m *0.80 # English note.
            else :
                hp_conf =[kps [11 ][2 ],kps [12 ][2 ]]
                if max (sh_conf )>0.3 and max (hp_conf )>0.3 :
                    sh_y =min (kps [5 ][1 ],kps [6 ][1 ])
                    hp_y =max (kps [11 ][1 ],kps [12 ][1 ])
                    height_px =hp_y -sh_y 
                    real_height =self .reference_height_m *0.30 # English note.

        if height_px <10 :
            x1 ,y1 ,x2 ,y2 =detection ['bounding_box']
            height_px =y2 -y1 
            real_height =self .reference_height_m 

        if height_px <10 :
            return 5.0 

        dist =(real_height *self .focal_length )/height_px 
        return float (np .clip (dist ,0.3 ,8.0 ))

        # ──────────────────────────────────────────────────────────────
        # English note.
        # ──────────────────────────────────────────────────────────────

    def calibrate (self ,reference_distance_meters :float ,height_in_pixels :int ):
        """English documentation."""
        self .reference_height_pixels =height_in_pixels 
        self .focal_length =int (
        (reference_distance_meters *height_in_pixels )/self .reference_height_m 
        )
        print ("English message.")


        # ──────────────────────────────────────────────────────────────────
        # English note.
        # ──────────────────────────────────────────────────────────────────

class MultiDistanceEstimator :
    """English documentation."""

    def __init__ (self ):
        self .monocular_estimator =DistanceEstimator ('monocular')
        self .estimates_buffer =[]
        self .buffer_size =5 

    def estimate (self ,detection ,frame ):
        mono =self .monocular_estimator .estimate (detection ,frame )
        self .estimates_buffer .append (mono )
        if len (self .estimates_buffer )>self .buffer_size :
            self .estimates_buffer .pop (0 )
        return float (np .median (self .estimates_buffer ))


        # ──────────────────────────────────────────────────────────────────
        # English note.
        # ──────────────────────────────────────────────────────────────────

if __name__ =='__main__':
    cfg ={
    'method':'depth_camera',
    'focal_length':570 ,
    'depth_roi_ratio':0.5 ,
    'depth_percentile':20 ,
    'depth_min_mm':300 ,
    'depth_max_mm':8000 ,
    'depth_smooth_window':5 ,
    'reference_height_meters':1.7 ,
    }
    estimator =DistanceEstimator (cfg )

    detection ={
    'bounding_box':(200 ,80 ,420 ,420 ),
    'keypoints':[],
    'center':(310 ,250 ),
    'confidence':0.9 ,
    }

    # English note.
    fake_depth =np .zeros ((480 ,640 ),dtype =np .uint16 )
    fake_depth [80 :420 ,200 :420 ]=2000 # English note.
    fake_depth [0 :80 ,:]=5000 # English note.

    estimator .update_depth (fake_depth )
    dist =estimator .estimate (detection ,None )
    print ("English message.")

    # English note.
    estimator2 =DistanceEstimator ('monocular')
    frame =np .zeros ((480 ,640 ,3 ),dtype =np .uint8 )
    dist2 =estimator2 .estimate (detection ,frame )
    print ("English message.")
