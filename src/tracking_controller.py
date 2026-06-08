#!/usr/bin/env python3
"""English documentation."""

import numpy as np 
from geometry_msgs .msg import Twist 
from collections import deque 


class TrackingController :
    """English documentation."""

    def __init__ (self ,target_distance =2.0 ,max_forward_speed =0.5 ,max_rotation_speed =0.5 ):
        """English documentation."""
        self .target_distance =target_distance 
        self .max_forward_speed =max_forward_speed 
        self .max_rotation_speed =max_rotation_speed 

        # English note.
        self .tracked_id =None 
        self .track_history =deque (maxlen =30 )
        self .loss_counter =0 
        self .max_loss_frames =5 # English note.

        # English note.
        # English note.
        # English note.
        self ._lock_mode =True # English note.
        self ._locked_position =None # English note.

        # English note.
        # English note.
        # English note.
        self .kp_buffer =deque (maxlen =30 )

        # English note.
        self .angular_kp =0.6 # English note.
        self .angular_kd =0.1 # English note.

        self .distance_kp =0.4 # English note.
        self .distance_kd =0.1 # English note.
        self .distance_ki =0.01 # English note.

        # English note.
        self .angular_error_prev =0 
        self .distance_error_prev =0 
        self .distance_error_integral =0 
        self .turn_assist_deadband =0.18 
        self .min_turn_forward_speed =min (0.12 ,self .max_forward_speed )
        self .turn_assist_min_distance =1.0 
        self .close_retreat_distance =1.7 
        self .emergency_retreat_distance =1.4 
        self .close_retreat_speed =min (0.65 ,self .max_forward_speed )
        self .approach_delta_threshold =0.03 

        # English note.
        self .distance_deadband =0.2 # English note.
        self .angular_deadband =0.08 # English note.

    def update (self ,detections ,frame ):
        """English documentation."""
        if len (detections )==0 :
            self .loss_counter +=1 
            if self .loss_counter >self .max_loss_frames :
                self .tracked_id =None 
                # English note.
                self .distance_error_integral =0 
                self .distance_error_prev =0 
                self .angular_error_prev =0 
            return None 

            # English note.
        if self .tracked_id is None :
        # English note.
            tracked_person =self ._select_target (detections ,frame )
            if tracked_person is not None :
                self .tracked_id =0 # English note.
                self .loss_counter =0 
        else :
        # English note.
            tracked_person =detections [0 ]# English note.
            self .loss_counter =0 

        if tracked_person is not None :
            self .track_history .append ({
            'center':tracked_person ['center'],
            'confidence':tracked_person ['confidence'],
            'keypoints':tracked_person .get ('keypoints',None )
            })

        return tracked_person 

    def _select_target (self ,detections ,frame ):
        """English documentation."""
        if len (detections )==0 :
            return None 

        h ,w =frame .shape [:2 ]
        frame_center =(w //2 ,h //2 )

        # English note.
        best_detection =None 
        min_distance =float ('inf')

        for detection in detections :
            if detection ['confidence']<0.5 :# English note.
                continue 

            person_center =detection ['center']
            dist =np .sqrt ((person_center [0 ]-frame_center [0 ])**2 +
            (person_center [1 ]-frame_center [1 ])**2 )

            if dist <min_distance :
                min_distance =dist 
                best_detection =detection 

        return best_detection 

    def compute_control (self ,tracked_person ,estimated_distance ,frame_shape ):
        """English documentation."""
        twist =Twist ()

        if tracked_person is None :
            return twist 

        h ,w =frame_shape [:2 ]
        frame_center_x =w /2.0 

        # English note.
        person_center_x =tracked_person ['center'][0 ]
        # English note.
        angular_error =(person_center_x -frame_center_x )/(w /2.0 )

        # English note.
        if abs (angular_error )<self .angular_deadband :
            angular_error =0.0 

            # English note.
        angular_correction =-(
        self .angular_kp *angular_error +
        self .angular_kd *(angular_error -self .angular_error_prev )
        )
        twist .angular .z =np .clip (angular_correction ,
        -self .max_rotation_speed ,
        self .max_rotation_speed )

        self .angular_error_prev =angular_error 

        # English note.
        distance_error =estimated_distance -self .target_distance 

        # English note.
        if abs (distance_error )<self .distance_deadband :
            distance_error =0 

            # English note.
        self .distance_error_integral +=distance_error 
        self .distance_error_integral =np .clip (self .distance_error_integral ,-1 ,1 )

        forward_correction =(
        self .distance_kp *distance_error +
        self .distance_ki *self .distance_error_integral +
        self .distance_kd *(distance_error -self .distance_error_prev )
        )

        # English note.
        if estimated_distance <0.8 :# English note.
            forward_correction =min (forward_correction ,-0.3 )

        is_approaching =(
        estimated_distance <self .target_distance and 
        distance_error <self .distance_error_prev -self .approach_delta_threshold 
        )
        if estimated_distance <self .emergency_retreat_distance :
            forward_correction =-self .max_forward_speed 
            self .distance_error_integral =0 
        elif estimated_distance <self .close_retreat_distance or is_approaching :
            forward_correction =min (forward_correction ,-self .close_retreat_speed )
            self .distance_error_integral =0 

        twist .linear .x =np .clip (forward_correction ,
        -self .max_forward_speed ,
        self .max_forward_speed )

        # Car-like chassis may steer the front wheels without moving the rear
        # wheels when linear.x is zero. Creep forward while the target is far
        # off-center so a fast person can be recentered instead of lost.
        if (
        abs (angular_error )>=self .turn_assist_deadband and 
        abs (twist .linear .x )<self .min_turn_forward_speed and 
        estimated_distance >self .turn_assist_min_distance 
        ):
            twist .linear .x =self .min_turn_forward_speed 

        self .distance_error_prev =distance_error 

        return twist 

    def reset (self ):
        """English documentation."""
        self .tracked_id =None 
        self .track_history .clear ()
        self .kp_buffer .clear ()# English note.
        self .loss_counter =0 
        self .angular_error_prev =0 
        self .distance_error_prev =0 
        self .distance_error_integral =0 

        # English note.

    def push_keypoints (self ,raw_kp :np .ndarray ):
        """English documentation."""
        if raw_kp is not None and raw_kp .shape ==(51 ,):
            self .kp_buffer .append (raw_kp .astype (np .float32 ).copy ())

    def get_keypoint_sequence (self )->np .ndarray :
        """English documentation."""
        if len (self .kp_buffer )<10 :
            return None 
        return np .array (list (self .kp_buffer ),dtype =np .float32 )

    def get_tracking_status (self ):
        """English documentation."""
        return {
        'is_tracking':self .tracked_id is not None ,
        'loss_counter':self .loss_counter ,
        'track_length':len (self .track_history ),
        'history':list (self .track_history )
        }


class SimpleDistanceController :
    """English documentation."""

    def __init__ (self ,target_distance =2.0 ,kp =0.3 ,ki =0.05 ,kd =0.1 ):
        """English documentation."""
        self .target_distance =target_distance 
        self .kp =kp 
        self .ki =ki 
        self .kd =kd 

        self .error_prev =0 
        self .error_sum =0 

    def compute_speed (self ,current_distance ,max_speed =0.5 ):
        """English documentation."""
        error =current_distance -self .target_distance 

        # English note.
        self .error_sum +=error 
        error_derivative =error -self .error_prev 

        speed =(self .kp *error +
        self .ki *self .error_sum +
        self .kd *error_derivative )

        self .error_prev =error 

        return np .clip (speed ,-max_speed ,max_speed )


if __name__ =='__main__':
# English note.
    controller =TrackingController (target_distance =2.0 )

    # English note.
    detection ={
    'center':(320 ,240 ),
    'confidence':0.95 ,
    'bounding_box':(250 ,150 ,390 ,330 ),
    'keypoints':[]
    }

    # English note.
    estimated_distance =2.1 
    frame_shape =(480 ,640 ,3 )

    # English note.
    twist =controller .compute_control (detection ,estimated_distance ,frame_shape )

    print ("English message.")
    print ("English message.")

