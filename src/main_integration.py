#!/usr/bin/env python3
"""English documentation."""

import rospy 
import cv2 
import numpy as np 
import yaml 
# English note.
from datetime import datetime 
from pathlib import Path 
import threading 
import time 
from collections import deque 

try :
    import psutil 
except ImportError :
    psutil =None 

    # English note.
from sensor_msgs .msg import Image ,LaserScan 

# English note.
import sys 
sys .path .insert (0 ,str (Path (__file__ ).parent ))

from person_detector import PersonDetector 
from tracking_controller import TrackingController 
from fall_detector import KeypointFallDetector # English note.
from alert_manager import AlertManager 
from distance_estimator import DistanceEstimator 

# English note.
from sensor_msgs .msg import Image ,LaserScan 
from geometry_msgs .msg import Twist 
from std_msgs .msg import String ,Bool ,Float32 


class SkeletonMotionGate :
    """Allow following only after the detected MoveNet skeleton is moving."""

    def __init__ (
    self ,
    motion_threshold =0.015 ,
    min_moving_frames =2 ,
    max_static_frames =8 ,
    min_keypoint_confidence =0.25 ,
    min_valid_keypoints =5 ,
    ):
        self .motion_threshold =motion_threshold 
        self .min_moving_frames =min_moving_frames 
        self .max_static_frames =max_static_frames 
        self .min_keypoint_confidence =min_keypoint_confidence 
        self .min_valid_keypoints =min_valid_keypoints 
        self .prev_keypoints =None 
        self .moving_frames =0 
        self .static_frames =0 
        self .active =False 
        self .motion_history =deque (maxlen =5 )

    def reset (self ):
        self .prev_keypoints =None 
        self .moving_frames =0 
        self .static_frames =0 
        self .active =False 
        self .motion_history .clear ()

    def update (self ,detection ):
        raw_keypoints =detection .get ('raw_keypoints',None )
        if raw_keypoints is None :
            self .reset ()
            return False ,0.0 

        keypoints =np .asarray (raw_keypoints ,dtype =np .float32 ).reshape (17 ,3 )
        valid =keypoints [:,2 ]>=self .min_keypoint_confidence 

        if self .prev_keypoints is None :
            self .prev_keypoints =keypoints .copy ()
            return False ,0.0 

        prev_valid =self .prev_keypoints [:,2 ]>=self .min_keypoint_confidence 
        valid_both =valid &prev_valid 

        if np .count_nonzero (valid_both )<self .min_valid_keypoints :
            self .prev_keypoints =keypoints .copy ()
            self .static_frames +=1 
            return self .active ,0.0 

        delta =keypoints [valid_both ,:2 ]-self .prev_keypoints [valid_both ,:2 ]
        motion =float (np .median (np .linalg .norm (delta ,axis =1 )))
        self .motion_history .append (motion )
        smoothed_motion =float (np .mean (self .motion_history ))

        if smoothed_motion >=self .motion_threshold :
            self .moving_frames +=1 
            self .static_frames =0 
        else :
            self .static_frames +=1 
            self .moving_frames =0 

        if self .moving_frames >=self .min_moving_frames :
            self .active =True 
        elif self .static_frames >=self .max_static_frames :
            self .active =False 

        self .prev_keypoints =keypoints .copy ()
        return self .active ,smoothed_motion 


class EdgeAINode :
    """English documentation."""

    def __init__ (self ):
        """English documentation."""
        rospy .init_node ('edge_ai_main',anonymous =False )

        # English note.
        config_path =Path (__file__ ).parent .parent /'config'/'config.yaml'
        with open (config_path ,'r',encoding ='utf-8')as f :
            self .config =yaml .safe_load (f )

        rospy .loginfo ("English message.")

        # English note.
        self ._init_components ()

        # English note.

        # English note.
        self .current_frame =None 
        self .current_depth =None # English note.
        self .frame_lock =threading .Lock ()
        self .depth_lock =threading .Lock ()
        self .running =True 
        self .fps_counter =0 
        self .last_fps_time =time .time ()
        self ._init_system_perf_monitor ()
        recovery_cfg =self .config .get ('close_recovery',{})
        self .close_recovery_until =0.0 
        self .close_recovery_distance =recovery_cfg .get ('too_close_distance',1.5 )
        self .close_recovery_duration =recovery_cfg .get ('recovery_duration',0.8 )
        self .close_recovery_speed =recovery_cfg .get ('retreat_speed',-0.35 )
        self .close_recovery_upper_min_visible =recovery_cfg .get ('upper_min_visible',4 )
        self .close_recovery_bbox_area =recovery_cfg .get ('bbox_area_ratio',0.65 )
        lost_cfg =self .config .get ('lost_recovery',{})
        self .lost_recovery_enabled =lost_cfg .get ('enabled',True )
        self .short_recovery_duration =lost_cfg .get ('short_recovery_duration',2.0 )
        self .local_search_duration =lost_cfg .get ('local_search_duration',10.0 )
        self .short_recovery_linear_speed =lost_cfg .get ('short_recovery_linear_speed',0.12 )
        self .short_recovery_angular_speed =lost_cfg .get ('short_recovery_angular_speed',0.25 )
        self .local_search_linear_speed =lost_cfg .get ('local_search_linear_speed',0.18 )
        self .local_search_angular_speed =lost_cfg .get ('local_search_angular_speed',0.15 )
        self .patrol_search_linear_speed =lost_cfg .get ('patrol_search_linear_speed',0.20 )
        self .patrol_search_angular_speed =lost_cfg .get ('patrol_search_angular_speed',0.30 )
        self .min_search_linear_speed =lost_cfg .get ('min_search_linear_speed',0.18 )
        self .last_seen_time =0.0 
        self .last_twist_cmd =Twist ()
        self .last_target_center_x =None 
        self .last_frame_width =None 
        self .last_search_direction =-1.0 

        lidar_cfg =self .config .get ('lidar_safety',{})
        self .lidar_safety_enabled =lidar_cfg .get ('enabled',True )
        self .scan_topic =lidar_cfg .get ('scan_topic','/scan')
        self .lidar_front_stop_distance =lidar_cfg .get ('front_stop_distance',0.45 )
        self .lidar_side_stop_distance =lidar_cfg .get ('side_stop_distance',0.35 )
        self .lidar_avoid_reverse_speed =lidar_cfg .get ('avoid_reverse_speed',-0.10 )
        self .lidar_avoid_turn_speed =lidar_cfg .get ('avoid_turn_speed',0.35 )
        self .latest_scan =None 
        self .scan_lock =threading .Lock ()

        motion_cfg =self .config .get ('tracking',{}).get ('motion_gate',{})
        self .motion_gate =SkeletonMotionGate (
        motion_threshold =motion_cfg .get ('motion_threshold',0.015 ),
        min_moving_frames =motion_cfg .get ('min_moving_frames',2 ),
        max_static_frames =motion_cfg .get ('max_static_frames',8 ),
        min_keypoint_confidence =motion_cfg .get ('min_keypoint_confidence',0.25 ),
        min_valid_keypoints =motion_cfg .get ('min_valid_keypoints',5 ),
        )
        self ._init_ros_interfaces ()

        rospy .loginfo ("English message.")

    def _init_system_perf_monitor (self ):
        """Prime non-blocking CPU sampling for per-inference Linux logs."""
        self ._psutil_available =psutil is not None 
        if self ._psutil_available :
            try :
                psutil .cpu_percent (interval =None )
            except Exception :
                self ._psutil_available =False 

    def _read_cpu_percent (self ):
        if not self ._psutil_available :
            return None 
        try :
            return float (psutil .cpu_percent (interval =None ))
        except Exception :
            return None 

    def _read_rpi_temperature (self ):
        try :
            with open ('/sys/class/thermal/thermal_zone0/temp','r')as f :
                return int (f .read ().strip ())/1000.0 
        except Exception :
            return None 

    @staticmethod 
    def _format_metric (value ,unit ='',precision =1 ):
        if value is None :
            return 'N/A'
        return f"{value:.{precision}f}{unit}"

    def _init_components (self ):
        """English documentation."""
        rospy .loginfo ("English message.")

        try :
        # English note.
            self .detector =PersonDetector (
            model_type =self .config ['models']['person_detector']['model_type'],
            device ='cpu'# English note.
            )
            rospy .loginfo ("English message.")

            # English note.
            self .tracker =TrackingController (
            target_distance =self .config ['distance_control']['target_distance'],
            max_forward_speed =self .config ['distance_control']['max_forward_speed'],
            max_rotation_speed =self .config ['distance_control']['max_rotation_speed']
            )
            rospy .loginfo ("English message.")

            # English note.
            self .distance_estimator =DistanceEstimator (
            self .config ['distance_estimation']
            )
            rospy .loginfo ("English message.")

            # English note.
            # English note.
            kp_cfg =self .config ['models']['fall_detector']
            self .fall_detector =KeypointFallDetector (
            model_path =kp_cfg ['path'],
            confidence_threshold =kp_cfg ['confidence_threshold'],
            smoothing =kp_cfg .get ('smoothing_factor',0.6 ),
            target_len =kp_cfg .get ('target_len',30 ),
            )
            rospy .loginfo ("English message.")

            # English note.
            # English note.
            self ._fall_stride =kp_cfg .get ('inference_stride',5 )
            self ._fall_stride_count =0 
            self ._last_fall_inference_time =None 

            # English note.
            self .alert_manager =AlertManager (
            config =self .config ['alert']
            )
            rospy .loginfo ("English message.")

        except Exception as e :
            rospy .logerr ("English message.")
            raise 

    def _init_ros_interfaces (self ):
        """English documentation."""
        rospy .loginfo ("English message.")

        # English note.

        # English note.
        camera_topic =self .config ['ros']['camera_topic']
        rospy .Subscriber (camera_topic ,Image ,self ._on_camera_frame ,queue_size =1 )
        rospy .loginfo ("English message.")

        # English note.
        depth_topic =self .config ['ros'].get ('depth_topic','/camera/depth/image_raw')
        rospy .Subscriber (depth_topic ,Image ,self ._on_depth_frame ,queue_size =1 )
        rospy .loginfo ("English message.")

        if self .lidar_safety_enabled :
            rospy .Subscriber (self .scan_topic ,LaserScan ,self ._on_laser_scan ,queue_size =1 )
            rospy .loginfo ("English message.")

            # English note.
        cmd_vel_topic =self .config ['ros']['cmd_vel_topic']
        self .cmd_vel_pub =rospy .Publisher (cmd_vel_topic ,Twist ,queue_size =1 )
        rospy .loginfo ("English message.")

        # English note.
        self .detection_pub =rospy .Publisher ('/edge_ai/detection_result',String ,queue_size =1 )
        self .tracking_pub =rospy .Publisher ('/edge_ai/tracking_status',String ,queue_size =1 )
        self .fall_alert_pub =rospy .Publisher ('/edge_ai/fall_alert',Bool ,queue_size =1 )
        self .distance_pub =rospy .Publisher ('/edge_ai/target_distance',Float32 ,queue_size =1 )

        rospy .loginfo ("English message.")

    def _on_camera_frame (self ,msg ):
        """English documentation."""
        try :
            frame =self ._ros_image_to_cv2 (msg )
            if frame is not None :
                with self .frame_lock :
                    self .current_frame =frame 
        except Exception as e :
            rospy .logwarn ("English message.")

    def _on_depth_frame (self ,msg ):
        """English documentation."""
        try :
            depth =self ._ros_depth_to_numpy (msg )
            if depth is not None :
                with self .depth_lock :
                    self .current_depth =depth 
        except Exception as e :
            rospy .logwarn ("English message.")

    def _on_laser_scan (self ,msg ):
        """Cache the latest LiDAR scan for safety override."""
        try :
            with self .scan_lock :
                self .latest_scan =msg 
        except Exception as e :
            rospy .logwarn (f"[EdgeAI] LiDAR scan error: {e}")

    def _ros_image_to_cv2 (self ,msg ):
        """English documentation."""
        try :
            if msg .encoding in ('bgr8','BGR8'):
                frame =np .frombuffer (msg .data ,dtype =np .uint8 ).reshape (msg .height ,msg .width ,3 )
                return frame .copy ()
            elif msg .encoding in ('rgb8','RGB8'):
                frame =np .frombuffer (msg .data ,dtype =np .uint8 ).reshape (msg .height ,msg .width ,3 )
                return cv2 .cvtColor (frame ,cv2 .COLOR_RGB2BGR )
            elif msg .encoding in ('mono8','MONO8'):
                frame =np .frombuffer (msg .data ,dtype =np .uint8 ).reshape (msg .height ,msg .width )
                return cv2 .cvtColor (frame ,cv2 .COLOR_GRAY2BGR )
            elif msg .encoding in ('rgba8','RGBA8'):
                frame =np .frombuffer (msg .data ,dtype =np .uint8 ).reshape (msg .height ,msg .width ,4 )
                return cv2 .cvtColor (frame ,cv2 .COLOR_RGBA2BGR )
            elif msg .encoding in ('bgra8','BGRA8'):
                frame =np .frombuffer (msg .data ,dtype =np .uint8 ).reshape (msg .height ,msg .width ,4 )
                return cv2 .cvtColor (frame ,cv2 .COLOR_BGRA2BGR )
            else :
                rospy .logwarn_throttle (5 ,"English message.")
                return None 
        except Exception as e :
            rospy .logwarn ("English message.")
            return None 

    def _ros_depth_to_numpy (self ,msg ):
        """English documentation."""
        try :
            if msg .encoding in ('16UC1','16UC'):
            # English note.
                depth =np .frombuffer (msg .data ,dtype =np .uint16 ).reshape (
                msg .height ,msg .width 
                )
                return depth .copy ()
            elif msg .encoding in ('32FC1','32FC'):
            # English note.
                depth_m =np .frombuffer (msg .data ,dtype =np .float32 ).reshape (
                msg .height ,msg .width 
                )
                depth_mm =(depth_m *1000.0 ).astype (np .uint16 )
                return depth_mm 
            else :
                rospy .logwarn_throttle (10 ,"English message.")
                return None 
        except Exception as e :
            rospy .logwarn ("English message.")
            return None 

    def _update_last_target_state (self ,tracked_person ,frame_shape ,twist_cmd ):
        self .last_seen_time =time .time ()
        self .last_twist_cmd =twist_cmd 
        self .last_target_center_x =tracked_person ['center'][0 ]
        self .last_frame_width =frame_shape [1 ]

        frame_center_x =self .last_frame_width /2.0 
        target_offset =(self .last_target_center_x -frame_center_x )/frame_center_x 
        if abs (target_offset )>0.08 :
            self .last_search_direction =-1.0 if target_offset >0 else 1.0 
        elif abs (twist_cmd .angular .z )>0.03 :
            self .last_search_direction =1.0 if twist_cmd .angular .z >0 else -1.0 

    def _remember_detection_direction (self ,detection ,frame_shape ):
        self .last_seen_time =time .time ()
        self .last_target_center_x =detection ['center'][0 ]
        self .last_frame_width =frame_shape [1 ]

        frame_center_x =self .last_frame_width /2.0 
        target_offset =(self .last_target_center_x -frame_center_x )/frame_center_x 
        if abs (target_offset )>0.08 :
            self .last_search_direction =-1.0 if target_offset >0 else 1.0 

    def _handle_lost_target (self ):
        if not self .lost_recovery_enabled :
            stop_cmd =Twist ()
            self .cmd_vel_pub .publish (stop_cmd )
            self .tracking_pub .publish ("lost,recovery_disabled")
            return None 

        no_previous_target =self .last_seen_time <=0.0 
        lost_elapsed =(
        self .local_search_duration +0.1 
        if no_previous_target else 
        time .time ()-self .last_seen_time 
        )
        cmd =Twist ()

        if lost_elapsed <=self .short_recovery_duration :
            cmd .linear .x =self .short_recovery_linear_speed 
            cmd .angular .z =self .last_search_direction *self .short_recovery_angular_speed 
            phase ="short_recovery"
        elif lost_elapsed <=self .local_search_duration :
            cmd .linear .x =self .local_search_linear_speed 
            cmd .angular .z =self .last_search_direction *self .local_search_angular_speed 
            phase ="local_arc_search"
        else :
            cmd .linear .x =self .patrol_search_linear_speed 
            cmd .angular .z =self .last_search_direction *self .patrol_search_angular_speed 
            phase ="safe_patrol_search"

        if cmd .linear .x >0.0 and abs (cmd .angular .z )>0.01 :
            cmd .linear .x =max (cmd .linear .x ,self .min_search_linear_speed )

        cmd =self ._apply_lidar_safety (cmd )
        self .cmd_vel_pub .publish (cmd )
        self .tracker .reset ()
        if no_previous_target :
            self .tracking_pub .publish (f"{phase},default_right,no_previous_target")
        else :
            self .tracking_pub .publish (f"{phase},lost:{lost_elapsed:.1f}")
        rospy .logwarn_throttle (
        0.5 ,
        f"[EdgeAI] Lost target {lost_elapsed:.1f}s, {phase}: "
        f"linear={cmd.linear.x:.2f}, angular={cmd.angular.z:.2f}"
        )
        return None 

    def _apply_lidar_safety (self ,cmd ):
        if not self .lidar_safety_enabled :
            return cmd 

        with self .scan_lock :
            scan =self .latest_scan 
        if scan is None :
            return cmd 

        front_min =self ._scan_sector_min (scan ,-25.0 ,25.0 )
        left_min =self ._scan_sector_min (scan ,25.0 ,85.0 )
        right_min =self ._scan_sector_min (scan ,-85.0 ,-25.0 )

        if front_min is not None and front_min <self .lidar_front_stop_distance :
            safe_cmd =Twist ()
            safe_cmd .linear .x =self .lidar_avoid_reverse_speed 
            if left_min is None and right_min is None :
                safe_cmd .angular .z =self .lidar_avoid_turn_speed *self .last_search_direction 
            elif left_min is None :
                safe_cmd .angular .z =self .lidar_avoid_turn_speed 
            elif right_min is None :
                safe_cmd .angular .z =-self .lidar_avoid_turn_speed 
            elif left_min >=right_min :
                safe_cmd .angular .z =self .lidar_avoid_turn_speed 
            else :
                safe_cmd .angular .z =-self .lidar_avoid_turn_speed 
            return safe_cmd 

        if left_min is not None and left_min <self .lidar_side_stop_distance and cmd .angular .z >0 :
            cmd .angular .z =-abs (cmd .angular .z )
        if right_min is not None and right_min <self .lidar_side_stop_distance and cmd .angular .z <0 :
            cmd .angular .z =abs (cmd .angular .z )

        return cmd 

    def _scan_sector_min (self ,scan ,start_deg ,end_deg ):
        ranges =np .asarray (scan .ranges ,dtype =np .float32 )
        if ranges .size ==0 :
            return None 

        angles =scan .angle_min +np .arange (ranges .size ,dtype =np .float32 )*scan .angle_increment 
        start =np .deg2rad (start_deg )
        end =np .deg2rad (end_deg )
        mask =(angles >=start )&(angles <=end )
        valid =mask &np .isfinite (ranges )&(ranges >0.02 )
        valid &=ranges >=scan .range_min 
        valid &=ranges <=scan .range_max 

        if not np .any (valid ):
            return None 
        return float (np .min (ranges [valid ]))

    def process_frame (self ,frame ):
        """English documentation."""
        try :
        # English note.
            detections =self .detector .detect (frame )

            if len (detections )==0 :
                self .motion_gate .reset ()
                if time .time ()<self .close_recovery_until :
                    retreat_cmd =Twist ()
                    retreat_cmd .linear .x =self .close_recovery_speed 
                    self .cmd_vel_pub .publish (retreat_cmd )
                    self .tracker .reset ()
                    self .tracking_pub .publish ("close_recovery,no_detection")
                    rospy .logwarn_throttle (
                    0.5 ,
                    "[EdgeAI] Person lost after close range, retreating"
                    )
                    return None 
                return self ._handle_lost_target ()

                # English note.
            close_candidate =detections [0 ]
            with self .depth_lock :
                current_depth =self .current_depth 
            self .distance_estimator .update_depth (current_depth )
            early_distance =self .distance_estimator .estimate (close_candidate ,frame )
            upper_visible_count =close_candidate .get ('upper_body_visible_count',0 )
            bbox_area_ratio =close_candidate .get ('bbox_area_ratio',0.0 )
            close_or_incomplete =(
            early_distance <self .close_recovery_distance or 
            bbox_area_ratio >self .close_recovery_bbox_area or 
            (
            upper_visible_count <self .close_recovery_upper_min_visible and 
            (
            early_distance <self .close_recovery_distance +0.4 or 
            bbox_area_ratio >0.45 
            )
            )
            )
            if close_or_incomplete :
                self .close_recovery_until =time .time ()+self .close_recovery_duration 
                retreat_cmd =Twist ()
                retreat_cmd .linear .x =self .close_recovery_speed 
                self .cmd_vel_pub .publish (retreat_cmd )
                self .motion_gate .reset ()
                self .tracker .reset ()
                self .tracking_pub .publish (
                f"close_recovery,distance:{early_distance:.2f},upper:{upper_visible_count}"
                )
                rospy .logwarn_throttle (
                0.5 ,
                f"[EdgeAI] Close/incomplete skeleton before tracking, retreating: "
                f"distance={early_distance:.2f}m, upper={upper_visible_count}, "
                f"area={bbox_area_ratio:.2f}"
                )
                return None 

            self ._remember_detection_direction (detections [0 ],frame .shape )

            motion_active ,skeleton_motion =self .motion_gate .update (detections [0 ])
            if not motion_active :
                stop_cmd =Twist ()
                self .cmd_vel_pub .publish (stop_cmd )
                self .tracker .reset ()
                self .tracking_pub .publish (f"waiting_motion,motion:{skeleton_motion:.4f}")
                rospy .loginfo_throttle (
                1.0 ,
                f"[EdgeAI] Waiting for moving skeleton, motion={skeleton_motion:.4f}"
                )
                return None 

            tracked_person =self .tracker .update (detections ,frame )

            if tracked_person is None :
                return self ._handle_lost_target ()

                # English note.
                # English note.
            with self .depth_lock :
                current_depth =self .current_depth 
            self .distance_estimator .update_depth (current_depth )
            estimated_distance =self .distance_estimator .estimate (tracked_person ,frame )
            upper_visible_count =tracked_person .get ('upper_body_visible_count',0 )
            bbox_area_ratio =tracked_person .get ('bbox_area_ratio',0.0 )
            close_or_incomplete =(
            estimated_distance <self .close_recovery_distance or 
            bbox_area_ratio >self .close_recovery_bbox_area or 
            (
            upper_visible_count <self .close_recovery_upper_min_visible and 
            (
            estimated_distance <self .close_recovery_distance +0.4 or 
            bbox_area_ratio >0.45 
            )
            )
            )
            if close_or_incomplete :
                self .close_recovery_until =time .time ()+self .close_recovery_duration 
                retreat_cmd =Twist ()
                retreat_cmd .linear .x =self .close_recovery_speed 
                self .cmd_vel_pub .publish (retreat_cmd )
                self .tracker .reset ()
                self .tracking_pub .publish (
                f"close_recovery,distance:{estimated_distance:.2f},upper:{upper_visible_count}"
                )
                rospy .logwarn_throttle (
                0.5 ,
                f"[EdgeAI] Close/incomplete skeleton, retreating: "
                f"distance={estimated_distance:.2f}m, upper={upper_visible_count}, "
                f"area={bbox_area_ratio:.2f}"
                )
                return None 

                # English note.
            twist_cmd =self .tracker .compute_control (
            tracked_person ,
            estimated_distance ,
            frame .shape 
            )
            self ._update_last_target_state (tracked_person ,frame .shape ,twist_cmd )

            # English note.
            # English note.
            raw_kp =tracked_person .get ('raw_keypoints',None )
            if raw_kp is not None :
                self .tracker .push_keypoints (raw_kp )

                # English note.
            self ._fall_stride_count +=1 
            if self ._fall_stride_count >=self ._fall_stride :
                self ._fall_stride_count =0 
                kp_seq =self .tracker .get_keypoint_sequence ()# shape (N, 51) or None
                if kp_seq is not None :
                    inference_started =time .perf_counter ()
                    fall_detected ,fall_confidence =self .fall_detector .detect (kp_seq )
                    inference_finished =time .perf_counter ()
                    if self ._last_fall_inference_time is None :
                        inference_interval =0.0 
                    else :
                        inference_interval =(
                        inference_started -self ._last_fall_inference_time 
                        )
                    self ._last_fall_inference_time =inference_started 
                    measured_total_ms =(inference_finished -inference_started )*1000.0 
                    detector_total_ms =getattr (
                    self .fall_detector ,'last_total_latency_ms',measured_total_ms 
                    )
                    preprocess_ms =getattr (
                    self .fall_detector ,'last_preprocess_latency_ms',0.0 
                    )
                    model_ms =getattr (
                    self .fall_detector ,'last_model_latency_ms',0.0 
                    )
                    cpu_percent =self ._read_cpu_percent ()
                    temperature_c =self ._read_rpi_temperature ()
                    rospy .loginfo (
                    "[EdgeAI] Fall inference perf: "
                    f"interval={inference_interval:.3f}s, "
                    f"total={detector_total_ms:.2f}ms, "
                    f"preprocess={preprocess_ms:.2f}ms, "
                    f"model_latency={model_ms:.2f}ms, "
                    f"cpu={self._format_metric(cpu_percent, '%')}, "
                    f"temp={self._format_metric(temperature_c, 'C')}, "
                    f"seq_frames={kp_seq.shape[0]}, "
                    f"confidence={fall_confidence:.2%}"
                    )
                    if fall_detected :
                        rospy .logerr (
                        "English message."
                        )
                        self .alert_manager .trigger_all_channels ("English message.")
                        self .fall_alert_pub .publish (True )

                        # English note.
            self .cmd_vel_pub .publish (twist_cmd )

            # English note.
            self .tracking_pub .publish (f"locked,distance:{estimated_distance:.2f}")
            self .distance_pub .publish (estimated_distance )

            self .fps_counter +=1 

            # English note.
            current_time =time .time ()
            if current_time -self .last_fps_time >=1.0 :
                fps =self .fps_counter /(current_time -self .last_fps_time )
                rospy .loginfo ("English message."
                "English message.")
                self .fps_counter =0 
                self .last_fps_time =current_time 

            return {
            'frame':frame ,
            'tracked_person':tracked_person ,
            'distance':estimated_distance ,
            'twist':twist_cmd 
            }

        except Exception as e :
            rospy .logerr ("English message.")
            import traceback 
            traceback .print_exc ()
            # English note.
            stop_cmd =Twist ()
            self .cmd_vel_pub .publish (stop_cmd )
            return None 

    def run (self ):
        """English documentation."""
        rospy .loginfo ("English message.")

        publish_rate =rospy .Rate (self .config ['ros']['publish_rate'])

        while not rospy .is_shutdown ()and self .running :
            try :
            # English note.
                with self .frame_lock :
                    frame =self .current_frame 
                if frame is None :
                # English note.
                    publish_rate .sleep ()
                    continue 

                    # English note.
                result =self .process_frame (frame )

                publish_rate .sleep ()

            except KeyboardInterrupt :
                rospy .loginfo ("English message.")
                self .shutdown ()
                break 
            except Exception as e :
                rospy .logerr ("English message.")
                import traceback 
                traceback .print_exc ()

    def shutdown (self ):
        """English documentation."""
        rospy .loginfo ("English message.")

        self .running =False 

        # English note.
        stop_cmd =Twist ()
        rospy .loginfo ("English message.")
        for i in range (10 ):# English note.
            self .cmd_vel_pub .publish (stop_cmd )
            time .sleep (0.05 )# English note.

        rospy .loginfo ("English message.")

        # English note.
        self .alert_manager .stop_all_channels ()

        rospy .loginfo ("English message.")


def main ():
    """English documentation."""
    try :
        node =EdgeAINode ()
        node .run ()
    except rospy .ROSInterruptException :
        rospy .loginfo ("English message.")
    except Exception as e :
        rospy .logerr ("English message.")
        import traceback 
        traceback .print_exc ()
        sys .exit (1 )


if __name__ =='__main__':
    main ()


