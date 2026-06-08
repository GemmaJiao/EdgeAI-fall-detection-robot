#!/usr/bin/env python3
"""English documentation."""

import cv2 
import numpy as np 
from pathlib import Path 
import logging 


class Logger :
    """English documentation."""

    @staticmethod 
    def setup_logger (name ,log_file =None ,level =logging .INFO ):
        """English documentation."""
        logger =logging .getLogger (name )
        logger .setLevel (level )

        # English note.
        console_handler =logging .StreamHandler ()
        console_handler .setLevel (level )
        console_formatter =logging .Formatter (
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        console_handler .setFormatter (console_formatter )
        logger .addHandler (console_handler )

        # English note.
        if log_file :
            file_handler =logging .FileHandler (log_file )
            file_handler .setLevel (level )
            file_formatter =logging .Formatter (
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            file_handler .setFormatter (file_formatter )
            logger .addHandler (file_handler )

        return logger 


class VideoCapture :
    """English documentation."""

    @staticmethod 
    def open_camera (source =0 ,width =640 ,height =480 ,fps =30 ):
        """English documentation."""
        cap =cv2 .VideoCapture (source )

        if not cap .isOpened ():
            raise RuntimeError ("English message.")

            # English note.
        cap .set (cv2 .CAP_PROP_FRAME_WIDTH ,width )
        cap .set (cv2 .CAP_PROP_FRAME_HEIGHT ,height )

        # English note.
        cap .set (cv2 .CAP_PROP_FPS ,fps )

        # English note.
        cap .set (cv2 .CAP_PROP_BUFFERSIZE ,1 )

        return cap 


class ImageProcessing :
    """English documentation."""

    @staticmethod 
    def resize_image (image ,scale ):
        """English documentation."""
        if scale ==1.0 :
            return image 

        h ,w =image .shape [:2 ]
        new_w =int (w *scale )
        new_h =int (h *scale )

        return cv2 .resize (image ,(new_w ,new_h ))

    @staticmethod 
    def draw_bounding_box (image ,bbox ,label ='',color =(0 ,255 ,0 ),thickness =2 ):
        """English documentation."""
        image =image .copy ()
        x1 ,y1 ,x2 ,y2 =bbox 

        cv2 .rectangle (image ,(x1 ,y1 ),(x2 ,y2 ),color ,thickness )

        if label :
            text_size =cv2 .getTextSize (label ,cv2 .FONT_HERSHEY_SIMPLEX ,0.6 ,1 )[0 ]
            cv2 .rectangle (image ,(x1 ,y1 -text_size [1 ]-4 ),
            (x1 +text_size [0 ]+4 ,y1 ),color ,-1 )
            cv2 .putText (image ,label ,(x1 +2 ,y1 -2 ),
            cv2 .FONT_HERSHEY_SIMPLEX ,0.6 ,(255 ,255 ,255 ),1 )

        return image 

    @staticmethod 
    def draw_circle (image ,center ,radius ,label ='',color =(0 ,255 ,0 ),thickness =-1 ):
        """English documentation."""
        image =image .copy ()
        cv2 .circle (image ,center ,radius ,color ,thickness )

        if label :
            cv2 .putText (image ,label ,(center [0 ]+radius +5 ,center [1 ]),
            cv2 .FONT_HERSHEY_SIMPLEX ,0.6 ,color ,1 )

        return image 

    @staticmethod 
    def draw_text (image ,text ,position ,color =(255 ,255 ,255 ),
    font_scale =0.6 ,thickness =1 ):
        """English documentation."""
        image =image .copy ()
        cv2 .putText (image ,text ,position ,
        cv2 .FONT_HERSHEY_SIMPLEX ,font_scale ,color ,thickness )
        return image 

    @staticmethod 
    def add_fps_counter (image ,fps ,position =(10 ,30 ),color =(0 ,255 ,0 )):
        """English documentation."""
        return ImageProcessing .draw_text (
        image ,f'FPS: {fps:.1f}',position ,color ,0.7 ,2 
        )


class PerformanceMonitor :
    """English documentation."""

    def __init__ (self ,window_size =30 ):
        """English documentation."""
        self .window_size =window_size 
        self .frame_times =[]
        self .inference_times =[]

    def record_frame_time (self ,elapsed_time ):
        """English documentation."""
        self .frame_times .append (elapsed_time )
        if len (self .frame_times )>self .window_size :
            self .frame_times .pop (0 )

    def record_inference_time (self ,elapsed_time ):
        """English documentation."""
        self .inference_times .append (elapsed_time )
        if len (self .inference_times )>self .window_size :
            self .inference_times .pop (0 )

    def get_fps (self ):
        """English documentation."""
        if len (self .frame_times )==0 :
            return 0.0 
        return 1.0 /np .mean (self .frame_times )

    def get_avg_inference_time (self ):
        """English documentation."""
        if len (self .inference_times )==0 :
            return 0.0 
        return np .mean (self .inference_times )*1000 

    def get_stats (self ):
        """English documentation."""
        return {
        'fps':self .get_fps (),
        'avg_inference_ms':self .get_avg_inference_time (),
        'frame_count':len (self .frame_times )
        }


class FileManager :
    """English documentation."""

    @staticmethod 
    def ensure_dir_exists (directory ):
        """English documentation."""
        Path (directory ).mkdir (parents =True ,exist_ok =True )

    @staticmethod 
    def save_image (image ,filepath ):
        """English documentation."""
        FileManager .ensure_dir_exists (str (Path (filepath ).parent ))
        cv2 .imwrite (str (filepath ),image )

    @staticmethod 
    def load_image (filepath ):
        """English documentation."""
        return cv2 .imread (str (filepath ))


def get_system_info ():
    """English documentation."""
    try :
        import psutil 

        cpu_percent =psutil .cpu_percent (interval =1 )
        memory =psutil .virtual_memory ()

        return {
        'cpu_percent':cpu_percent ,
        'memory_percent':memory .percent ,
        'memory_used_mb':memory .used /1024 /1024 ,
        'memory_total_mb':memory .total /1024 /1024 
        }
    except ImportError :
        return None 


def get_rpi_temperature ():
    """English documentation."""
    try :
        with open ('/sys/class/thermal/thermal_zone0/temp','r')as f :
            temp_raw =int (f .read ().strip ())
            temp_celsius =temp_raw /1000.0 
            return temp_celsius 
    except :
        return None 


if __name__ =='__main__':
# English note.
    print ("English message.")

    # English note.
    logger =Logger .setup_logger ('test',log_file ='test.log')
    logger .info ("English message.")

    # English note.
    dummy_image =np .zeros ((480 ,640 ,3 ),dtype =np .uint8 )
    result =ImageProcessing .draw_bounding_box (dummy_image ,(100 ,100 ,300 ,300 ),'Person')
    print ("English message.")

    # English note.
    monitor =PerformanceMonitor ()
    for _ in range (30 ):
        monitor .record_frame_time (0.033 )# 30 FPS
        monitor .record_inference_time (0.020 )# 20ms

    print ("English message.")

