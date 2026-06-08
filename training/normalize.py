"""English documentation."""

import numpy as np 
from scipy .signal import savgol_filter 


# ─────────────────────────────────────────────────────────────────────────────
# English note.
# ─────────────────────────────────────────────────────────────────────────────
KP_LEFT_HIP =11 # English note.
KP_RIGHT_HIP =12 # English note.
KP_LEFT_SHOULDER =5 # English note.
KP_RIGHT_SHOULDER =6 # English note.

# English note.
# English note.
FLIP_PAIRS =[
(1 ,2 ),# English note.
(3 ,4 ),# English note.
(5 ,6 ),# English note.
(7 ,8 ),# English note.
(9 ,10 ),# English note.
(11 ,12 ),# English note.
(13 ,14 ),# English note.
(15 ,16 ),# English note.
]

CONF_THRESHOLD =0.3 # English note.


# ─────────────────────────────────────────────────────────────────────────────
# English note.
# ─────────────────────────────────────────────────────────────────────────────

def extract_yx (frame_51 :np .ndarray )->tuple :
    """English documentation."""
    reshaped =frame_51 .reshape (17 ,3 )# English note.
    yx =reshaped [:,:2 ]# English note.
    conf =reshaped [:,2 ]# English note.
    return yx ,conf 


def pack_yx (yx :np .ndarray ,conf :np .ndarray )->np .ndarray :
    """English documentation."""
    return np .concatenate ([yx ,conf [:,np .newaxis ]],axis =1 ).reshape (-1 )


    # ─────────────────────────────────────────────────────────────────────────────
    # English note.
    # ─────────────────────────────────────────────────────────────────────────────

def normalize_sequence (seq :np .ndarray ,conf_thresh :float =CONF_THRESHOLD )->np .ndarray :
    """English documentation."""
    T =seq .shape [0 ]
    result =seq .copy ().astype (np .float32 )# English note.

    # English note.
    # English note.
    for kp_idx in range (17 ):
        y_col =kp_idx *3 # English note.
        x_col =kp_idx *3 +1 # English note.
        c_col =kp_idx *3 +2 # English note.

        conf_vals =result [:,c_col ]# English note.
        bad_frames =np .where (conf_vals <conf_thresh )[0 ]# English note.
        good_frames =np .where (conf_vals >=conf_thresh )[0 ]# English note.

        if len (good_frames )==0 :
        # English note.
            result [:,y_col ]=0.0 
            result [:,x_col ]=0.0 
        elif len (bad_frames )>0 :
        # English note.
            result [:,y_col ]=np .interp (
            np .arange (T ),# English note.
            good_frames ,# English note.
            result [good_frames ,y_col ]# English note.
            )
            result [:,x_col ]=np .interp (
            np .arange (T ),
            good_frames ,
            result [good_frames ,x_col ]
            )

            # English note.
            # English note.
            # English note.
    for t in range (T ):
        yx ,conf =extract_yx (result [t ])# shape (17,2), (17,)

        # English note.
        hip_center =(yx [KP_LEFT_HIP ]+yx [KP_RIGHT_HIP ])/2.0 # shape (2,)

        # English note.
        yx_centered =yx -hip_center # broadcast: (17,2) - (2,)

        result [t ]=pack_yx (yx_centered ,conf )

        # English note.
        # English note.
        # English note.
    torso_lengths =[]
    for t in range (T ):
        yx ,_ =extract_yx (result [t ])# English note.
        hip_center =(yx [KP_LEFT_HIP ]+yx [KP_RIGHT_HIP ])/2.0 
        shoulder_center =(yx [KP_LEFT_SHOULDER ]+yx [KP_RIGHT_SHOULDER ])/2.0 
        length =np .linalg .norm (shoulder_center -hip_center )# English note.
        torso_lengths .append (length )

        # English note.
    torso_scale =np .median (torso_lengths )

    # English note.
    if torso_scale <1e-6 :
        torso_scale =1.0 # English note.

        # English note.
    for t in range (T ):
        yx ,conf =extract_yx (result [t ])
        yx_scaled =yx /torso_scale # English note.
        result [t ]=pack_yx (yx_scaled ,conf )

    return result # shape (T, 51)


def smooth_sequence (seq :np .ndarray ,
window :int =5 ,
polyorder :int =2 )->np .ndarray :
    """English documentation."""
    T =seq .shape [0 ]

    # English note.
    if T <window :
        return seq 

    result =seq .copy ()

    # English note.
    # English note.
    for kp_idx in range (17 ):
        y_col =kp_idx *3 # English note.
        x_col =kp_idx *3 +1 # English note.

        # English note.
        result [:,y_col ]=savgol_filter (seq [:,y_col ],window_length =window ,polyorder =polyorder )
        result [:,x_col ]=savgol_filter (seq [:,x_col ],window_length =window ,polyorder =polyorder )

    return result 


def preprocess_sequence (seq :np .ndarray ,
target_len :int =30 ,
conf_thresh :float =CONF_THRESHOLD ,
smooth_window :int =5 )->np .ndarray :
    """English documentation."""
    # English note.
    seq =normalize_sequence (seq ,conf_thresh =conf_thresh )

    # English note.
    seq =smooth_sequence (seq ,window =smooth_window )

    T =seq .shape [0 ]

    if T >=target_len :
    # English note.
    # English note.
        start =(T -target_len )//2 
        seq =seq [start :start +target_len ]
    else :
    # English note.
        pad_len =target_len -T 
        last_frame =seq [-1 :].repeat (pad_len ,axis =0 )# English note.
        seq =np .concatenate ([seq ,last_frame ],axis =0 )

    return seq .astype (np .float32 )# shape (target_len, 51)

