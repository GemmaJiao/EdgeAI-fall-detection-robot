"""English documentation."""

import os 
import sys 
import argparse 
import time 
import json 
from pathlib import Path 

import numpy as np 
import torch 
import torch .nn as nn 
from torch .optim import AdamW 
from torch .optim .lr_scheduler import OneCycleLR 
from torch .cuda .amp import GradScaler ,autocast # English note.
from sklearn .metrics import f1_score ,classification_report ,confusion_matrix 

# English note.
sys .path .insert (0 ,str (Path (__file__ ).parent ))
from model import CNNBiLSTMFallDetector ,build_model 
from dataset import get_dataloaders 


# ─────────────────────────────────────────────────────────────────────────────
# English note.
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_CONFIG ={
# English note.
'data_dir':'./data',# English note.
'target_len':30 ,# English note.
'val_split':0.15 ,# English note.
'test_split':0.10 ,# English note.
'num_workers':4 ,# English note.

# English note.
'variant':'default',# English note.
'dropout':0.3 ,# English note.

# English note.
'epochs':80 ,# English note.
'batch_size':64 ,# English note.
'lr':3e-3 ,# English note.
'weight_decay':1e-4 ,# English note.
'label_smooth':0.1 ,# English note.
'patience':15 ,# English note.
'seed':42 ,# English note.

# English note.
'save_dir':'./checkpoints',# English note.
'model_name':'cnn_bilstm_fall',# English note.
}


# ─────────────────────────────────────────────────────────────────────────────
# English note.
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch (model ,loader ,optimizer ,criterion ,scaler ,device ,scheduler =None ):
    """English documentation."""
    model .train ()# English note.

    total_loss =0.0 
    all_preds =[]# English note.
    all_labels =[]# English note.

    for batch_idx ,(seqs ,labels )in enumerate (loader ):
        seqs =seqs .to (device )# English note.
        labels =labels .to (device )# English note.

        optimizer .zero_grad ()# English note.

        # English note.
        # English note.
        with autocast ():
            logits =model (seqs )# English note.
            loss =criterion (logits ,labels )# English note.

            # English note.
        scaler .scale (loss ).backward ()# English note.

        # English note.
        # English note.
        scaler .unscale_ (optimizer )
        nn .utils .clip_grad_norm_ (model .parameters (),max_norm =1.0 )
        # English note.

        scaler .step (optimizer )# English note.
        scaler .update ()# English note.

        # English note.
        if scheduler is not None :
            scheduler .step ()

            # English note.
        total_loss +=loss .item ()
        preds =logits .argmax (dim =1 ).cpu ().numpy ()# English note.
        all_preds .extend (preds )
        all_labels .extend (labels .cpu ().numpy ())

    avg_loss =total_loss /len (loader )
    # English note.
    f1 =f1_score (all_labels ,all_preds ,average ='macro',zero_division =0 )

    return avg_loss ,f1 


    # ─────────────────────────────────────────────────────────────────────────────
    # English note.
    # ─────────────────────────────────────────────────────────────────────────────

def evaluate (model ,loader ,criterion ,device ):
    """English documentation."""
    model .eval ()# English note.

    total_loss =0.0 
    all_preds =[]
    all_labels =[]

    with torch .no_grad ():# English note.
        for seqs ,labels in loader :
            seqs =seqs .to (device )
            labels =labels .to (device )

            # English note.
            logits =model (seqs )
            loss =criterion (logits ,labels )

            total_loss +=loss .item ()
            preds =logits .argmax (dim =1 ).cpu ().numpy ()
            all_preds .extend (preds )
            all_labels .extend (labels .cpu ().numpy ())

    avg_loss =total_loss /len (loader )
    f1 =f1_score (all_labels ,all_preds ,average ='macro',zero_division =0 )

    return avg_loss ,f1 ,all_preds ,all_labels 


    # ─────────────────────────────────────────────────────────────────────────────
    # English note.
    # ─────────────────────────────────────────────────────────────────────────────

def train (cfg :dict ):
    """English documentation."""
    # English note.
    seed =cfg ['seed']
    torch .manual_seed (seed )
    torch .cuda .manual_seed_all (seed )
    np .random .seed (seed )
    # English note.
    torch .backends .cudnn .deterministic =True 
    torch .backends .cudnn .benchmark =False 

    # English note.
    # English note.
    device =torch .device ('cuda'if torch .cuda .is_available ()else 'cpu')
    if device .type =='cuda':
        gpu_name =torch .cuda .get_device_name (0 )# English note.
        gpu_mem =torch .cuda .get_device_properties (0 ).total_memory /1024 **3 
        print ("English message.")
    else :
        print ("English message.")

        # English note.
    save_dir =Path (cfg ['save_dir'])
    save_dir .mkdir (parents =True ,exist_ok =True )

    # English note.
    print ("English message.")
    train_loader ,val_loader ,test_loader ,class_weights =get_dataloaders (
    data_dir =cfg ['data_dir'],
    target_len =cfg ['target_len'],
    batch_size =cfg ['batch_size'],
    val_split =cfg ['val_split'],
    test_split =cfg ['test_split'],
    num_workers =cfg ['num_workers'],
    seed =seed ,
    )

    # English note.
    print ("English message.")
    model =build_model (cfg ['variant'])
    model =model .to (device )# English note.

    total_params =sum (p .numel ()for p in model .parameters ())
    print ("English message.")

    # English note.
    # English note.
    # English note.
    class_weights =class_weights .to (device )
    criterion =nn .CrossEntropyLoss (
    weight =class_weights ,
    label_smoothing =cfg ['label_smooth']
    # English note.
    # English note.
    )

    # English note.
    # English note.
    # English note.
    optimizer =AdamW (
    model .parameters (),
    lr =cfg ['lr'],# English note.
    weight_decay =cfg ['weight_decay']# English note.
    )

    # English note.
    # English note.
    # English note.
    # English note.
    # English note.
    steps_per_epoch =len (train_loader )
    total_steps =cfg ['epochs']*steps_per_epoch # English note.
    scheduler =OneCycleLR (
    optimizer ,
    max_lr =cfg ['lr'],# English note.
    total_steps =total_steps ,# English note.
    pct_start =0.3 ,# English note.
    div_factor =25.0 ,# English note.
    final_div_factor =1e4 ,# English note.
    anneal_strategy ='cos'# English note.
    )

    # English note.
    # English note.
    # English note.
    # English note.
    # English note.
    scaler =GradScaler (enabled =(device .type =='cuda'))

    # English note.
    best_val_f1 =0.0 # English note.
    patience_cnt =0 # English note.
    history =[]# English note.
    best_ckpt_path =save_dir /f"{cfg['model_name']}_best.pth"

    print ("English message.")
    print ("English message.")
    print ("English message.")
    print ("="*70 )

    for epoch in range (1 ,cfg ['epochs']+1 ):
        t_start =time .time ()

        # English note.
        train_loss ,train_f1 =train_one_epoch (
        model ,train_loader ,optimizer ,criterion ,scaler ,device ,scheduler 
        )

        # English note.
        val_loss ,val_f1 ,val_preds ,val_labels =evaluate (
        model ,val_loader ,criterion ,device 
        )

        elapsed =time .time ()-t_start 

        # English note.
        current_lr =optimizer .param_groups [0 ]['lr']

        # English note.
        print (f"Epoch [{epoch:3d}/{cfg['epochs']}] "
        "English message."
        "English message."
        "English message.",
        end ='')

        # English note.
        if val_f1 >best_val_f1 :
            best_val_f1 =val_f1 
            patience_cnt =0 # English note.
            # English note.
            torch .save ({
            'epoch':epoch ,
            'model_state':model .state_dict (),# English note.
            'optimizer':optimizer .state_dict (),# English note.
            'val_f1':val_f1 ,
            'config':cfg ,# English note.
            },best_ckpt_path )
            print ("English message.")
        else :
            patience_cnt +=1 
            print ("English message.")

            # English note.
        history .append ({
        'epoch':epoch ,
        'train_loss':train_loss ,
        'train_f1':train_f1 ,
        'val_loss':val_loss ,
        'val_f1':val_f1 ,
        'lr':current_lr ,
        })

        # English note.
        if patience_cnt >=cfg ['patience']:
            print ("English message.")
            print ("English message.")
            break 

    print ("="*70 )
    print ("English message.")

    # English note.
    print ("English message.")
    checkpoint =torch .load (best_ckpt_path ,map_location =device ,weights_only =True )
    model .load_state_dict (checkpoint ['model_state'])

    test_loss ,test_f1 ,test_preds ,test_labels =evaluate (
    model ,test_loader ,criterion ,device 
    )

    print ("English message.")
    print ("English message.")
    print (classification_report (test_labels ,test_preds ,
    target_names =["English message.","English message."],digits =4 ))
    print ("English message.")
    cm =confusion_matrix (test_labels ,test_preds )
    print ("English message.")
    print ("English message.")
    print ("English message.")

    # English note.
    log_path =save_dir /f"{cfg['model_name']}_training_log.json"
    log_data ={
    'config':cfg ,
    'best_val_f1':best_val_f1 ,
    'test_f1':test_f1 ,
    'test_loss':test_loss ,
    'history':history ,
    }
    with open (log_path ,'w',encoding ='utf-8')as f :
        json .dump (log_data ,f ,ensure_ascii =False ,indent =2 )
    print ("English message.")
    print ("English message.")

    return model ,history 


    # ─────────────────────────────────────────────────────────────────────────────
    # English note.
    # ─────────────────────────────────────────────────────────────────────────────

def parse_args ():
    """English documentation."""
    parser =argparse .ArgumentParser (
    description ="English message."
    )
    parser .add_argument ('--data_dir',type =str ,default =DEFAULT_CONFIG ['data_dir'],
    help ="English message.")
    parser .add_argument ('--variant',type =str ,default =DEFAULT_CONFIG ['variant'],
    choices =['small','default','large'],
    help ="English message.")
    parser .add_argument ('--epochs',type =int ,default =DEFAULT_CONFIG ['epochs'],
    help ="English message.")
    parser .add_argument ('--bs',type =int ,default =DEFAULT_CONFIG ['batch_size'],
    dest ='batch_size',help ="English message.")
    parser .add_argument ('--lr',type =float ,default =DEFAULT_CONFIG ['lr'],
    help ="English message.")
    parser .add_argument ('--dropout',type =float ,default =DEFAULT_CONFIG ['dropout'],
    help ="English message.")
    parser .add_argument ('--patience',type =int ,default =DEFAULT_CONFIG ['patience'],
    help ="English message.")
    parser .add_argument ('--workers',type =int ,default =DEFAULT_CONFIG ['num_workers'],
    dest ='num_workers',help ="English message.")
    parser .add_argument ('--save_dir',type =str ,default =DEFAULT_CONFIG ['save_dir'],
    help ="English message.")
    parser .add_argument ('--seed',type =int ,default =DEFAULT_CONFIG ['seed'],
    help ="English message.")
    return parser .parse_args ()


    # ─────────────────────────────────────────────────────────────────────────────
    # English note.
    # ─────────────────────────────────────────────────────────────────────────────

if __name__ =='__main__':
    """English documentation."""
    args =parse_args ()

    # English note.
    cfg =DEFAULT_CONFIG .copy ()
    cfg .update ({
    'data_dir':args .data_dir ,
    'variant':args .variant ,
    'epochs':args .epochs ,
    'batch_size':args .batch_size ,
    'lr':args .lr ,
    'dropout':args .dropout ,
    'patience':args .patience ,
    'num_workers':args .num_workers ,
    'save_dir':args .save_dir ,
    'seed':args .seed ,
    })

    print ("="*70 )
    print ("English message.")
    print ("="*70 )
    print ("English message.")
    for k ,v in cfg .items ():
        print (f"  {k:<18}: {v}")
    print ("="*70 )

    train (cfg )

