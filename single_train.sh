#!/bin/bash

if [[ $# -ne 2 ]];
then
    echo "bash $0 <scene> <gpu>";
    exit;
fi

SCENE=$1
GPU=$2

CUDA_VISIBLE_DEVICES=$GPU python3 train.py --config config/"$SCENE".yaml --eval --gpu_id "$GPU" --syn