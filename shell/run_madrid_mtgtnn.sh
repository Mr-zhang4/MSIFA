#!/bin/bash

set -e

ROOT=/home/zhangqun/PDFormer
REPO=${ROOT}/baseline_official/MTGNN

mkdir -p ${ROOT}/baseline_logs/MadridCTX
mkdir -p ${REPO}/garage/MadridCTX

cd ${REPO}

python train_multi_step.py \
  --device cuda:0 \
  --data ./data/MadridCTX \
  --gcn_true True \
  --buildA_true True \
  --load_static_feature False \
  --cl True \
  --gcn_depth 2 \
  --num_nodes 300 \
  --dropout 0.3 \
  --subgraph_size 20 \
  --node_dim 40 \
  --dilation_exponential 1 \
  --conv_channels 32 \
  --residual_channels 32 \
  --skip_channels 64 \
  --end_channels 128 \
  --in_dim 1 \
  --seq_in_len 12 \
  --seq_out_len 12 \
  --layers 3 \
  --batch_size 64 \
  --learning_rate 0.001 \
  --weight_decay 0.0001 \
  --clip 5 \
  --step_size1 2500 \
  --step_size2 100 \
  --epochs 100 \
  --print_every 50 \
  --seed 1 \
  --save ./garage/MadridCTX/ \
  --expid 1 \
  --runs 1 \
  2>&1 | tee ${ROOT}/baseline_logs/MadridCTX/MTGNN_MadridCTX.log
