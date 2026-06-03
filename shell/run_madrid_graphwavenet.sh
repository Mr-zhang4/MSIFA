#!/bin/bash

set -e

ROOT=/home/zhangqun/PDFormer
REPO=${ROOT}/baseline_official/Graph-WaveNet

mkdir -p ${ROOT}/baseline_logs/MadridCTX
mkdir -p ${REPO}/garage/MadridCTX

cd ${REPO}

python train.py \
  --device cuda:0 \
  --data ./data/MadridCTX \
  --adjdata ./data/sensor_graph/adj_mx_MadridCTX.pkl \
  --adjtype doubletransition \
  --gcn_bool \
  --addaptadj \
  --seq_length 12 \
  --in_dim 1 \
  --num_nodes 300 \
  --batch_size 64 \
  --learning_rate 0.001 \
  --dropout 0.3 \
  --weight_decay 0.0001 \
  --epochs 100 \
  --print_every 50 \
  --save ./garage/MadridCTX/ \
  --expid 1 \
  2>&1 | tee ${ROOT}/baseline_logs/MadridCTX/GraphWaveNet_MadridCTX.log
