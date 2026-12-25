#!/usr/bin/env bash
# Multi-node torchrun launcher for DreamTamer RL training (e.g. 4 nodes x 8 GPUs = 32 GPUs).
# Usage on each node:
#   NNODES=4 NODE_RANK=0 MASTER_ADDR=10.0.0.1 MASTER_PORT=29500 \
#     bash scripts/train_multi_node.sh configs/rl/genie.yaml runs/genie
set -euo pipefail

CONFIG="${1:?Usage: $0 <config.yaml> <output_dir> [extra main.py args...]}"
OUTPUT="${2:?Usage: $0 <config.yaml> <output_dir> [extra main.py args...]}"
shift 2

NNODES="${NNODES:?Set NNODES to the total number of nodes}"
NODE_RANK="${NODE_RANK:?Set NODE_RANK in [0, NNODES-1]}"
MASTER_ADDR="${MASTER_ADDR:?Set MASTER_ADDR to rank-0 host/IP}"
MASTER_PORT="${MASTER_PORT:-29500}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

torchrun \
  --nnodes="${NNODES}" \
  --node_rank="${NODE_RANK}" \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  main.py --mode train \
  --config_file "${CONFIG}" \
  --output "${OUTPUT}" \
  "$@"
