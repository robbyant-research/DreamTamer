#!/usr/bin/env bash
# Single-node torchrun launcher for DreamTamer RL training.
# Usage:
#   NPROC_PER_NODE=8 bash scripts/train_single_node.sh configs/rl/genie.yaml runs/genie
set -euo pipefail

CONFIG="${1:?Usage: $0 <config.yaml> <output_dir> [extra main.py args...]}"
OUTPUT="${2:?Usage: $0 <config.yaml> <output_dir> [extra main.py args...]}"
shift 2

NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}" \
  main.py --mode train \
  --config_file "${CONFIG}" \
  --output "${OUTPUT}" \
  "$@"
