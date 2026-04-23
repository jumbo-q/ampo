#!/bin/bash
# AMPO multi-GPU training with DeepSpeed
set -e

NUM_GPUS=${NUM_GPUS:-8}
MASTER_PORT=${MASTER_PORT:-29500}
CONFIG_FILE=${CONFIG_FILE:-"configs/default.yaml"}

echo "=============================================="
echo "  AMPO: Adaptive Mix Preference Optimization"
echo "=============================================="
echo "GPUs: $NUM_GPUS | Config: $CONFIG_FILE"
echo ""

if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Config file '$CONFIG_FILE' not found!"
    exit 1
fi

export AMPO_CONFIG=$CONFIG_FILE

deepspeed \
    --num_gpus=$NUM_GPUS \
    --master_port=$MASTER_PORT \
    main_ampo.py

echo ""
echo "Training completed!"
