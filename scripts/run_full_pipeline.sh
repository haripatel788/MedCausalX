#!/bin/bash
# MedCausalX Full Training Pipeline
# Executes: SFT → DPO → GRPO

set -e

# Configuration
DATA_DIR="./data/crmed"
BASE_MODEL="Qwen/Qwen2.5-VL-32B-Instruct"
OUTPUT_BASE="./outputs"

echo "=========================================="
echo "MedCausalX Training Pipeline"
echo "=========================================="

# Stage I: Causal SFT
echo ""
echo "[1/3] Stage I: Causal Supervised Fine-Tuning"
echo "------------------------------------------"
python scripts/train_sft.py \
    --config configs/sft_config.yaml \
    --data_dir $DATA_DIR \
    --output_dir $OUTPUT_BASE/sft \
    --base_model $BASE_MODEL

echo "✓ SFT complete"

# Stage II-A: Off-policy DPO
echo ""
echo "[2/3] Stage II-A: Error-Attributed DPO"
echo "------------------------------------------"
# First collect error trajectories from SFT model
python scripts/collect_errors.py \
    --model_path $OUTPUT_BASE/sft \
    --data_dir $DATA_DIR \
    --output_path $OUTPUT_BASE/error_trajectories.json

python scripts/train_dpo.py \
    --config configs/dpo_config.yaml \
    --data_dir $DATA_DIR \
    --output_dir $OUTPUT_BASE/dpo \
    --sft_model $OUTPUT_BASE/sft \
    --error_data $OUTPUT_BASE/error_trajectories.json

echo "✓ DPO complete"

# Stage II-B: On-policy GRPO
echo ""
echo "[3/3] Stage II-B: Group Relative Policy Optimization"
echo "------------------------------------------"
python scripts/train_grpo.py \
    --config configs/grpo_config.yaml \
    --data_dir $DATA_DIR \
    --output_dir $OUTPUT_BASE/grpo \
    --dpo_model $OUTPUT_BASE/dpo

echo "✓ GRPO complete"

# Evaluation
echo ""
echo "Running Evaluation"
echo "------------------------------------------"
python scripts/evaluate.py \
    --model_path $OUTPUT_BASE/grpo \
    --data_dir $DATA_DIR \
    --dataset crmed \
    --split test \
    --output_path $OUTPUT_BASE/eval_results.json

echo ""
echo "=========================================="
echo "Training Pipeline Complete!"
echo "Final model saved to: $OUTPUT_BASE/grpo"
echo "=========================================="