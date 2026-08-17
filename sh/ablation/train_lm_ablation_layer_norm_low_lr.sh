#!/usr/bin/env bash
# sh/train.sh — 用项目自身的 uv 环境运行训练
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$PROJECT_DIR"

# 327,680,000 / 256 = 1,280,000
# 1,280,000 / 128 = 10000
uv run python cs336_basics/train.py \
  --seed 0 \
  --experiment_base ablation_layer_norm_low_lr_128_0_0003 \
  --save_root /root/autodl-tmp/outputs/ablation \
  --device cuda \
  --max_steps 10000 \
  --vocab_size 10000 \
  --context_length 256 \
  --num_layers 4 \
  --d_model 512 \
  --d_ff 1344 \
  --num_heads 16 \
  --theta 10000 \
  --no_norm \
  --lm_eps 0.000001 \
  --lr 0.0003 \
  --beta_low 0.90 \
  --beta_high 0.95 \
  --optim_eps 0.00000001 \
  --weight_decay 0.01 \
  --train_data_dir /root/autodl-tmp/cs336/tinystories_train \
  --val_data_dir /root/autodl-tmp/cs336/tinystories_val \
  --max_train_samples_per_iter 128000 \
  --max_val_samples_per_iter 512 \
  --batch_size 128 \
  --max_l2_norm 1.0 \
  --cosine_min 0.000001 \
  --warmup_iters 200 \
  --cosine_iters 10000 \
  --write_steps 10 \
  --val_steps 500 \
  --checkpoint_save_steps 5000