#!/usr/bin/env bash
# sh/train.sh — 用项目自身的 uv 环境运行训练
set -euo pipefail

# 脚本位于 <项目根>/sh/batch_lr_scan，项目根目录是上一级的上一级
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$PROJECT_DIR"

# 327,680,000 / 256 = 1,280,000
# 1,280,000 / 128 = 10000
uv run python cs336_basics/train.py \
  --seed 0 \
  --experiment_base divergence_128_0_0300 \
  --save_root /root/autodl-tmp/outputs/divergence \
  --device cuda \
  --max_steps 10000 \
  --vocab_size 10000 \
  --context_length 256 \
  --num_layers 4 \
  --d_model 512 \
  --d_ff 1344 \
  --num_heads 16 \
  --theta 10000 \
  --lm_eps 0.000001 \
  --lr 0.03 \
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