#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

bash sh/ablation/train_lm_ablation_layer_norm_low_lr.sh
bash sh/ablation/train_lm_ablation_layer_norm.sh
bash sh/ablation/train_lm_ablation_pre_norm.sh
bash sh/ablation/train_lm_ablation_rope.sh
bash sh/ablation/train_lm_ablation_swiglu.sh
