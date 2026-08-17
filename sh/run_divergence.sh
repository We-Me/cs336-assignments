#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

bash sh/divergence/train_lm_batch_128_lr_0_0300.sh
bash sh/divergence/train_lm_batch_128_lr_0_1000.sh
bash sh/divergence/train_lm_batch_128_lr_0_3000.sh
bash sh/divergence/train_lm_batch_128_lr_1_0000.sh
