#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PROMPT="${1:-In a small town, there was a}"

CHECKPOINT_FILE="${CHECKPOINT_FILE:-outputs/owt_main_experiment_2026_08_18_09_24_08/checkpoint_step_00010000.pt}"
VOCAB_FILE="${VOCAB_FILE:-outputs/expts_owt_bpe/vocab.pkl}"
MERGES_FILE="${MERGES_FILE:-outputs/expts_owt_bpe/merges.pkl}"

uv run python -m cs336_basics.generation \
  --seed 0 \
  --device cuda \
  --checkpoint_file "$CHECKPOINT_FILE" \
  --prompt "$PROMPT" \
  --max_new_tokens 1024 \
  --temperature 1.0 \
  --top_p 0.9 \
  --eos_token '<|endoftext|>' \
  --vocab_filepath "$VOCAB_FILE" \
  --merges_filepath "$MERGES_FILE" \
  --special_tokens '<|endoftext|>' \
  --vocab_size 32000 \
  --context_length 256 \
  --num_layers 4 \
  --d_model 512 \
  --d_ff 1344 \
  --num_heads 16 \
  --theta 10000 \
  --lm_eps 1e-6
