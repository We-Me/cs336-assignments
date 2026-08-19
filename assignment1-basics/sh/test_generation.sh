#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PROMPT="${1:-Once upon a time, there was a little girl named Lily who lived in a small village. She loved to explore and one day she found}"

CHECKPOINT_FILE="${CHECKPOINT_FILE:-outputs/batch_lr_scan/batch_lr_scan_128_0_0030_2026_08_17_11_21_50/checkpoint_step_00010000.pt}"
VOCAB_FILE="${VOCAB_FILE:-outputs/tinystories_bpe/vocab.pkl}"
MERGES_FILE="${MERGES_FILE:-outputs/tinystories_bpe/merges.pkl}"

uv run python -m cs336_basics.generation \
  --seed 0 \
  --device cuda \
  --checkpoint_file "$CHECKPOINT_FILE" \
  --prompt "$PROMPT" \
  --max_new_tokens 1024 \
  --temperature 1.2 \
  --top_p 0.9 \
  --eos_token '<|endoftext|>' \
  --vocab_filepath "$VOCAB_FILE" \
  --merges_filepath "$MERGES_FILE" \
  --special_tokens '<|endoftext|>' \
  --vocab_size 10000 \
  --context_length 256 \
  --num_layers 4 \
  --d_model 512 \
  --d_ff 1344 \
  --num_heads 16 \
  --theta 10000 \
  --lm_eps 1e-6
