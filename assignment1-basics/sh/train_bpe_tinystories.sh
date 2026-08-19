#!/usr/bin/env bash
set -euo pipefail

# project root
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

# config
INPUT_PATH="data/TinyStoriesV2-GPT4/TinyStoriesV2-GPT4-train.txt"
OUTPUT_PATH="outputs/tinystories_bpe"
VOCAB_SIZE=10000
# use all logical CPUs
NUM_PROCESSES=8

mkdir -p "$OUTPUT_PATH"

echo "=============================="
echo "Training BPE tokenizer"
echo "Input:        $INPUT_PATH"
echo "Output:       $OUTPUT_PATH"
echo "Vocab size:   $VOCAB_SIZE"
echo "Processes:    $NUM_PROCESSES"
echo "=============================="

uv run python -m cs336_basics.bpe.train_bpe_cli \
    --input-path "$INPUT_PATH" \
    --output-path "$OUTPUT_PATH" \
    --vocab-size "$VOCAB_SIZE" \
    --special-token "<|endoftext|>" \
    --num-processes "$NUM_PROCESSES" \
    --chunk-max-size $((128 * 1024 * 1024))

echo "=============================="
