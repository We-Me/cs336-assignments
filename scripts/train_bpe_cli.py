from __future__ import annotations

import argparse
from pathlib import Path
import pickle

from cs336_basics.bpe.bpe_train_attempt import train_bpe


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-path", type=str, required=True)
    parser.add_argument("--output-path", type=str, required=True)
    parser.add_argument("--vocab-size", type=int, required=True)
    parser.add_argument("--special-token", dest="special_tokens", action="append", default=[])
    parser.add_argument("--num-processes", type=int, default=2)
    parser.add_argument("--chunk-max-size", type=int, default=256*1024*1024)
    parser.add_argument("--split-special-token", type=bytes, default=b'<|endoftext|>')

    args = parser.parse_args()

    vocab, merges = train_bpe(
        input_path=args.input_path,
        vocab_size=args.vocab_size,
        special_tokens=args.special_tokens,
        num_processes=args.num_processes,
        chunk_max_size=args.chunk_max_size,
        split_special_token=args.split_special_token,
    )

    output_path = Path(args.output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    with open(output_path / "vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)

    with open(output_path / "merges.pkl", "wb") as f:
        pickle.dump(merges, f)
