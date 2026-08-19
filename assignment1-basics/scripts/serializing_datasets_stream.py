import json
from math import ceil
import os
from typing import Sequence

import numpy as np
import regex
from tqdm import tqdm

from cs336_basics.bpe.bpe_tokenizer_attempt import BPETokenizer
from cs336_basics.bpe.pre_tokenization import find_chunk_boundaries


def serializing_datasets_stream(
    input_path: str,
    out_dir: str,
    chunk_max_size: int,
    split_special_token: bytes,
    vocab_filepath: str,
    merges_filepath: str,
    special_tokens: list[str] | None = None,
    buffer_bytes: int = 8 * 1024 * 1024,
):
    tokenizer = BPETokenizer.from_file(
        vocab_filepath=vocab_filepath,
        merges_filepath=merges_filepath,
        special_tokens=special_tokens,
    )

    sep_text = split_special_token.decode("utf-8")
    sep_ids = tokenizer.encode(sep_text)
    if not sep_ids:
        raise ValueError(f"split token {sep_text!r} 编码为空")
    sep_bytes = np.asarray(sep_ids, dtype='<u2').tobytes()

    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    data_path = os.path.join(out_dir, 'tokens.bin')

    total_docs = 0
    total_tokens = 0

    with open(input_path, "rb") as file:
        file.seek(0, os.SEEK_END)
        file_size = file.tell()
        file.seek(0)
        if file_size == 0:
            raise ValueError("file is empty")

        expected_chunk_num = ceil(file_size / chunk_max_size)
        boundaries = find_chunk_boundaries(
            file=file,
            desired_num_chunks=expected_chunk_num,
            split_special_token=split_special_token
        )

        split_special_token = split_special_token.decode("utf-8")

        n_chunks = len(boundaries) - 1
        pbar = tqdm(zip(boundaries[:-1], boundaries[1:]), desc="Encoding chunk", unit="chunk", total=n_chunks)

        with open(data_path, "wb", buffering=buffer_bytes) as out:
            def emit(ids: Sequence[int]) -> None:
                """一篇文档编码完立即追加, 由于有buffering因此不会立刻触发写盘"""
                nonlocal total_docs, total_tokens
                if not ids:
                    return
                out.write(np.asarray(ids, dtype='<u2').tobytes())
                out.write(sep_bytes)
                total_docs += 1
                total_tokens += len(ids) + len(sep_ids)

            for start, end in pbar:
                file.seek(start)
                data = file.read(end - start)
                chunk_str = data.decode(encoding="utf-8")

                last_end = 0
                for match in regex.finditer(regex.escape(sep_text), chunk_str):
                    emit(tokenizer.encode(chunk_str[last_end: match.start()]))
                    last_end = match.end()

                emit(tokenizer.encode(chunk_str[last_end:]))

    meta = {
        "dtype": '<u2',
        "total_len": total_tokens,
        "num_docs": total_docs,
        "sep_ids": [int(i) for i in sep_ids],
        "source": os.path.abspath(input_path),
    }
    tmp = os.path.join(out_dir, "meta.json" + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    os.replace(tmp, os.path.join(out_dir, "meta.json"))

    print(f"done: {total_docs} docs -> {total_tokens} tokens in {out_dir}")
    return meta


if __name__ == "__main__":
    serializing_datasets_stream(
        input_path="data/TinyStoriesV2-GPT4/TinyStoriesV2-GPT4-train.txt",
        out_dir="outputs/tinystories_train",
        chunk_max_size=1024*1024,
        split_special_token=b'<|endoftext|>',
        vocab_filepath="outputs/tinystories_bpe/vocab.pkl",
        merges_filepath="outputs/tinystories_bpe/merges.pkl",
        special_tokens=["<|endoftext|>"],
        buffer_bytes=64*1024*1024,
    )

    serializing_datasets_stream(
        input_path="data/owt/owt_train.txt",
        out_dir="outputs/expts_owt_train",
        chunk_max_size=1024*1024,
        split_special_token=b'<|endoftext|>',
        vocab_filepath="outputs/expts_owt_bpe/vocab.pkl",
        merges_filepath="outputs/expts_owt_bpe/merges.pkl",
        special_tokens=["<|endoftext|>"],
        buffer_bytes=64*1024*1024,
    )

    serializing_datasets_stream(
        input_path="data/TinyStoriesV2-GPT4/TinyStoriesV2-GPT4-valid.txt",
        out_dir="outputs/tinystories_val",
        chunk_max_size=1024*1024,
        split_special_token=b'<|endoftext|>',
        vocab_filepath="outputs/tinystories_bpe/vocab.pkl",
        merges_filepath="outputs/tinystories_bpe/merges.pkl",
        special_tokens=["<|endoftext|>"],
        buffer_bytes=64*1024*1024,
    )

    serializing_datasets_stream(
        input_path="data/owt/owt_valid.txt",
        out_dir="outputs/expts_owt_val",
        chunk_max_size=1024*1024,
        split_special_token=b'<|endoftext|>',
        vocab_filepath="outputs/expts_owt_bpe/vocab.pkl",
        merges_filepath="outputs/expts_owt_bpe/merges.pkl",
        special_tokens=["<|endoftext|>"],
        buffer_bytes=64*1024*1024,
    )
