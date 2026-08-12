from __future__ import annotations

import os
import random
import time

import regex

from cs336_basics.bpe.bpe_tokenizer_attempt import BPETokenizer


def sample_k(
    data_filepath: str,
    split_special_token: str = '<|endoftext|>',
    k: int = 10,
    seed: int = 42,
    max_buffer_len: int = 100 * 1024 * 1024,
) -> list[str]:
    with open(data_filepath, "rb") as file:
        file.seek(0, os.SEEK_END)
        file_size = file.tell()
        file.seek(0)

        read_size = min(file_size, max_buffer_len)
        sample = random.Random(x=seed)
        if read_size == file_size:
            read_start = 0
        else:
            choose_range = file_size - max_buffer_len
            read_start = sample.randrange(choose_range)

        file.seek(read_start)
        data = file.read(read_size)

    chunk_str = data.decode(encoding="utf-8")
    last_end = -1
    select_k: list[str] = []
    for match in regex.finditer(regex.escape(split_special_token), chunk_str):
        if last_end == -1:
            last_end = match.end()
            continue

        text = chunk_str[last_end: match.start()]
        select_k.append(text)
        last_end = match.end()
        if len(select_k) == k:
            break

    if len(select_k) != k:
        raise ValueError("maybe used smaller k or bigger max_buffer_len")

    return select_k


def test_compression_ratio(
    data_filepath: str,
    split_special_token: str,
    k: int,
    seed: int,
    max_buffer_len: int,
    vocab_filepath: str,
    merges_filepath: str,
    special_tokens: list[str] | None = None
):
    texts = sample_k(
        data_filepath=data_filepath,
        split_special_token=split_special_token,
        k=k,
        seed=seed,
        max_buffer_len=max_buffer_len,
    )

    tokenizer = BPETokenizer.from_file(
        vocab_filepath=vocab_filepath,
        merges_filepath=merges_filepath,
        special_tokens=special_tokens,
    )

    bytes_len = 0
    encode_len = 0
    decode_texts = []
    for t in texts:
        bytes_len += len(t.encode("utf-8"))
        encode_list = tokenizer.encode(t)
        encode_len += len(encode_list)
        decode_texts.append(tokenizer.decode(encode_list))

    t0 = time.time()
    for t in texts:
        encode_list = tokenizer.encode(t)
    cost = time.time() - t0
    throughput = bytes_len / cost

    return bytes_len / encode_len, throughput


if __name__ == "__main__":
    compression_ratio, throughput= test_compression_ratio(
        data_filepath="data/TinyStoriesV2-GPT4/TinyStoriesV2-GPT4-valid.txt",
        split_special_token='<|endoftext|>',
        k=50,
        seed=42,
        max_buffer_len=100*1024*1024,
        vocab_filepath="outputs/tinystories_bpe/vocab.pkl",
        merges_filepath="outputs/tinystories_bpe/merges.pkl",
        special_tokens=['<|endoftext|>']
    )
    print(f"tinystories compression ratio with tinystories_bpe: {compression_ratio:.2f} bytes/token")
    print(f"tinystories throughput with tinystories_bpe: {throughput:.2f} bytes/second")
    print("")

    compression_ratio, throughput = test_compression_ratio(
        data_filepath="data/owt/owt_valid.txt",
        split_special_token='<|endoftext|>',
        k=50,
        seed=42,
        max_buffer_len=100*1024*1024,
        vocab_filepath="outputs/expts_owt_bpe/vocab.pkl",
        merges_filepath="outputs/expts_owt_bpe/merges.pkl",
        special_tokens=['<|endoftext|>']
    )
    print(f"owt compression ratio with expts_owt_bpe: {compression_ratio:.2f} bytes/token")
    print(f"owt throughput with expts_owt_bpe: {throughput:.2f} bytes/second")
    print("")

    compression_ratio, throughput = test_compression_ratio(
        data_filepath="data/TinyStoriesV2-GPT4/TinyStoriesV2-GPT4-valid.txt",
        split_special_token='<|endoftext|>',
        k=50,
        seed=42,
        max_buffer_len=100*1024*1024,
        vocab_filepath="outputs/expts_owt_bpe/vocab.pkl",
        merges_filepath="outputs/expts_owt_bpe/merges.pkl",
        special_tokens=['<|endoftext|>']
    )
    print(f"tinystories compression ratio with expts_owt_bpe: {compression_ratio:.2f} bytes/token")
    print(f"tinystories throughput with expts_owt_bpe: {throughput:.2f} bytes/second")
    print("")

    compression_ratio, throughput = test_compression_ratio(
        data_filepath="data/owt/owt_valid.txt",
        split_special_token='<|endoftext|>',
        k=50,
        seed=42,
        max_buffer_len=100*1024*1024,
        vocab_filepath="outputs/tinystories_bpe/vocab.pkl",
        merges_filepath="outputs/tinystories_bpe/merges.pkl",
        special_tokens=['<|endoftext|>']
    )
    print(f"owt compression ratio with tinystories_bpe: {compression_ratio:.2f} bytes/token")
    print(f"owt throughput with tinystories_bpe: {throughput:.2f} bytes/second")
    print("")
