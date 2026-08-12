from math import ceil
import os

import numpy as np
import regex
from tqdm import tqdm

from cs336_basics.bpe.bpe_tokenizer_attempt import BPETokenizer
from cs336_basics.bpe.pre_tokenization import find_chunk_boundaries


def serializing_datasets(
    input_path: str,
    out_dir: str,
    chunk_max_size: int,
    split_special_token: bytes,
    vocab_filepath: str,
    merges_filepath: str,
    special_tokens: list[str] | None = None,
    docs_per_file: int = 1000,
):
    os.makedirs(out_dir, exist_ok=True)

    tokenizer = BPETokenizer.from_file(
        vocab_filepath=vocab_filepath,
        merges_filepath=merges_filepath,
        special_tokens=special_tokens,
    )

    buf_ids = []        # 当前桶：每篇的 token 数组
    buf_lens = []       # 当前桶：每篇长度
    bucket_no = 0       # 输出桶序号(0-based)
    count = 0           # 已处理文档总数(0-based 累计)

    def flush():
        nonlocal bucket_no
        if not buf_ids:
            return
        start_idx = count - len(buf_ids)
        lens = np.asarray(buf_lens, dtype=np.uint32)
        offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        np.savez_compressed(
            f"{out_dir}/shard_{bucket_no:06d}_{start_idx:08d}_{count:08d}",
            ids=np.concatenate(buf_ids).astype(np.uint16),
            lens=lens,
            offsets=offsets
        )
        bucket_no += 1
        buf_ids.clear()
        buf_lens.clear()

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
        for start, end in pbar:
            file.seek(start)
            data = file.read(end - start)
            chunk_str = data.decode(encoding="utf-8")

            last_end = 0
            for match in regex.finditer(regex.escape(split_special_token), chunk_str):
                text = chunk_str[last_end: match.start()]

                ids = tokenizer.encode(text)
                if len(ids) > 0:
                    buf_ids.append(ids)
                    buf_lens.append(len(ids))
                    count += 1
                    if len(buf_ids) >= docs_per_file:
                        flush()
                        pbar.set_postfix(bucket=bucket_no)

                last_end = match.end()

            least_str = chunk_str[last_end:]
            ids = tokenizer.encode(least_str)
            if len(ids) > 0:
                buf_ids.append(ids)
                buf_lens.append(len(ids))
                count += 1
                if len(buf_ids) >= docs_per_file:
                    flush()
                    pbar.set_postfix(bucket=bucket_no)

        flush()
        print(f"done: {count} docs -> {bucket_no} shards in {out_dir}")


if __name__ == "__main__":
    serializing_datasets(
        input_path="data/TinyStoriesV2-GPT4/TinyStoriesV2-GPT4-train.txt",
        out_dir="outputs/tinystories_train",
        chunk_max_size=1024*1024,
        split_special_token=b'<|endoftext|>',
        vocab_filepath="outputs/tinystories_bpe/vocab.pkl",
        merges_filepath="outputs/tinystories_bpe/merges.pkl",
        special_tokens=["<|endoftext|>"],
        docs_per_file=100000,
    )

    serializing_datasets(
        input_path="data/owt/owt_train.txt",
        out_dir="outputs/expts_owt_train",
        chunk_max_size=1024*1024,
        split_special_token=b'<|endoftext|>',
        vocab_filepath="outputs/expts_owt_bpe/vocab.pkl",
        merges_filepath="outputs/expts_owt_bpe/merges.pkl",
        special_tokens=["<|endoftext|>"],
        docs_per_file=100000,
    )
