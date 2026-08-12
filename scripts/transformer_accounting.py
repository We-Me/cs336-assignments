def fmt_size(num_bytes: float) -> str:
    size = float(num_bytes)
    for unit in ["B", "KiB", "MiB", "GiB", "TiB"]:
        if size < 1024 or unit == "TB":
            return f"{size:.2f} {unit}"
        size /= 1024


def section(title: str, width: int = 60) -> None:
    print((" " + title + " ").center(width, "="))


def space(num: int):
    return "".join([" "] * num)


def count_parameters(
    vocab_size: int,
    num_layers: int,
    d_model: int,
    d_ff: int,
) -> int:
    embedding = vocab_size * d_model
    rms = d_model
    proj = d_model ** 2
    linear = d_model * d_ff
    lm_head = d_model * vocab_size

    mha = 4 * proj
    ffn = 3 * linear

    block_paras = rms + mha + rms + ffn
    total_paras = embedding + block_paras * num_layers + rms + lm_head
    print(
        'TransformerLM\n',
        f'{space(2)}token_embeddings: {embedding:,}\n',
        f'{space(2)}{num_layers}x TransformerBlock: {(num_layers * block_paras):,}\n',
        f'{space(4)}norm1: {rms:,}\n',
        f'{space(4)}mha: {mha:,}\n',
        f'{space(6)}tq_proj: {proj:,}\n',
        f'{space(6)}k_proj: {proj:,}\n',
        f'{space(6)}v_proj: {proj:,}\n',
        f'{space(6)}o_proj: {proj:,}\n',
        f'{space(4)}norm2: {rms:,}\n',
        f'{space(4)}ffn: {ffn:,}\n',
        f'{space(6)}linear1: {linear:,}\n',
        f'{space(6)}linear2: {linear:,}\n',
        f'{space(6)}linear3: {linear:,}\n',
        f'{space(2)}norm: {rms:,}\n',
        f'{space(2)}lm_head: {lm_head:,}\n',
        sep="",
        end="\n"
    )
    print(f'total: {total_paras:,}')
    print(f'total memory: {fmt_size(4 * total_paras)}')
    return total_paras


def calculate_flop(
    vocab_size: int,
    context_length: int,
    num_layers: int,
    d_model: int,
    num_heads: int,
    d_ff: int,
) -> int:
    embedding = 0
    rms = context_length * 2 * d_model
    proj = context_length * d_model * 2 * d_model
    qk = num_heads * context_length * context_length * 2 * (d_model // num_heads)
    av = num_heads * context_length * (d_model // num_heads) * 2 * context_length
    linear13 = context_length * d_ff * 2 * d_model
    linear_2 = context_length * d_model * 2 * d_ff
    lm_head  = vocab_size * context_length * 2 * d_model

    mha = 4 * proj + qk + av
    ffn = linear13 + linear_2 + linear13

    block = rms + mha + rms + ffn
    total = embedding + block * num_layers + rms + lm_head
    print(
        'TransformerLM\n',
        f'{space(2)}token_embeddings: {embedding:,} ({embedding / total * 100:.2f}%)\n',
        f'{space(2)}{num_layers}x TransformerBlock: {(num_layers * block):,} ',
            f'({num_layers * block / total * 100:.2f}%)\n',
        f'{space(4)}norm1: {rms:,} ({rms / total * 100:.2f}%) {num_layers}x ',
            f'({num_layers * rms / total * 100:.2f}%)\n',
        f'{space(4)}mha: {mha:,} ({mha / total * 100:.2f}%) {num_layers}x ',
            f'({num_layers * mha / total * 100:.2f}%)\n',
        f'{space(6)}q_proj: {proj:,} ({proj / total * 100:.2f}%) {num_layers}x ',
            f'({num_layers * proj / total * 100:.2f}%)\n',
        f'{space(6)}k_proj: {proj:,} ({proj / total * 100:.2f}%) {num_layers}x ',
            f'({num_layers * proj / total * 100:.2f}%)\n',
        f'{space(6)}v_proj: {proj:,} ({proj / total * 100:.2f}%) {num_layers}x ',
            f'({num_layers * proj / total * 100:.2f}%)\n',
        f'{space(6)}scaled_dot_product_attention: {(qk + av):,} ({(qk + av) / total * 100:.2f}%) '
            f'{num_layers}x ({num_layers * (qk + av) / total * 100:.2f}%)\n',
        f'{space(8)}qk: {qk:,} ({qk / total * 100:.2f}%) {num_layers}x ',
            f'({num_layers * qk / total * 100:.2f}%)\n',
        f'{space(8)}av: {av:,} ({av / total * 100:.2f}%) {num_layers}x ',
            f'({num_layers * av / total * 100:.2f}%)\n',
        f'{space(6)}to_proj: {proj:,} ({proj / total * 100:.2f}%) {num_layers}x ',
            f'({num_layers * proj / total * 100:.2f}%)\n',
        f'{space(4)}norm2: {rms:,} ({rms / total * 100:.2f}%) {num_layers}x ',
            f'({num_layers * rms / total * 100:.2f}%)\n',
        f'{space(4)}ffn: {ffn:,} ({ffn / total * 100:.2f}%) {num_layers}x ',
            f'({num_layers * ffn / total * 100:.2f}%)\n',
        f'{space(6)}linear1: {linear13:,} ({linear13 / total * 100:.2f}%) ',
            f'{num_layers}x ({num_layers * linear13 / total * 100:.2f}%)\n',
        f'{space(6)}linear2: {linear_2:,} ({linear_2 / total * 100:.2f}%) ',
            f'{num_layers}x ({num_layers * linear_2 / total * 100:.2f}%)\n',
        f'{space(6)}linear3: {linear13:,} ({linear13 / total * 100:.2f}%) ',
            f'{num_layers}x ({num_layers * linear13 / total * 100:.2f}%)\n',
        f'{space(2)}norm: {rms:,} ({rms / total * 100:.2f}%)\n',
        f'{space(2)}lm_head: {lm_head:,} ({lm_head / total * 100:.2f}%)\n',
        sep="",
        end="\n"
    )
    print(f'total = {total:,} FLOPs')


if __name__ == '__main__':
    section("GPT-2 XL Parameters", 100)
    count_parameters(vocab_size=50257, num_layers=48, d_model=1600, d_ff=4288)

    section("GPT-2 XL Matrix Multiplies FLOPs", 100)
    calculate_flop(vocab_size=50257, context_length=1024, num_layers=48, d_model=1600, num_heads=25, d_ff=4288)

    section("GPT-2 Large Matrix Multiplies FLOPs", 100)
    calculate_flop(vocab_size=50257, context_length=1024, num_layers=36, d_model=1280, num_heads=20, d_ff=3392)

    section("GPT-2 Medium Matrix Multiplies FLOPs", 100)
    calculate_flop(vocab_size=50257, context_length=1024, num_layers=24, d_model=1024, num_heads=16, d_ff=2752)

    section("GPT-2 Small Matrix Multiplies FLOPs", 100)
    calculate_flop(vocab_size=50257, context_length=1024, num_layers=12, d_model=768, num_heads=12, d_ff=2048)

    section("GPT-2 XL with 16484 context_length Matrix Multiplies FLOPs", 100)
    calculate_flop(vocab_size=50257, context_length=16_384, num_layers=48, d_model=1600, num_heads=25, d_ff=4288)
