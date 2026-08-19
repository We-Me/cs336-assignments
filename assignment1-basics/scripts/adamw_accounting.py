def fmt_size(num_bytes: float) -> str:
    size = float(num_bytes)
    for unit in ["B", "KiB", "MiB", "GiB", "TiB"]:
        if size < 1024 or unit == "TB":
            return f"{size:.2f} {unit}"
        size /= 1024


def section(title: str, width: int = 60) -> None:
    print((" " + title + " ").center(width, "="))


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
    return total_paras


def count_activateion(
    batch_size: int,
    vocab_size: int,
    context_length: int,
    num_layers: int,
    d_model: int,
    num_heads: int,
    d_ff: int,
) -> int:
    # RMS
    """
    x               [B, T, D]   输入, 向上一个模块传递梯度
    q = x^2         [B, T, D]
    m = mean(q)     [B, T, 1]
    a = m + eps     [B, T, 1]
    r = sqrt(a)     [B, T, 1]
    u = x @ g       [B, T, D]
    y = u / r       [B, T, D]   输出, 一般在下个模块计算
    """
    # 理想情况下L对x和g的导数仅与x、g相关, g是参数不在此做计算, 仅考虑激活值x
    rms = batch_size * context_length * d_model

    # MHA
    """
    x               [B, T, D]       保留, q、k、v对各自投影求梯度需要x
    q = proj_q @ x  [B, T, D]       保留, p对k求梯度需要q
    k = proj_k @ x  [B, T, D]       保留, p对q求梯度需要k
    v = proj_v @ x  [B, T, D]       保留, z对p求梯度需要v
    a = q @ k       [B, H, T, T]    保留, 保留p可以省略, 因为softmax导数公式可以由p表示
    p = softmax(a)  [B, H, T, T]    保留, z对v求梯度需要p
    z = p @ v       [B, T, D]       保留, y对proj_o求梯度需要z
    y = proj_o @ z  [B, T, D]       不保留, 下一模块的输入x为这个y不重复计算
    """
    mha = batch_size * context_length * d_model
    mha += 3 * batch_size * context_length * d_model
    mha += batch_size * num_heads * context_length * context_length
    mha += batch_size * num_heads * context_length * context_length
    mha += batch_size * context_length * d_model

    # FFN
    """
    x               [B, T, D]       保留, v'和x计算得到w3', u'和x计算得到w1'
    u = w1 @ x      [B, T, F]       保留, g'和u计算得到u', 这里忽略了手写softmax内部保留, 同时又因为u'确实公式计算出来
    g = silu(u)     [B, T, F]       保留, h'和g计算得到v'
    v = w3 @ x      [B, T, F]       保留, h'和v计算得到g'
    h = g * v       [B, T, F]       保留, y'和h计算得到w2'
    y = w2 @ h      [B, T, D]       不保留, 下一模块的输入x为这个y不重复计算
    """
    ffn = batch_size * context_length * d_model
    ffn += batch_size * context_length * d_ff
    ffn += batch_size * context_length * d_ff
    ffn += batch_size * context_length * d_ff
    ffn += batch_size * context_length * d_ff

    # Tansformer Block
    block = rms + mha + (batch_size * context_length * d_model) + rms + ffn + (batch_size * context_length * d_model)

    # LM head
    lm_head = batch_size * context_length * d_model

    # loss
    logits = batch_size * context_length * vocab_size
    loss = batch_size * context_length

    # 最开始的输入是embeddding的参数, 不计算在内
    transformer_lm = block * num_layers + rms + lm_head
    return transformer_lm + logits + loss


def calculate_memory(
    batch_size: int,
    vocab_size: int,
    context_length: int,
    num_layers: int,
    d_model: int,
    num_heads: int,
    d_ff: int,
) -> int:
    parameters = count_parameters(vocab_size, num_layers, d_model, d_ff)
    gradients = parameters
    states = parameters * 2
    activation = count_activateion(batch_size, vocab_size, context_length, num_layers, d_model, num_heads, d_ff)
    total = parameters + gradients + states + activation

    print(f'Parameters: {parameters:,} ({fmt_size(4 * parameters)})')
    print(f'Gradients: {gradients:,} ({fmt_size(4 * gradients)})')
    print(f'Optimizer State: {states:,} ({fmt_size(4 * states)})')
    print(f'Activation: {activation:,} ({fmt_size(4 * activation)})')
    print(f'Total Memory: {total:,} ({fmt_size(4 * total)})')

    return total


if __name__ == '__main__':
    section("GPT-2 XL AdamW Running Memory B=1", 100)
    b1 = calculate_memory(
        batch_size=1,
        vocab_size=50257,
        context_length=1024,
        num_layers=48,
        d_model=1600,
        num_heads=25,
        d_ff=4288
    )
    section("GPT-2 XL AdamW Running Memory B=2", 100)
    b2 = calculate_memory(
        batch_size=2,
        vocab_size=50257,
        context_length=1024,
        num_layers=48,
        d_model=1600,
        num_heads=25,
        d_ff=4288
    )
