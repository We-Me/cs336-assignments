## cs336 assignment1 basics

### 2 Byte-Pair Encoding (BPE) Tokenizer

#### Problem (unicode1)

##### (a) chr(0)返回什么Unicode字符。

```
chr(0)返回一个长度为1的字符串，其中唯一字符是Unicode字符U+0000，可以看成[U+0000,]，由于U+0000是不可打印控制字符，Python使用\x00这种转义形式表示它，因此可以在PyCharm的变量窗口中看到'\x00'
```

##### (b) 这个字符的字符串表示(\_\_repr\_\_())和它的打印表示有怎么样的区别。

```
chr(0).__repr__()返回一个长度为6的字符串，即[', \, x, 0, 0, ']。Python的repr()目标是返回一个可打印、无歧义、尽可能可以重新创建对象的表示，对于chr(0)，实际内容为[U+0000,]，调用repr()生成描述它的新字符串为[', \, x, 0, 0, ']，因此可以在PyCharm的变量窗口中看到"'\\x00'"。
print(chr(0))会执行输出操作，它将U+0000字符发送给终端，但是NULL控制字符没有可视化图形，因此终端不会显示任何可见内容
```

#####  (c) 当文本中包含这个字符会发生什么？ 在python解释器中调用下面代码然后观察结果是否符合你的设想，这有助于你更好的回答这个问题。

```python
>>> chr(0)
>>> print(chr(0))
>>> "this is a test" + chr(0) + "string"
>>> print("this is a test" + chr(0) + "string")
# 注意在python解释器中直接写变量然后输出相当于做了一次repr()
```

```
第一个输出相当于print(chr(0).__repr__())，因此输出为'\x00'
第二个没有输出，上面解释过原因了
令c="this is a test" + chr(0) + "string"，实际内容为[..., 't', U+0000, 's', ...]
第三个输出相当于print(repr(c))，repr(c)会变为["'", ..., 't', '\', 'x', '0', '0', 's', ..., "'"]，因此输出为'this is a test\x00string'
第四个输出直接为this is a teststring

当这个字符出现在文本中，肉眼无法判断其是否存在，因此文本的可见表示不等于文本真实内容
```

#### Problem (unicode2)

##### (a) 哪些原因促使我们使用UTF-8编码字节去训练分词器而不是UTF-16或UTF-32？ 对比不同文本在不同编码规则下的输出有助于回答这个问题。

```
UTF-8最小长度为1字节，而UTF-16为2字节，UTF-32为4字节，使用UTF-8可以节约编码后的空间
UTF-8对于英文字符兼容ASCII，因此对于搜集到的大量文本可以节省一部分转换操作
UTF-8采用变长编码，使用特定前缀来表示不同长度的或者说不同空间的字符，便于后续的BPE操作
```

##### (b) 考虑下面这个不正确的UTF-8编码文本转换为Unicode文本的函数，为什么这个函数是错误的？ 给出相应的反例说明。

```python
def decode_utf8_bytes_to_str_wrong(bytestring: bytes):
	return "".join([bytes([b]).decode("utf-8") for b in bytestring])
```

```
前面提到UTF-8采用变长编码并使用特定前缀来表示不同长度的或者说不同空间的字符，因此当一个单前缀编码进入decode函数时，因为没有提供后续的编码，就会发生错误
比如こ=b'\xe3\x81\x93'，\xe3就是一个前缀，单独b'\xe3'进行decode无法在1字节空间(ASCII)中找到对应的字符
```

##### (c) 给出一个不能解码为正确字符或字符串2-byte序列。

| 字节数  | 第一个字节范围 | 后续字节范围 |
| ------- | -------------- | ------------ |
| 1 byte  | `00-7F`        | 无           |
| 2 bytes | `C2-DF`        | `80-BF`      |
| 3 bytes | `E0-EF`        | `80-BF`      |
| 4 bytes | `F0-F4`        | `80-BF`      |

```
UTF-8不是任意byte组合都合法
b'\xff\xff'非法，因为UTF-8中FF不是合法起始byte
b'\xc2\x41'非法，因为第二个字节不是 continuation byte
b'\xc0\x80'非法，它想表示U+0000，但是UTF-8禁止这种过长编码
b'\xf4\x90\x80\x80'非法，因为超过U+10FFF
```

#### Problem (train_bpe_tinystories)

```
zhou@DESKTOP-PT8JGG2:~/workspaces/assignment1-basics$ bash ./sh/train_bpe_tinystories.sh
==============================
Training BPE tokenizer
Input:        data/TinyStoriesV2-GPT4/TinyStoriesV2-GPT4-train.txt
Output:       outputs/tinystories_bpe
Vocab size:   10000
Processes:    8
==============================
pretokenization: 95.26s
merge: 2.34s
==============================
```

##### (a) 在TinyStories数据集上训练一个最大10,000的BPE分词器，确保添加了特殊词元<|endoftext|>，并将其序列化后存储到磁盘上方便后续观察。整个训练过程持续了多久？ 使用了多大的内存？ 词表中最长的词元是什么？ 它有意义吗？

```
预分词使用了95.26s，合并使用了2.34s，整个过程wsl内存占用不超过16G，最长的词元为' responsibility'(下标9379)，' accomplishment'(下标7160)和' disappointment'(下标9143)，有一定意义
```

##### (b) 简单介绍你的代码，哪一个分词器训练过程中哪一个部分持续时间最久？

```
预分词使用并发搜索，合并过程保存预分词词元数量和词元对索引，使用懒删除最大堆选取需要合并的词元。在TinyStories上预分词持续时间更长
```

#### Problem (train_bpe_expts_owt)

```
zhou@DESKTOP-PT8JGG2:~/workspaces/assignment1-basics$ bash ./sh/train_bpe_expts_owt.sh
==============================
Training BPE tokenizer
Input:        data/owt/owt_train.txt
Output:       outputs/expts_owt_bpe
Vocab size:   32000
Processes:    8
==============================
pretokenization: 439.76s
merge: 677.52s
==============================
```

##### (a) 在OpenWebText数据集上训练一个最大32,000词表的BPE分词器，并将其序列化后存储到磁盘上方便后续观察。词表中最长的词元是什么？ 它有意义吗？

```
最长的词元长度为64字节，'----------------------------------------------------------------'(下标25836)和'ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ'(下标25822)，都没有意义
```

##### (b) 比较一下TinyStories和OpenWebText训练出的分词器的异同。

```
TinyStories的最长token是带前导空格的完整故事词汇，而OpenWebText的是64个-的分隔线和双重UTF-8编码乱码,说明它学到的不只是自然语言
两者典型token长度接近(中位数同为6 bytes，p90/p95只差1)，差异主要体现在OpenWebText更明显的长尾，而长尾来自大词表加网页重复符号和编码异常
共同多字节token占TinyStories的72.5%但只占OpenWebText的22.3%，说明TinyStories词表更集中、基本被更大的OpenWebText词表覆盖，但相同token的merge rank不同，分词结果仍可能不同
TinyStories特有的是人名、简单词和换行格式，OpenWebText特有的是数字、网页/Markdown符号、重复标点和非完整UTF-8序列
两边共享字节级基础和大量通用英文模式，但TinyStories词表紧凑、偏向完整故事词汇，OpenWebText 因词表更大、语料更杂而学到更多领域词、网页格式和编码噪声——其长token和长尾不能简单解释成更好的英文词汇
```

#### Problem (tokenizer_experiments)

```
tinystories compression ratio with tinystories_bpe: 4.07 bytes/token
tinystories throughput with tinystories_bpe: 472759.83 bytes/second

owt compression ratio with expts_owt_bpe: 4.31 bytes/token
owt throughput with expts_owt_bpe: 397825.63 bytes/second

tinystories compression ratio with expts_owt_bpe: 3.93 bytes/token
tinystories throughput with expts_owt_bpe: 449962.60 bytes/second

owt compression ratio with tinystories_bpe: 3.09 bytes/token
owt throughput with tinystories_bpe: 451988.17 bytes/second
```

##### (a) 从TinyStories和OpenWebText中各采样10篇文档。使用之前训练好的TinyStories和OpenWebText tokenizer，把这些采样文档编码为整数ID，每个tokenizer的压缩率(bytes/token)是多少？

```
TinyStories tokenizer对TinyStories的压缩率为4.07 bytes/token，OpenWebText tokenizer对OpenWebText为4.31 bytes/token，两者压缩效率相当
```

##### (b) 如果用TinyStories tokenizer来分词OpenWebText样本，会发生什么？ 比较压缩率并/或定性描述其表现。

```
用10k的TinyStories tokenizer编码OpenWebText时，压缩率降到3.09 bytes/token，明显低于OpenWebText用自家tokenizer的4.31; 因为小词表覆盖不了网页文本的多样性，大量内容回退成更碎的子词/单字节
```

##### (c) 估算tokenizer的吞吐量。对825GB文本的Pile数据集完成分词需要多长时间？

```
实测吞吐约4.0x10^5 - 4.7x10^5 bytes/s。编码825GB的Pile需要约825×2^30/(4.35×10^5) ~ 2×10^6s，即约24天
```

##### (d) 使用你的TinyStories和OpenWebText分词器，把各自的训练集和开发集编码为整数词元序列，后续用这些序列来训练语言模型，建议把词元ID序列化为dtype为uint16的NumPy数组。为什么uint16是合适的选择？

```
因为两个词表都小于uint16上限65535，并且uint16每个ID只占2字节，比uint32/uint64空间，是能容纳当前词表的最小无符号整型
```

### 3 Transformer Language Model Architecture

#### Problem (transformer_accounting)

##### (a) 考虑一个使用我们作业架构的GPT-2 XL规模模型，其配置如下，假设我们用该配置构建模型。这个模型共有多少个可训练参数？若每个参数以单精度浮点数表示，仅加载这个模型需要多少内存？

```
# 配置
vocab_size：50,257
context_length：1,024
num_layers：48
d_model：1,600
num_heads：25
d_ff：4,288
```

```
TransformerLM
  token_embeddings: 80,411,200
  48x TransformerBlock: 1,479,628,800
    norm1: 1,600
    mha: 10,240,000
      tq_proj: 2,560,000
      k_proj: 2,560,000
      v_proj: 2,560,000
      o_proj: 2,560,000
    norm2: 1,600
    ffn: 20,582,400
      linear1: 6,860,800
      linear2: 6,860,800
      linear3: 6,860,800
  norm: 1,600
  lm_head: 80,411,200

total: 1,640,452,800
total memory: 6.11 GiB
```

##### (b) 计算GPT-2 XL模型一次前向传播所需的矩阵乘法。这些矩阵乘法总共需要多少FLOPs？假设输入序列有context_length个token。

```
# 矩阵乘法 [m, k] @ [k, n] = 2mnk FLOPs

# 输入[1, context_length, d_model]
TransformerLM
  token_embeddings: 0 (0.00%)
  48x TransformerBlock: 3,352,402,329,600 (95.32%)
    norm1: 3,276,800 (0.00%) 48x (0.00%)
    mha: 27,682,406,400 (0.79%) 48x (37.78%)
      q_proj: 5,242,880,000 (0.15%) 48x (7.16%)
      k_proj: 5,242,880,000 (0.15%) 48x (7.16%)
      v_proj: 5,242,880,000 (0.15%) 48x (7.16%)
      scaled_dot_product_attention: 6,710,886,400 (0.19%) 48x (9.16%)
        qk: 3,355,443,200 (0.10%) 48x (4.58%)
        av: 3,355,443,200 (0.10%) 48x (4.58%)
      to_proj: 5,242,880,000 (0.15%) 48x (7.16%)
    norm2: 3,276,800 (0.00%) 48x (0.00%)
    ffn: 42,152,755,200 (1.20%) 48x (57.53%)
      linear1: 14,050,918,400 (0.40%) 48x (19.18%)
      linear2: 14,050,918,400 (0.40%) 48x (19.18%)
      linear3: 14,050,918,400 (0.40%) 48x (19.18%)
  norm: 3,276,800 (0.00%)
  lm_head: 164,682,137,600 (4.68%)

total = 3,517,087,744,000 FLOPs
```

##### (c) 基于上面的分析，哪一部分需要最多的浮点运算？

```
lm_head是最大单个矩阵乘法模块，约164BFLOPs，但从整个模型累计来看，重复48次的FFN最大，占总运算57.53%
```

##### (d) 用GPT-2 small、GPT-2 medium和 GPT-2 large重复分析。随着模型规模增大，TransformerLM的哪些部分在总FLOPs中占比变得更多或更少？

```
# GPT-2 small
vocab_size：50,257
context_length：1,024
num_layers：12
d_model：768
num_heads：12
d_ff：2048
# 输入[1, context_length, d_model]
TransformerLM
  token_embeddings: 0 (0.00%)
  12x TransformerBlock: 212,638,629,888 (72.90%)
    norm1: 1,572,864 (0.00%) 12x (0.01%)
    mha: 8,053,063,680 (2.76%) 12x (33.13%)
      q_proj: 1,207,959,552 (0.41%) 12x (4.97%)
      k_proj: 1,207,959,552 (0.41%) 12x (4.97%)
      v_proj: 1,207,959,552 (0.41%) 12x (4.97%)
      scaled_dot_product_attention: 3,221,225,472 (1.10%) 12x (13.25%)
        qk: 1,610,612,736 (0.55%) 12x (6.63%)
        av: 1,610,612,736 (0.55%) 12x (6.63%)
      to_proj: 1,207,959,552 (0.41%) 12x (4.97%)
    norm2: 1,572,864 (0.00%) 12x (0.01%)
    ffn: 9,663,676,416 (3.31%) 12x (39.76%)
      linear1: 3,221,225,472 (1.10%) 12x (13.25%)
      linear2: 3,221,225,472 (1.10%) 12x (13.25%)
      linear3: 3,221,225,472 (1.10%) 12x (13.25%)
  norm: 1,572,864 (0.00%)
  lm_head: 79,047,426,048 (27.10%)

total = 291,687,628,800 FLOPs

# GPT-2 medium
vocab_size：50,257
context_length：1,024
num_layers：24
d_model：1024
num_heads：16
d_ff：2752
# 输入[1, context_length, d_model]
TransformerLM
  token_embeddings: 0 (0.00%)
  24x TransformerBlock: 724,876,394,496 (87.31%)
    norm1: 2,097,152 (0.00%) 24x (0.01%)
    mha: 12,884,901,888 (1.55%) 24x (37.25%)
      q_proj: 2,147,483,648 (0.26%) 24x (6.21%)
      k_proj: 2,147,483,648 (0.26%) 24x (6.21%)
      v_proj: 2,147,483,648 (0.26%) 24x (6.21%)
      scaled_dot_product_attention: 4,294,967,296 (0.52%) 24x (12.42%)
        qk: 2,147,483,648 (0.26%) 24x (6.21%)
        av: 2,147,483,648 (0.26%) 24x (6.21%)
      to_proj: 2,147,483,648 (0.26%) 24x (6.21%)
    norm2: 2,097,152 (0.00%) 24x (0.01%)
    ffn: 17,314,086,912 (2.09%) 24x (50.05%)
      linear1: 5,771,362,304 (0.70%) 24x (16.68%)
      linear2: 5,771,362,304 (0.70%) 24x (16.68%)
      linear3: 5,771,362,304 (0.70%) 24x (16.68%)
  norm: 2,097,152 (0.00%)
  lm_head: 105,396,568,064 (12.69%)

total = 830,275,059,712 FLOPs

# GPT-2 large
vocab_size：50,257
context_length：1,024
num_layers：36
d_model：1280
num_heads：20
d_ff：3392
# 输入[1, context_length, d_model]
TransformerLM
  token_embeddings: 0 (0.00%)
  36x TransformerBlock: 1,636,973,936,640 (92.55%)
    norm1: 2,621,440 (0.00%) 36x (0.01%)
    mha: 18,790,481,920 (1.06%) 36x (38.25%)
      q_proj: 3,355,443,200 (0.19%) 36x (6.83%)
      k_proj: 3,355,443,200 (0.19%) 36x (6.83%)
      v_proj: 3,355,443,200 (0.19%) 36x (6.83%)
      scaled_dot_product_attention: 5,368,709,120 (0.30%) 36x (10.93%)
        qk: 2,684,354,560 (0.15%) 36x (5.46%)
        av: 2,684,354,560 (0.15%) 36x (5.46%)
      to_proj: 3,355,443,200 (0.19%) 36x (6.83%)
    norm2: 2,621,440 (0.00%) 36x (0.01%)
    ffn: 26,675,773,440 (1.51%) 36x (54.30%)
      linear1: 8,891,924,480 (0.50%) 36x (18.10%)
      linear2: 8,891,924,480 (0.50%) 36x (18.10%)
      linear3: 8,891,924,480 (0.50%) 36x (18.10%)
  norm: 2,621,440 (0.00%)
  lm_head: 131,745,710,080 (7.45%)

total = 1,768,722,268,160 FLOPs
```

```
FFN和q/k/v/o投影的FLOPs随d_model平方增长，而注意力矩阵乘和lm_head随模型增大占比被持续稀释，因此所以模型越大，FFN 和投影占比越高，注意力矩阵乘与lm_head占比越低。
```

##### (e) 以GPT-2 XL为例，把context length增大到16,384，一次前向传播的总FLOPs会如何变化？各模型组件的FLOPs相对占比会如何变化？

```
# 配置
vocab_size：50,257
context_length：1,024
num_layers：48
d_model：1,600
num_heads：25
d_ff：4,288
# 输入[1, context_length, d_model]
TransformerLM
  token_embeddings: 0 (0.00%)
  48x TransformerBlock: 3,352,402,329,600 (95.32%)
    norm1: 3,276,800 (0.00%) 48x (0.00%)
    mha: 27,682,406,400 (0.79%) 48x (37.78%)
      q_proj: 5,242,880,000 (0.15%) 48x (7.16%)
      k_proj: 5,242,880,000 (0.15%) 48x (7.16%)
      v_proj: 5,242,880,000 (0.15%) 48x (7.16%)
      scaled_dot_product_attention: 6,710,886,400 (0.19%) 48x (9.16%)
        qk: 3,355,443,200 (0.10%) 48x (4.58%)
        av: 3,355,443,200 (0.10%) 48x (4.58%)
      to_proj: 5,242,880,000 (0.15%) 48x (7.16%)
    norm2: 3,276,800 (0.00%) 48x (0.00%)
    ffn: 42,152,755,200 (1.20%) 48x (57.53%)
      linear1: 14,050,918,400 (0.40%) 48x (19.18%)
      linear2: 14,050,918,400 (0.40%) 48x (19.18%)
      linear3: 14,050,918,400 (0.40%) 48x (19.18%)
  norm: 3,276,800 (0.00%)
  lm_head: 164,682,137,600 (4.68%)

total = 3,517,087,744,000 FLOPs

# 配置
vocab_size：50,257
context_length：16,384
num_layers：48
d_model：1,600
num_heads：25
d_ff：4,288
# 输入[1, context_length, d_model]
TransformerLM
  token_embeddings: 0 (0.00%)
  48x TransformerBlock: 130,947,848,601,600 (98.03%)
    norm1: 52,428,800 (0.00%) 48x (0.00%)
    mha: 2,053,531,238,400 (1.54%) 48x (73.79%)
      q_proj: 83,886,080,000 (0.06%) 48x (3.01%)
      k_proj: 83,886,080,000 (0.06%) 48x (3.01%)
      v_proj: 83,886,080,000 (0.06%) 48x (3.01%)
      scaled_dot_product_attention: 1,717,986,918,400 (1.29%) 48x (61.73%)
        qk: 858,993,459,200 (0.64%) 48x (30.87%)
        av: 858,993,459,200 (0.64%) 48x (30.87%)
      to_proj: 83,886,080,000 (0.06%) 48x (3.01%)
    norm2: 52,428,800 (0.00%) 48x (0.00%)
    ffn: 674,444,083,200 (0.50%) 48x (24.23%)
      linear1: 224,814,694,400 (0.17%) 48x (8.08%)
      linear2: 224,814,694,400 (0.17%) 48x (8.08%)
      linear3: 224,814,694,400 (0.17%) 48x (8.08%)
  norm: 52,428,800 (0.00%)
  lm_head: 2,634,914,201,600 (1.97%)

total = 133,582,815,232,000 FLOPs
```

```
Q/K/V/O、FFN和lm_head的FLOPs随序列长度线性增长，QK和AV随二次增长，从1,024增加到16,384后，attention的两个二次复杂度矩阵乘法成为主要计算开销。
```

### 4 Training a Transformer LM

#### Problem (learning_rate_tuning)

```
===== lr=1.0 =====
24.16925811767578
23.212156295776367
22.560260772705078
22.042261123657227
21.603618621826172
21.218891143798828
20.873802185058594
20.559412002563477
20.26968765258789
20.000328063964844
===================
===== lr=10.0 =====
19.545459747314453
12.509095191955566
9.221169471740723
7.214581489562988
5.843810558319092
4.845188140869141
4.08627462387085
3.491837978363037
3.0154764652252197
2.6268150806427
===================
===== lr=100.0 =====
17.2154483795166
17.2154483795166
2.9537038803100586
0.07068878412246704
1.1358969903031284e-16
1.266027741460506e-18
4.2631605994798736e-20
2.53959392234768e-21
2.178628085296353e-22
2.4206976271281106e-23
===================
===== lr=1000.0 =====
25.024805068969727
9033.9541015625
1560306.125
173567392.0
14058958848.0
887281352704.0
45550124662784.0
1959761096474624.0
7.223261395523994e+16
2.319469256816722e+18
===================
```

```
在前10次迭代中，lr=1时loss稳定但缓慢下降；lr=10时下降速度明显加快；lr=100时loss在短暂持平后迅速下降到接近0，收敛最快。相比之下，lr=1000导致更新步长过大，loss呈爆炸式增长并发散。
```

#### Problem (adamw_accounting)

##### (a) 运行AdamW需要多少峰值内存？请按参数、激活值、梯度、优化器状态的内存占用对你的答案进行分解。用batch_size和模型超参数vocab_size、context_length、num_layers、d_model、num_heads表示你的答案。假设d_ff = (8/3) × d_model。

```
Parameters:
  token_embeddings: vocab_size * d_model
  num_layersx TransformerBlock:
    norm1: d_model
    mha:
      q_proj: d_model ** 2
      k_proj: d_model ** 2
      v_proj: d_model ** 2
      o_proj: d_model ** 2
    norm2: d_model
    ffn:
      linear1: d_model ** 2 * (8 / 3)
      linear2: d_model ** 2 * (8 / 3)
      linear3: d_model ** 2 * (8 / 3)
  norm: d_model
  lm_head: vocab_size * d_model
  
parameters = (2 * vocab_size + 1) * d_model + num_layers * ((1 + 1 + 3 * 8 / 3 * d_model + 4 * d_model) * d_model)
		   = d_model * (2 * vocab_size + 1 + num_layers * (12 * d_model + 2))
		   = 12 * num_layers * d_model^2 + (2 * num_layers + 2 * vocab_size + 1) * d_model
gradients = parameters
states = parameters * 2

activation 
	= num_layers * (
            batch_size * context_length * d_model + 
            5 * batch_size * context_length * d_model + 2 * batch_size * num_heads * context_length * context_length +
            batch_size * context_length * d_model +
            batch_size * context_length * d_model + 
            batch_size * context_length * d_model + 4 * batch_size * context_length * d_ff +
            batch_size * context_length * d_model) + 
        batch_size * context_length * d_model +
        batch_size * context_length * d_model +
        batch_size * context_length * vocab_size + 
        batch_size * context_length
    = num_layers * (
            10 * batch_size * context_length * d_model + 
            4 * batch_size * context_length * d_ff +
            2 * batch_size * num_heads * context_length * context_length) +
    	batch_size * context_length * (2 * d_model + vocab_size + 1)
    = batch_size * context_length * 
    	(num_layers * (10 * d_model + 4 * d_ff + 2 * num_heads * context_length) + 2 * d_model + vocab_size + 1)
      
memory = (4 * parameters + activation) * 4B
```

##### (b) 用GPT-2 XL形状的模型实例化你的答案，得到一个只依赖batch_size的表达式。在80GB内存内能容纳的最大batch size是多少？

```
# 内存常用GB指代GiB, 假设80GB为80GiB
# 前面计算GPT-2 XL参数量1,640,452,800

memory = 4B * (4 * 1640452800 + 1024 * (48 * (10 * 1600 + 4 * 4288 + 2 * 25 * 1024) + 2 * 1600 + 50257 + 1) * batch_size)
	   = 26247244800 + 4096 * (48 * 84352 + 53458) * batch_size (B)
	   = 26247244800 + 4096 * 4102354 * batch_size (B)
	   = 16,803,241,984 * batch_size + 26,247,244,800
	   
max_batch_size = (80 * 2^30 - 26,247,244,800) // 16,803,241,984 = 3
```

##### (c) AdamW更新一次需要进行多少次浮点运算？

```
# 乘法 + 减法
p.data -= lr * weight_decay * p.data
# 乘法 + 乘法 + 加法
m_hat = betas[0] * m + (1 - betas[0]) * grad
# 乘法 + 乘法 + 平方 + 加法
v_hat = betas[1] * v + (1 - betas[1]) * torch.pow(grad, 2)
# 平方根 + 加法 + 除法 + 乘法 + 减法
p.data -= lr_hat * torch.divide(m_hat, (torch.sqrt(v_hat) + eps))

total = 14P FLOPs
```

##### (d) 模型FLOPs利用率MFU定义为观测吞吐量与硬件理论峰值FLOP吞吐量之比 。NVIDIA H100 GPU对"float32"运算的理论峰值为495 teraFLOP/s。假设你能达到50%的 MFU，在单H100上训练GPT-2 XL 400K步、batch size为1024，需要多长时间？按照反向传播的FLOPs是前向传播的两倍的假设。

```
# 前面计算batch_size=1一次前向矩阵乘法FLOPs为3,517,087,744,000 FLOPs
# 前面计算GPT-2 XL参数量为1,640,452,800

one_step_optimizer = 14 * 1,640,452,800 = 22,966,339,200 FLOPs
one_step_forward = 1,024 * 3,517,087,744,000 = 3,601,497,849,856,000 FLOPs
one_step_total = 22,966,339,200 + 3 * 3,601,497,849,856,000 = 10,804,516,515,907,200 FLOPs

time = 400 * 10^3 * 10,804,516,515,907,200 / (0.5 * 495 * 10^12) = 10,804,516.5159072 * 400 * 2 / 495 ~= 17,461,845s ~= 202days
```

### 7 Experiments

#### Problem (experiment_log)

训练脚本[cs336_basics/train.py](./cs336_basics/train.py)周期性把train loss/val loss/lr写入 TensorBoard，并保存checkpoint

[scripts/draw.py](./scripts/draw.py) 用EventAccumulator读取事件文件并生成全部曲线图

每个run的目录名即超参，如 batch_lr_scan_128_0_0030表示[batch 128, lr 3e-3]，全部run的总token数均为 327,680,000

###### **LR × batch 扫描 (TinyStories, 最终/最小val loss)**

| batch | steps | lr=1e-4 | 3e-4 | 1e-3 | 3e-3 | 1e-2 |
|---|---|---|---|---|---|---|
| 16 | 80000 | 1.5924 | 1.4685 | 1.4203 | 1.8272 | 2.0589 |
| 32 | 40000 | 1.6244 | 1.4590 | 1.3905 | 1.5912 | 2.0769 |
| 64 | 20000 | 1.6911 | 1.4748 | 1.3802 | 1.3527 | 2.0612 |
| 128 | 10000 | 1.7979 | 1.5251 | 1.3842 | 1.3413 | 2.1200 |

###### 发散测试 (TinyStories, batch=128, 最终 val loss)

- lr=3e-2 → 2.6374

- lr=1e-1 → 3.2924

- lr=3e-1 → 3.6090

- lr=1.0 → 3.5121 (该run step 10 train loss 11.48, 峰值432.5，val loss峰值326.1)

###### 消融 (TinyStories, batch=128, lr=3e-3, 最终 val loss)

| 变体 | val loss |
|---|---|
| baseline (SwiGLU + pre-norm + RoPE + RMSNorm) | 1.3413 |
| 去RMSNorm (lr=3e-3) | 发散(train冲到6.8e32，val全NaN) |
| 去RMSNorm (lr=3e-4) | 1.5432 |
| post-norm | 1.3882 |
| NoPE | 1.3984 |
| SiLU (d_ff=2048对齐参数量) | 1.3510 |

###### 主实验 (OpenWebText)

batch=128，lr=3e-3，10000步，train loss 4.08，val loss 3.9505

#### Problem (learning_rate)

##### (a) 对学习率进行扫描，报告最终损失。

```
固定其他超参，在{1e-4, 3e-4, 1e-3, 3e-3, 1e-2}×{16, 32, 64, 128}的网格上各跑一个 run，全部使用相同的seed和cosine schedule。
```

![fig_batch_lr_scan_train_ema](figures/fig_batch_lr_scan_train_ema.png)

![fig_batch_lr_scan_val](figures/fig_batch_lr_scan_val.png)

![fig_batch_lr_scan_heatmap](figures/fig_batch_lr_scan_heatmap.png)

```
最优配置为batch=128、lr=3e-3，val loss=1.3413。lr=1e-2 在所有batch下都显著变差，lr=1e-4偏低。
```

##### (b) 发散点与最优LR的关系

```
由于RMS、梯度裁剪和余弦调度最终lr为1e-6，本实验设置下loss不会出现inf/NaN(在学习率100.0时也未NaN)，因此观察到loss显著高于随机初始化基线(ln(vocab_size)=ln(10000)≈9.21)，即优化器把参数推出了可学习的吸引域，便认为其发散。
```

![fig_divergence](figures/fig_divergence.png)

```
lr=1.0的step 10时train loss便达到11.48，峰值冲到432.5，可以认定该学习率过高导致发散；lr=3e-2到3e-1全程未爆炸，只是收敛质量差，属于次优而非发散。发散阈值比最优学习率高约2个数量级。
```

#### Problem (batch_size_experiment)

##### (a) 把批量大小从1一直变化到GPU内存上限。至少尝试几个中间的批量大小，包括像64和128这样常用的大小。

![fig_batch_lr_scan_heatmap](figures/fig_batch_lr_scan_heatmap.png)

```
最优LR随batch增大而升高：batch 16/32的最优LR为1e-3，batch 64/128的最优LR为3e-3
同一LR下小batch并不必然更差，LR的选择对最终损失的影响比batch本身更大，lr=1e-2在所有batch下都显著变差
```

#### Problem (generate)

```sh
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
```

```
Once upon a time, there was a little girl named Lily who lived in a small village. She loved to explore and one day she found a blue door with the word "ball" on it. Lily was so excited that she ran out of the door and opened it wide. 
The day passed if she ended with a sore tummy. To her surprise, it was coming from the blue door. With her new discovery, she ran back to her house and explained what had happened. 
When she got there, she showed her mother the yellow door. Her mother was so proud of her and asked what she had discovered. Lily proudly showed her mother the gold and taught her that to love money and joy she has in store the most precious things in life.
Lily taught her mother a valuable lesson about love and kindness. With kindness, she made sure to love spending more days playing with outings and sweetheart. 
The moral of this story is that love is important, share value, by not showing kindness or ruff toothSqueaky over any point until friends take instructions on two stew and become reminded of". 
At the end of the week, Lily realised that even though she had zero luxury will en histor classroom punished by her advise from selling Thomas. 
Moral: makeup helps create someone's friendship stronger than begin by found.
<|endoftext|>
```

```
共276tokens
前2/3语法完整、剧情连贯，明显优于随机文本。后半段开始漂移，是小模型长序列采样的典型退化。影响生成质量的两个因素，一是temperature 1.2偏高，增大了多样性，但也加剧了长文本的漂移，二是top_p 0.9在生成时保留了过多低概率词，约束变弱。
```



#### Problem (layer_norm_ablation)

##### 移除所有RMSNorm然后训练。之前的最佳学习率下会发生什么？通过使用更低的学习率，你能获得稳定性吗？

![fig_ablation](figures/fig_ablation.png)

```
去掉全部RMSNorm后在最优LR下训练直接发散(train loss 冲到6.8e32、val全NaN)；把LR降到3e-4后可以训练，最终val 1.5432，比基线1.3413明显更差。说明RMSNorm对训练的稳定性至关重要，低LR只能部分弥补其缺失。
```

#### Problem (pre_norm_ablation)

##### 把前归一化 实现改成后归一化的。用后归一化模型训练，看看会发生什么。

```
post-norm变体最终val 1.3882，比pre-norm基线1.3413差约0.047，训练初期差距更明显。pre-norm的干净残差流确实带来更好的收敛。
```

#### Problem (no_pos_emb)

##### 修改带RoPE的Transformer，彻底去掉位置信息嵌入，看看会发生什么。

```
去掉RoPE最终val 1.3984，比 RoPE 基线1.3413差约0.057。有因果掩码的decoder-only模型理论上能隐式推断位置，但显式的RoPE仍带来稳定收益。
```

#### Problem (swiglu_ablation)

```
SiLU无门控，d_ff=2048以对齐参数量，最终val 1.3510，与SwiGLU基线 1.3413差距很小。在这个17M参数规模上，门控机制的收益不明显，与Shazeer论文中更大规模实验的结论强度不同。
```

#### Problem (main_experiment)

##### 用和TinyStories一样的模型架构和总训练词元次数，在OpenWebText上训练。这个模型表现怎么样？

![fig_main_experiment](figures/fig_main_experiment.png)

```
最终val loss 3.9505，远高于TinyStories的1.3413。OWT是网页爬取语料，词汇多样性、主题范围和信息密度都远高于TinyStories，同样的模型规模和算力下可预测性更低，因此损失更高；这不能理解为模型在OWT上训练得差，而是数据难度本身更高。
```

```sh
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
```

```
In a small town, there was a third government shutdown and part of a conference that passed into effect when the government opened a national emergency fund.

It was a crack at corruption and illegal opposition, now with crony capitalism that the government allowed the military to back down, at least in the face of increasing government and other laws.

During the first 52 days of the peace process that led to the collapse of the working class, the police blocked the two men and demanded their pensions to be dismantled.

"We need to stop the middle class," Lassau, an authoritarian, angry President Trump's office said in a news release, announcing it to a country that might not dare to leave the country, with much of the left of the protesters returning from his offices or to the citizenry of the left.

Still, it was time for the grassroots organizers to rebuild the house and advance social transformation around the world. At a meeting hosted by communist chairman Li Yiwevar Ys Haikin, the newly elected CEO of Yiwevar Yusengjawi , who led the resistance to the presidency.

Indeed, in response to Tshamansai's comments on the man's performance, Li Yiwevar's comments went further in the political landscape, as did a possible South African agenda in Brazil.

"The group we have taken to the streets of Chaturhales to change our approach and to switch between a hardened race and even less progressive constituency," said Yusengjawi in the crowd.

The assembly, which will be in great detail on Monday, is to become the scapegoats in Brazil – mostly South African; South Africa; Brazil; Haiti; and Australia.

"The first mission was to build a space for the working class of this nation and see it as the way it will be used," Yusengjawi said.

Tsibirska promised in his visit in a barbeque called "Bombrae-Base" and met a few friends.

"It's really important to be a democratically elected representative from the ruling class," he said.

Sandy Foulkes, senior policy counsel for city council, said: "We are friends and have good options for moving the party to the truth of the problems that go into our party without getting used to it."

"We are told to meet with various political leaders," he said.

Ch Wales Bialed Foulkes

The provincial opposition Labor leader, former prime minister Van Vijmeyer, last week said they intend to abstain from the security of European Union's domestic politics, "to safeguard human rights and our rights. We are willing to accept the candidate's invitation as a practical matter."

"We must still not approach members of the cabinet, but there is already a need for innovation. At the same time we should invest in planning and engineering the future," he said.

"This decision was submitted to Sir Bennay Kankaj today."

Hannah Moussa, deputy prime minister for foreign affairs, said the delay was the likely result of the talks as part of which Prime Minister Shinzo Abe said it is working to safeguard the politicaland social freedoms of the governed and independence or those of State parties.

Sandy Foulkes, director of the Central Bank's Bidence Council, said the decision is "much more fruitful".

"Every country which has a small government in it is normally much more capable than what the central government does with the autonomy and the democratic rights of the people. It would have to bemore easily accessible to the very public people."<|endoftext|>
```

```
共773 tokens
句式合法，但存在大量幻觉，话题从政府停摆漂移到巴西、欧盟。OWT数据分布远比TinyStories复杂，同一17M参数模型和327.68M token的训练不足以建模这种复杂度，模型的能力只能覆盖高频实体碎片，生成时拼回新闻模板。
```

