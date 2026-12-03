# Transformer From Scratch

本仓库实现了对 Transformer base 模型的复现，下面详细介绍 Transformer 训练以及推理的过程。
## 背景

具有LSTM和GRU机制的RNN，在当时被广泛认为是序列建模和转换的前沿方法。此后，众多研究持续推动了RNN和Encoder-Decoder架构的发展边界。但RNN的顺序性质导致了训练样本无法并行化计算，以及内存限制（RNN的Encoder输出一个固定大小的张量，称为上下文，作为Decoder的输入，进行Seq2Seq的计算，但对于长序列，固定大小的张量可能无法记住序列中的所有信息）都导致了RNN的局限性。

注意力机制在当时已成为高效的Seq2Seq模型的重要组件，能够无需考虑输入或输出序列的依赖距离。Transformer 利用这种机制，完全摒弃了RNN的循环结构，而只使用注意力机制来捕捉输入与输出之间的全局依赖关系。Transformer 具有**显著更高的并行化能力，且效果强于现有的各种序列模型**。

## 模型架构

### 模型架构

Transformer 的编码器和解码器都使用重复堆叠的 $n$ 个注意力块，解码器将注意力块处理的序列输入到全连接层中，最后由 softmax 输出概率分布。

编码器是由六块相同的注意力块堆叠而成的，每一块包含两个子层：
1. 多头自注意力层(MHA)；
2. 逐位前馈网络（FFN），这里的逐位是指对每个token使用全连接层，把所有输出后的token按原位置拼接在一起。
3. 在两个子层输出之后，我们还要进行一次暂退法。
在两个子层的每个部分，我们都引入残差连接 $h(x)=x+f(x)$，然后进行层归一化(LN)。对于每个子层，输出的维度均为 512.

解码器也是由六块相同的注意力块堆叠而成的，但解码器的注意力块不同于编码器的注意力块，每一块除了编码器的两层，在前面还有一层掩码多头自注意力（这是为了防止模型把注意力投向后续位置，第 $i$ 个位置的预测结果只能依赖于小于 $i$ 的位置上已知的输出）。在三个子层的每个部分，与编码器相同，引入残差连接与层归一化。

详细代码见`model/transformer.py`，`model/transformer_layer.py`。

### 各层及其实现细节

#### 多头注意力层

注意力函数是一个映射，将查询向量(query)，键值对(key-value pair)映射成一个输出：$$\mathrm{Attention}(q,k,v)=\alpha(q,k)v$$这里 $\alpha(q,k)$ 是查询向量和键的兼容性函数，生成值向量每个分量的权重。Transformer选择 $\alpha(q,k)=qk^T$。由于现代的GPU加速了并行计算，因此我们把点积注意力写成矩阵形式，同时计算所有键值对的注意力权重：$$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}(\frac{QK^T}{\sqrt{d_k}})V$$加性注意力也是一个很常用的兼容性函数，但是速度不如点积注意力，还要额外存储一个权重。当 $d_k$ 较小时，两种机制表现相似；但在较大的 $d_k$ 值下，加性注意力优于点积注意力。这是因为当 $d_k$ 较大时，点积的值会非常大，导致softmax函数进入梯度极小的区间，因此梯度消失。因此我们在点积的基础上除以 $\sqrt{d_k}$。

我们还将查询、键和值通过不同的线性投影，分别投影 $h$ 次，对于每个投影后的查询、键与值，我们同时进行注意力函数的运算，产生 $d_v$ 维度的输出（注意力头）。将这些输出拼接起来再次投影，得到最终的值。这个过程就叫做多头注意力。

我对多头注意力的直观理解是：不同的线性投影会分别关注查询、键、值的不同方面，进而产生的输出（注意力头）也是对原序列的不同角度的观测。我们将这些头拼接起来，再进行学习，是为了判断哪些角度的观测有助于理解句子的语义。

在 Transformer 中，我们使用 $h=8,d_k=d_v=d_{model}/h=64$。由于每个头的维度减小，总计算成本与全维度单头注意力相似。

我们在 Transformer 中使用了三处多头注意力：
1. 在编码器块的第一个子层中使用，**所有的键、值、查询都是编码器前一层的输出**。由于点积注意力，编码器的每个位置都可以关注到前一层所有位置的信息。
2. 在解码器块的第一个子层中使用，这里使用了掩码自注意力，**所有的键、值、查询都是解码器前一层的输出**。
3. 在解码器块的第二个子层使用，这里**查询来自前一个解码器层，而键和值来自编码器的输出**，这使得解码器的每个位置都能对输入序列中的所有位置进行注意，从而模仿了Seq2Seq模型的注意力机制。

多头注意力的代码实现如下：

```python
class MultiHeadAttention(nn.Module):
    """
    应用于Transformer的多头注意力模块。
    """

    def __init__(self, embed_dim=512, num_heads=8, dropout=0.1):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.key = nn.Linear(embed_dim, embed_dim)
        self.query = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.outproj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.head_dim = self.embed_dim // self.num_heads

    def forward(self, query, key, value, attn_mask=None):
        """
        并行计算所有注意力头（可能带有掩码）的注意力输出。
        N表示批量大小, S表示源序列长度, T表示目标序列长度, 
        E代表Embedding维度。
        输入：
        - query: 用作查询的张量, query.shape = (N,S,E)
        - key: 用作键的张量, key.shape = (N,T,E)
        - value: 用作值的张量, value.shape = (N,T,E)
        - attn_mask: 掩码, mask[i,j] == 0代表原序列中第i个token不会影响查询中第j个token。
        """

        N,S,E = query.shape
        T = value.shape[1]

        Q = self.query(query)
        .reshape((N,S,self.num_heads, self.head_dim))
        .transpose(1,2)
        K = self.key(key)
        .reshape((N,T,self.num_heads, self.head_dim))
        .transpose(1,2)
        V = self.value(value)
        .reshape((N,T,self.num_heads, self.head_dim))
        .transpose(1,2)

        # 这里转置的原因是，torch.matmul只会取shape的末两位进行矩阵乘法，
        # 我们做的是 N * self.num_heads 个矩阵乘法，因此需要把第二、三个维度互换。
		
        scores = torch.matmul(Q, K.transpose(-2,-1)) / math.sqrt(self.head_dim) 
        # shape = (N,self.num_heads,S,T)

        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, float('-inf'))
            # 把掩码对应的位置替换为负无穷。这里是因为我们要做softmax，
            # 替换为负无穷后softmax之后值仍然为0.
            # 如果softmax之后赋0，所有维度数值之和就不为1了，还要进行一次归一化，比较麻烦。
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_drop(attn_weights)

        output = torch.matmul(attn_weights,V) 
        # output.shape = (N,self.num_heads,S,self.head_dim)
        output = output.transpose(1,2).contiguous().reshape(N,S,-1)
        output = self.outproj(output)
        return output
```

#### 逐位前馈网络

除了注意力子层外，编码器和解码器的每一层都包含全连接的前馈网络。该网络分别且独立的应用于每个位置，这意味着，对于每个位置的token，FFN都使用相同的权重和偏置：$$FFN(x)=\max(0,xW_1+b_1)W_2+b_2$$输入和输出的维度均为 $d_{model}=512$，隐藏层维度 $d_{ff}=2048$。此处代码比较简单，省略。

#### 位置编码

由于 Transformer 不包含RNN 或CNN结构，为了使模型能够利用序列的顺序信息，我们需要注入关于标记在序列中相对或绝对位置的信息。

我们在编码器块与解码器块之前对输入嵌入“位置编码（Positional Encoding）。位置编码的维度与嵌入的维度相同。我们使用固定的位置编码：$$\begin{array}{c}
PE_{(pos,2i)}=sin(pos/10000^{2i/d_{model}})\\
PE_{(pos,2i+1)}=cos(pos/10000^{2i/d_{model}})
\end{array}$$
其中 $pos$ 代表位置，$i$ 代表维度。原序列的每个维度分量都对应一个正弦波，波长从 $2\pi$ 到 $2\pi \times 10000$。位置编码的代码实现如下：

```python
class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim=512, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(0.1)
        assert embed_dim % 8 == 0
        pe = torch.zeros(1, max_len, embed_dim)
        pos = torch.arange(max_len).unsqueeze(1)
        div_term = 10000.0 ** (-torch.arange(0,embed_dim,2) / embed_dim)
        angles = pos * div_term
        pe[0,:,0::2] = torch.sin(angles)
        pe[0,:,1::2] = torch.cos(angles)
        self.register_buffer('pe',pe)  # 在训练时不求pe的梯度

    def forward(self,x):
        N,S,D = x.shape
        output = x + self.pe[:,:S,:]
        output = self.dropout(output)
        return output
```

## 训练

### 数据加载

先把 WMT14 下载到本地。WMT14 涵盖了5个语言对，在这里我选用德语-英语语言对，因为它是原 Transformer 论文进行训练的任务，而且规模中等，比较适合我的电脑进行训练。我们可以直接使用 Hugging Face 提供的数据集，它已经为我们做了预处理，划分好了训练集、验证集与测试集。

加载数据后，需要进行数据处理：
- 剔除空行；
- WMT14语料中也有漏译，以及错位的句对，我们要注意并将其删除；
- 由于硬件原因，我没有办法直接处理过长的句子，因此需要删除过长的句子。
Hugging Face 的 dataset 包有非常好的清洗函数 `filter`，可以根据特定规则对数据清洗。注意**只对训练集进行清洗**。

数据清洗后，我们用 tokenizers 包进行分词。分词的过程要分为四步：
- Normalizer：对输入归一化；
- PreTokenizer：把文本按照字节切分；
- Model：把每个字节变为 token，并把它们映射到给定的ID上。
- PostProcessor：应用所有其他变换（例如加特殊字符）

```python
tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
tokenizer.decoder = ByteLevelDecoder()
trainer = BpeTrainer(
    vocab_size=37000,
    min_frequency=2,
    special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"],
)

tokenizer.train(["train.en", "train.de"],trainer)

bos_id = tokenizer.token_to_id("[BOS]")
eos_id = tokenizer.token_to_id("[EOS]")
tokenizer.post_processor = TemplateProcessing(
    single="[BOS] $A [EOS]",
    special_tokens=[("[BOS]", bos_id),("[EOS]", eos_id)],
)
tokenizer.save("bpe_37k.json")
```

### 构建迭代器

下一步是构建迭代器。迭代器的目的是，根据分词后得到的元组 (src_tensor, tgt_tensor) 列表，输出模型需要的输入，这些都放在一个对象`batch`里供模型抓取：
- `batch.src`：补齐 `<pad>` 后的源句矩阵；
- `batch.tgt`：补齐并去掉最后，一列的目标句（给 Decoder 当输入）
- `batch.tgt_y`：补齐并去掉第一列的目标句（用来算损失的 `label`）
- `batch.src_mask`：标记`src`哪里不是`<pad>`；
- `batch.tgt_mask`：标记`tgt`哪里不是`<pad>`，并不偷看未来的词；
- `batch.ntokens`：`tgt_y`中有效token的总数。

我们使用 `torch.utils.data` 中自带的`DataLoader`类来构建迭代器。这个类有几个常用的参数：
- `dataset`: 要读取的数据集对象，我们在上一步已经实现；
- `batch_sampler`：自定义抽样方式；
- `num_workers`：开几个子进程在后台加载数据，这里我们设为2；
- `collate_fn`：自定义堆叠方式；
- `pin_memory`：是否用锁页内存，用GPU训练时能加快内存到显存的拷贝。

我们的`batch_sampler`把全部句子打乱，分成若干个`pool`，再在每个`pool`里按长度从小到大排序，这样保证了每个`epoch`的分组具有随机性。之后，我们依次按 token 预算，只要没超预算，就可以把句子放到一个批次里。这样，我们就构造了若干个具有大致相同的 token 预算的批次，也节省了很多显存！

`batch_sampler`的类定义，与`collate_fn`函数的实现，请参考`train/Iterator.py`。

### 训练流程

接下来就可以训练了。我们按下面的流程进行训练：
- 前向传播；
- 计算损失函数，这里使用 LabelSmoothingLoss，反向传播计算梯度；
- 以一个 `accum_iter=10` 为单位的批次为单位，进行一次梯度裁剪，优化，更新学习率，并清零梯度以备下次计算（原论文一步处理25k token，但我的电脑没法跑这么多，所以我分十次循环来跑，一次跑2.5k）；
- 每隔固定的步长进行一次验证，计算困惑度与平均损失，记录模型权重。

训练到一定步数时，模型完成训练，训练自动停止。

首先我们介绍损失函数。LabelSmoothing构造了软目标矩阵，降低了正确目标的权重，使其不再绝对正确，把剩余的权重平均分给其他目标，降低了模型过拟合的可能性。我们对模型输出的序列与LabelSmoothing生成的序列进行KL散度损失计算，构成了我们的损失函数。

```python
class LabelSmoothingLoss(nn.Module):
	def forward(self, log_probs, target):
		assert log_probs.size(1) == self.vocab_size
		with torch.no_grad():
            true_dist = torch.full_like(log_probs, self.smoothing / (self.vocab_size - 2))
            true_dist.scatter_(1, target.unsqueeze(1), self.confidence)
            true_dist[:, self.pad_idx] = 0.0
            pad_mask = (target == self.pad_idx)
            if pad_mask.any():
                true_dist[pad_mask] = 0.0
        return self.criterion(log_probs, true_dist)
```

我们使用 Adam 优化器，相关参数均复现原论文。训练过程中，我们根据如下公式调整学习率：$$lr=d_{model}^{-0.5}\cdot \min(stepn^{-0.5},stepn\cdot warmupstepn^{-1.5})$$对前 $warmupstep$ 步，学习率线性增加，之后按步数的平方根倒数成比例地减小。我还编写了断点续训函数，具体请参考`train/train.py`。

## 推理

通过训练保存的最佳模型架构，我们可以进行推理任务来衡量模型的性能。

首先，我们取步数最大的最后五个模型取平均，并切换到 `model.eval()`，这能缓解训练末期的震荡，稳定提升BLEU。

我们加载测试集，将测试集分为源码`src`和译码`tgt`，然后构建迭代器。注意此时迭代器的`shuffle`参数应关闭！在堆叠时，我们也要用`pad`补齐源码，但不需要补齐译码（因为译码是用于计算BLEU的，是直接拿字符串来计算）。

打包后，源句先进行编码得到上下文变量 `memory`，随后进行解码。我们使用**束搜索**的策略进行译句的选取。

解码序列`ys`从`<bos>`起步，将解码序列与`memory`一起输入模型的解码器中，会输出一个长度为词表大小的向量，给出每个词可能出现的概率。我们选取前四名放入备选，（但实际会多取一倍，防止直接生成`<eos>`凑不够四条）记录下它们在词表中的位置`next_tokens`，以及它们要放入的是第几条搜索路径`parent_beams`。

这八条路径可能已经出现完成的句子（即这步预测的结果是`<eos>`），如果前四名中有完成的句子，我们把它放进这条句子可能出现的备选库`finished_hyps[b]`中。除去这些句子，我们从高到低选择四个未完成的句子，作为下一轮的四个父路径继续生成。

完成的句子要经过归一化。因为我们使用对数`softmax`计算分数，句子越长，它要加的负数就越多，因此长句天生就要比短句分数低。我们可以使用下面的公式缓解：$$s = s / (\frac{(5.0+len(src))}{6.0})^{0.6}$$
那如何判断束搜索终止呢？一个方法是直接从头到最大长度（我们设为`len(src) + 50`）全部遍历，但这样可能会耗时非常久。

我们看还没选完的四条备选路径，能否提前终止它们呢？它们的最大得分是可以算出来的。目前分数最高的那条，如果继续往下生成，它的总分也只能维持在现在的分数，不可能变大。同时，长度惩罚会随着句子变长而变大，因此，后面四条备选路径的得分上界为：$$sup=max_i\{score\}/max(lp)$$如果理论上界比已经拿到的最差的备选还要差，后面怎么样也没法超过前四名了，我们可以直接结束计算。没终止的话，我们就要把四条路径记录好，拼接回`ys`上，再更新分数。

所有束搜索终止后，我们可以选择得分最高的那个作为我们的译句了。最后我们用译码和`tgt`对比计算BLEU。

