## 摘要

主流的Seq2Seq学习模型基于Encoder-Decoder架构的RNN与CNN，表现最佳的模型通过Bahandau注意力机制，使注意力池化连接Encoder与Decoder。

基于以上研究背景，一种全新的简单网络架构应运而生——Transformer。该架构完全基于注意力机制，而不使用RNN和CNN的模块。

在两个机器翻译任务上的实验表明，Transformer在质量上优于现有方法，同时具备更高的并行性，训练所需时间显著减少。通过在大量和有限的数据上成功应用Transformer，该模型在其他任务上具有良好的泛化能力。

## Background

RNN，尤其是对于LSTM和GRU，在当时被广泛认为是序列建模和转换的前沿方法。此后，众多研究持续推动了RNN和E-D架构的发展边界。但RNN的顺序性质导致了训练样本无法并行化计算，以及内存限制（RNN的Encoder输出一个固定大小的张量，称为上下文，作为Decoder的输入，进行Seq2Seq的计算，但对于长序列，固定大小的张量可能无法记住序列中的所有信息）都导致了RNN的局限性。

注意力机制在当时已成为高效的Seq2Seq模型的重要组件，能够无需考虑输入或输出序列的依赖距离。我们利用这种机制，完全摒弃了RNN的循环结构，而只使用注意力机制来捕捉输入与输出之间的全局依赖关系。Transformer具有**显著更高的并行化能力，且效果强于现有的各种序列模型**。

已有的模型同样在为了减少顺序计算而努力，在这些模型中，连接任意两个输入或输出位置信号所需的运算次数，随位置间距离增加而增长。

## 模型构造

Transformer 的编码器和解码器都使用重复堆叠的 $n$ 个注意力块，解码器将注意力块处理的序列输入到全连接层中，最后由 softmax 输出概率分布。

编码器是由六块相同的注意力块堆叠而成的，每一块包含两个子层：
1. 多头自注意力机制；
2. 按位置的全连接网络（FFN），这里的按位置是指对每个token使用全连接层，输出一个token后按原位置拼接在一起。
在两个子层的每个部分，我们都引入残差连接 $h(x)=x+f(x)$，然后进行层归一化(LN)。对于每个子层，输出的维度均为 512.

解码器也是由六块相同的注意力块堆叠而成的，但解码器的注意力块不同于编码器的注意力块，每一块除了编码器的两层，在前面还有一层掩码多头自注意力（这是为了防止模型把注意力投向后续位置，第 $i$ 个位置的预测结果只能依赖于小于 $i$ 的位置上已知的输出）。在三个子层的每个部分，与编码器相同，引入残差连接与层归一化。

![[Pasted image 20261127180319.png]]

下面我们分别介绍Transformer模型引进的新机制。
### 多头自注意力机制

注意力函数是一个映射，将查询向量(query)，键值对(key-value pair)映射成一个输出：$$\mathrm{Attention}(q,k,v)=\alpha(q,k)v$$
这里 $\alpha(q,k)$ 是查询向量和键的兼容性函数，生成值向量每个分量的权重。Transformer选择 $\alpha(q,k)=qk^T$。由于现代的GPU加速了并行计算，因此我们把点积注意力写成矩阵形式，同时计算所有键值对的注意力权重：$$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}(\frac{QK^T}{\sqrt{d_k}})V$$加性注意力也是一个很常用的兼容性函数，但是速度不如点积注意力，还要额外存储一个权重。当 $d_k$ 较小时，两种机制表现相似；但在较大的 $d_k$ 值下，加性注意力优于点积注意力。这是因为当 $d_k$ 较大时，点积的值会非常大，导致softmax函数进入梯度极小的区间，因此我们在点积的基础上除以 $\sqrt{d_k}$。

我们还将查询、键和值通过不同的线性投影，分别投影 $h$ 次，对于每个投影后的查询、键与值，我们同时进行注意力函数的运算，产生 $d_v$ 维度的输出（注意力头）。将这些输出拼接起来再次投影，得到最终的值。这个过程就叫做多头注意力。

我对多头注意力的直观理解是：不同的线性投影会分别关注查询、键、值的不同方面，进而产生的输出（注意力头）也是对原序列的不同角度的观测。我们将这些头拼接起来，再进行学习，是为了判断哪些角度的观测有助于理解句子的语义。

在 Transformer 中，我们使用 $h=8,d_k=d_v=d_{model}/h=64$。由于每个头的维度减小，总计算成本与全维度单头注意力相似。

我们在 Transformer 中使用了三处多头注意力：
1. 在编码器块的第一个子层中使用，**所有的键、值、查询都是编码器前一层的输出**。由于点积注意力，编码器的每个位置都可以关注到前一层所有位置的信息。
2. 在解码器块的第一个子层中使用，这里使用了掩码自注意力，**所有的键、值、查询都是解码器前一层的输出**。
3. 在解码器块的第二个子层使用，这里**查询来自前一个解码器层，而键和值来自编码器的输出**，这使得解码器的每个位置都能对输入序列中的所有位置进行注意，从而模仿了已有Seq2Seq模型的注意力机制。

### 逐位前馈网络

除了注意力子层外，编码器和解码器的每一层都包含全连接的前馈网络。该网络分别且独立的应用于每个位置，这意味着，对于每个位置的token，FFN都使用相同的权重和偏置：$$FFN(x)=\max(0,xW_1+b_1)W_2+b_2$$
输入和输出的维度均为 $d_{model}=512$，隐藏层维度 $d_{ff}=2048$。
逐位前馈网络的目的是，

### 位置编码

由于我们的模型不包含RNN或CNN结构，为了使模型能够利用序列的顺序信息，我们需要注入关于标记在序列中相对或绝对位置的信息。

我们在编码器块与解码器块之前对输入嵌入“位置编码（Positional Encoding）。位置编码的维度与嵌入的维度相同。我们使用固定的位置编码：$$\begin{array}{c}
PE_{(pos,2i)}=sin(pos/10000^{2i/d_{model}})\\
PE_{(pos,2i+1)}=cos(pos/10000^{2i/d_{model}})
\end{array}$$
其中 $pos$ 代表位置，$i$ 代表维度。原序列的每个维度分量都对应一个正弦波，波长从 $2\pi$ 到 $2\pi \times 10000$。

## 为什么要使用自注意力

我们从三个角度考虑：每层的总计算复杂度，可并行化的计算量（以所需最少的顺序操作次数），以及网络中长距离依赖之间的路径长度。

假设我们处理一段序列，经过embedding之后得到 $n$ 个 token，每个 token 用一个 $d$ 维向量表示（$X\in R^{n\times d}$）。对于CNN，设卷积核宽度为 $k$，对于局部注意力，其邻域大小为 $r$。

![[Pasted image 20261127193250.png]]

对于总计算量：
- 自注意力中，所有 token 都要和全部 token 计算

## 训练

Transformer 的训练分为三步：Data Loading——Iterator——Train。

### Data Loading

Data Loading分为下面五步：
1. 获取原始平行语料，分好训练集，验证集，测试集；
2. 训练或加载分词器，配好 \[BOS] 和 \[EOS] 之后处理并存盘；
3. 用BPE(Byte-Pair Encoding) Tokenizer 把所有句子编码成ID，过滤脏数据；
4. 封装成 Pytorch 的 Dataset。

Transformer 在 standard WMT 2014 English-German dataset 上进行训练，句子采用 byte-pair encoding 进行编码，共享的源-目标词汇表约包含37000个词元。我们还使用了 WMT 2014 English-French dataset，包含360万句句子，并将词元拆成一个32000词元的词汇表。句子对根据近似序列长度进行分批处理，每批包含一组句子对，包含约25000个源词元和25000个目标词元。

下面详细介绍每一步：

我们可以通过 HuggingFace datasets 直接拉取数据集，如果有本地文件也可以直接加载：

```python
def load_text_pairs(src_path,tgt_path):
	with open(src_path, "r", encoding="utf-8") as f_src, \
		 open(tgt_path, "r", encoding="utf-8") as f_tgt:
		 return [(s.strip(), t.strip()) for s, t in zip(f_src, f_tgt)]
```

之后打乱所有句子，再按比例分配为训练集，验证集，测试集即可。

接下来我们训练分词器。分词器可以根据一定算法，把文本切成不同部分，再分别把这些 token 变化成ID，具体构成如下：
- Normalizer：对输入归一化；
- PreTokenizer：把文本按照字节切分；
- Model：把每个字节变为 token，并把它们映射到给定的ID上。
- PostProcessor：应用所有其他变换（例如加特殊字符）

我们先搭一个分词器骨架：

```python
tokenizer = Tokenizer(BPE(unk_token="[UNK]")) # unk_token 参数规定了未知的token应该用什么ID代替
tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
tokenizer.decoder = ByteLevelDecoder()
# decoder用于把pre_tokenizer分词后的词表还原为字符串
```

当然，这里的模型是要训练的。我们配置一个`BpeTrainer`：

```python
trainer = BpeTrainer(
	vocab_size=37000,
	min_frequency=2,
	special_tokens=["[PAD]", "[UNK]","[BOS]","[EOS]"],
)
```

之后，我们可以使用已有的双语训练集来训练共享词表了。由于Transformer原论文提到，两种语言使用相同的一本词表，因此我们一次把两个部分都喂给一个分词器：

```python
tokenizer.train(["train.en","train.de"], trainer)
bos_id = tokenizer.token_to_id("[BOS]")
eos_id = tokenizer.token_to_id("[EOS]")
```

之后，我们把标记句子开始的token与标记句子结尾的token添加进tokenizer的设定中，保存tokenizer的 json 文件，我们在train的过程中就可以直接使用这个tokenizer来分词了。

```python
tokenizer.post_processor = TemplateProcessing(
	single="[BOS] $A [EOS]",
	special_tokens=[("[BOS]", bos_id),("[EOS]", eos_id)],
)
tokenizer.save("wmt_shared_bpe.json")
```

接下来我们用分词器把所有句子都编码成 ID，并封装成一个Dataset类，以便后面我们建立迭代器。

### Iterator

迭代器的目的是，根据分词后得到的元组 (src_tensor, tgt_tensor) 列表，输出模型需要的输入：
- `batch.src`：补齐 `<pad>` 后的源句矩阵；
- `batch.tgt`：补齐并去掉最后一列的目标句（给 Decoder 当输入）
- `batch.tgt_y`：补齐并去掉第一列的目标句（用来算损失的 `label`）
- `batch.src_mask`：标记`src`哪里不是`<pad>`；
- `batch.tgt_mask`：标记`tgt`哪里不是`<pad>`，并不偷看未来的词；
- `batch.ntokens`：`tgt_y`中有效token的总数。
这些都放在一个对象`batch`里供模型抓取。

为了构建这么一批`batch`，我们按照下面的顺序构造Iterator：
1. 在不打乱其随机性的前提下，把句子按一定规则分批；
2. 把批内未对齐的张量用`pad`补齐；
3. 划分`tgt`与`tgt_y`；
4. 构造掩码，统计`ntokens`
5. 交给`DataLoader`封装；

其中第一条的规则是：把全部句子打乱，分成若干个`pool`，再在每个`pool`里按长度从小到大排序，这样保证了每个`epoch`的分组具有随机性。之后，我们依次按 token 预算，只要没超预算，就可以把句子放到一个批次里。这样，我们就构造了若干个具有大致相同的 token 预算的批次，也节省了很多显存！

### Train

接下来就到了训练模块了。我们输入模型架构，`Iterator`产出的`DataLoader`，进行模型的训练，输出保存好的权重文件，以及训练日志。

我们按下面的顺序进行训练：
1. 前向传播。
2. 首先进行`log_softmax`，然后进行LabelSmoothing，计算KL散度 / ntokens（损失函数）
3. 梯度累积，反向传播；
4. 以一个`accum_iter`的批次为单位，进行梯度裁剪，优化，更新学习率，清零梯度；
5. 每隔固定的步长，用`val_loader`进行验证；
6. 保存模型权重。

首先我们介绍损失函数。LabelSmoothing构造了软目标矩阵，降低了正确目标的权重，使其不再绝对正确，把剩余的权重平均分给其他目标，降低了模型过拟合的可能性。我们对模型输出的序列与LabelSmoothing生成的序列进行KL散度损失计算，构成了我们的损失函数。



我们使用了Adam优化器，相关参数 $\beta_1=0.9,\beta_2=0.98,\varepsilon=10^{-9}$。训练过程中，我们根据下面的公式调整学习率：$$lr=d_{model}^{-0.5}\cdot \min(stepn^{-0.5},stepn\cdot warmupstepn^{-1.5})$$其中 $warmupstepn=4000$。这相当于对第一个4000步，线性增加学习率；之后按步数的平方根倒数成比例地减小。

我们使用了三种正则化方法：

- 对每个子层，我们都使用暂退法(dropout)，然后与子层输入相加并实现归一化。在embedding和positional encoding的时候，我们也进行了暂退法。$p_{drop}=0.1$。
- 在训练过程中，我们使用了 label smoothing 技术，$\epsilon_{ls}=0.1$。这会增加困惑度，但准确率和BLEU分数会有所提升。




## 结论

我们对基于注意力的模型的未来发展充满期待，并计划将其应用于其他任务（非文本输入和输出模态），同时研究**局部、受限的注意力机制**，来高效处理图像（ViT），音频和视频等大尺寸输入与输出。**使生成过程不再依赖序列化**也是另一项研究目标。