# 手搓 Transformer 学习规划

**目标**：用 PyTorch 从零实现《Attention Is All You Need》里的 Encoder-Decoder Transformer。只用 `torch.Tensor` 和 `nn.Linear` / `nn.Embedding` / `nn.Dropout` 这类基础组件，**不用** `nn.MultiheadAttention` 和 `nn.Transformer`。最后在玩具任务和小型真实任务上训练通过。

> [!TIP]
> 原则是**自底向上，每写完一个模块就配一个单元测试**，至少检查 shape 和数值是否合理，确认没问题再往上搭。Transformer 的 bug 大多出在 shape 和 mask 上，越早测越省事。

## 对齐原论文的细节清单

下面每一条都要和论文一致，写代码时逐条打勾。

| # | 细节 | 论文出处 |
|---|---|---|
| 1 | **Post-LN**：`LayerNorm(x + Dropout(Sublayer(x)))` | §5.4 |
| 2 | Base 配置：`N=6, d_model=512, d_ff=2048, h=8, d_k=d_v=64, P_drop=0.1` | Table 3 |
| 3 | Dropout 用在两个地方：每个子层的输出（加残差之前），以及 embedding 和位置编码相加之后 | §5.4 |
| 4 | Embedding 乘 $\sqrt{d_{model}}$ | §3.4 |
| 5 | **三处权重共享**：src embedding、tgt embedding、pre-softmax 线性层共用一个矩阵，前提是 src 和 tgt 共享一套 BPE 词表 | §3.4 |
| 6 | 正弦位置编码 | §3.5 |
| 7 | FFN 用 ReLU | §3.3 |
| 8 | Adam(β₁=0.9, β₂=0.98, ε=1e-9) 加 Noam 学习率调度，warmup=4000 | §5.3 |
| 9 | Label smoothing ε=0.1 | §5.4 |
| 10 | Beam search：beam=4，长度惩罚 α=0.6，最大输出长度为输入长度 + 50 | §6.1 |
| 11 | Checkpoint 平均：取最后 5 个 checkpoint 的参数平均（base 模型每 10 分钟存一次） | §6.1 |
| 12 | 按 token 数分 batch：每个 batch 约 25k 个源 token 和 25k 个目标 token | §5.1 |

> [!WARNING]
> **算力**：论文是在 WMT14 En-De（450 万句对）上用 8 张 P100 训练的，base 模型训了 12 小时。单卡复现建议换成 **IWSLT14 De-En**（约 16 万句对）或 **Multi30k**。模型结构和训练策略完全按论文来，只是缩小数据规模，必要时把模型改小一点（比如 `N=3, d_model=256`）。参考值：Transformer 在 IWSLT14 De-En 上的 BLEU 一般在 30-34 之间。

---

## 推荐目录结构

```
my_transformer/
├── model/
│   ├── attention.py      # 阶段 1-2
│   ├── layers.py         # 阶段 3
│   ├── embedding.py      # 阶段 4
│   ├── encoder.py        # 阶段 5
│   ├── decoder.py        # 阶段 5
│   └── transformer.py    # 阶段 6
├── utils/
│   └── mask.py           # 阶段 2
├── data/
│   └── dataset.py        # 阶段 7
├── train.py              # 阶段 7
├── inference.py          # 阶段 8
└── tests/
    └── test_*.py         # 每个阶段对应一个测试
```

---

## 总体路线

```mermaid
flowchart LR
    A["0 准备"] --> B["1 缩放点积注意力"]
    B --> C["2 多头注意力和 Mask"]
    C --> D["3 FFN / LayerNorm / 残差"]
    D --> E["4 Embedding 和位置编码"]
    E --> F["5 Encoder 层 / Decoder 层"]
    F --> G["6 整体 Transformer"]
    G --> H["7 训练：玩具任务"]
    H --> I["8 推理：贪心解码 / Beam Search"]
    I --> J["9 进阶扩展"]
```

---

## 阶段 0：准备（约 0.5 天）

- 读论文第 3 节（Model Architecture），对照架构图把每个方框的输入、输出 shape 写下来。
- 统一符号：`B`=batch，`L`=序列长度，`d_model`=512，`h`=8，`d_k = d_model / h`。
- 环境：Python 3.10+，PyTorch 2.x，pytest。

**交付物**：一张手画的 shape 流转图。

---

## 阶段 1：缩放点积注意力（约 0.5 天）

**文件**：`model/attention.py`

```python
def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
    # q,k,v: (B, h, L, d_k)
    # 返回: output (B, h, L_q, d_k), attn_weights (B, h, L_q, L_k)
```

**要点**
- $\text{Attention}(Q,K,V)=\text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$
- mask 的写法：`scores.masked_fill(mask == 0, float('-inf'))`
- 想清楚为什么要除以 $\sqrt{d_k}$（点积的方差会随维度增大，导致 softmax 饱和）

**测试**
- 输出 shape 正确
- attention 权重每一行加起来等于 1
- 把某个位置 mask 掉之后，它的权重为 0
- 跟 `torch.nn.functional.scaled_dot_product_attention` 对比，结果应该一致

---

## 阶段 2：多头注意力和 Mask（约 1 天）

**文件**：`model/attention.py`、`utils/mask.py`

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1): ...
    def forward(self, query, key, value, mask=None): ...
```

**要点**
- 4 个线性层：`W_q, W_k, W_v, W_o`
- 拆头 `(B, L, d_model) → (B, h, L, d_k)`：先 `view` 再 `transpose(1, 2)`
- 合头时要先 `.contiguous()` 再 `view`
- 两种 mask：
  - **Padding mask**：`(B, 1, 1, L_k)`，屏蔽 `<pad>`
  - **Causal / Look-ahead mask**：`(1, 1, L, L)` 下三角，用 `torch.tril` 生成
  - Decoder 自注意力用的是两者的**与**

**测试**
- 输入 `(2, 10, 512)` 时输出也是 `(2, 10, 512)`
- causal mask 下，改动第 t 个位置之后的输入，第 t 个位置的输出不变（**这条测试非常重要**）
- 可选：把权重拷进 `nn.MultiheadAttention`，对比两者输出

---

## 阶段 3：基础子层（约 0.5 天）

**文件**：`model/layers.py`

| 组件 | 说明 |
|---|---|
| `PositionwiseFeedForward` | `Linear(d_model→d_ff) → ReLU → Dropout → Linear(d_ff→d_model)`，`d_ff=2048` |
| `LayerNorm` | **自己写**：可学习的 γ、β 加 ε，沿最后一维归一化 |
| `SublayerConnection` | 残差加归一化，Post-LN：`LN(x + Dropout(sublayer(x)))`；Pre-LN：`x + Dropout(sublayer(LN(x)))` |

> [!NOTE]
> 主线用**Post-LN**，和论文保持一致。Pre-LN 可以作为一个开关选项来实现，方便后面做对比实验。

**测试**：自己写的 LayerNorm 和 `nn.LayerNorm` 数值误差 < 1e-5。

---

## 阶段 4：Embedding 和位置编码（约 0.5 天）

**文件**：`model/embedding.py`

- `TokenEmbedding`：`nn.Embedding` 的输出乘上 $\sqrt{d_{model}}$
- `PositionalEncoding`（正弦版）：
  $PE_{(pos,2i)}=\sin(pos/10000^{2i/d}),\quad PE_{(pos,2i+1)}=\cos(pos/10000^{2i/d})$
  - 用 `register_buffer` 存起来，这样它不参与训练，但会跟着 `.to(device)` 走
  - 最后接一层 Dropout

**测试**：把 PE 矩阵用热力图画出来，应该能看到那种经典的条纹图案。

---

## 阶段 5：Encoder 层和 Decoder 层（约 1 天）

**文件**：`model/encoder.py`、`model/decoder.py`

```
EncoderLayer: x → [Self-Attn + 残差/LN] → [FFN + 残差/LN]
DecoderLayer: x → [Masked Self-Attn + 残差/LN]
                → [Cross-Attn(Q=x, K=V=memory) + 残差/LN]
                → [FFN + 残差/LN]
```

- `Encoder`：N=6 个 EncoderLayer 堆叠，用 `nn.ModuleList`；如果用 Pre-LN，最后还要再接一个 LN
- `Decoder`：同上。cross-attention 用的是 **src 的 padding mask**

**测试**：shape 正确；decoder 的因果性测试（同阶段 2）。

---

## 阶段 6：组装完整模型（约 0.5 天）

**文件**：`model/transformer.py`

```python
class Transformer(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model=512, N=6, h=8, d_ff=2048, dropout=0.1): ...
    def encode(self, src, src_mask): ...
    def decode(self, memory, src_mask, tgt, tgt_mask): ...
    def forward(self, src, tgt, src_mask, tgt_mask): ...   # 返回 logits
```

- 输出层 `Generator`：`Linear(d_model → tgt_vocab)`
- 参数初始化：对所有矩阵参数用 `nn.init.xavier_uniform_`
- **权重共享（论文做法）**：src embedding、tgt embedding 和 Generator 三者共用一个矩阵，写成 `generator.proj.weight = embed.weight`

**测试**：前向传播能跑通；打印参数量（base 配置大约 65M）；**能在一个小 batch 上过拟合到 loss≈0**（这一步最能说明模型没写错）。

---

## 阶段 7：训练（约 1-2 天）

**文件**：`data/dataset.py`、`train.py`

**7a. 先用玩具任务**（强烈推荐，几分钟就能收敛）
- 任务：**序列复制**或**序列反转**，词表大小 10-20，长度 10
- 模型调小：`d_model=128, N=2, h=4`

**7b. 再上真实任务**
- 数据集：IWSLT14 De-En（推荐），或者更小的 Multi30k
- 分词：用 `sentencepiece` 训练一套**源语言和目标语言共享的** BPE 词表，大小约 10k（论文在 WMT 上用的是 37k），这样才能做三处权重共享
- 按 token 数动态分 batch：先把长度相近的句子排到一起，再按 token 总数切 batch

**训练组件**
- **Teacher Forcing**：decoder 输入 `tgt[:, :-1]`，预测目标 `tgt[:, 1:]`
- **Loss**：`CrossEntropyLoss(ignore_index=pad_id, label_smoothing=0.1)`
- **优化器**：Adam(β=(0.9, 0.98), ε=1e-9)
- **学习率调度**（论文里的 Noam）：
  $lr = d_{model}^{-0.5}\cdot\min(step^{-0.5},\ step\cdot warmup^{-1.5})$，warmup=4000
- 梯度裁剪，记录 loss 和 perplexity

---

## 阶段 8：推理（约 0.5-1 天）

**文件**：`inference.py`

1. **贪心解码**：encoder 只跑一次，decoder 自回归地逐个生成 token，遇到 `<eos>` 停止
2. **Beam Search**（复现必做）：beam=4，长度惩罚 α=0.6，采用 GNMT 的公式 $lp(Y)=\frac{(5+|Y|)^\alpha}{(5+1)^\alpha}$
3. **Checkpoint 平均**：评估前把最后 5 个 checkpoint 的参数取平均
4. 评估：用 `sacrebleu` 算 BLEU
5. 可视化：画出 cross-attention 的热力图，看源句和目标句之间的对齐关系

---

## 阶段 9：进阶扩展（按兴趣挑选）

| 方向 | 内容 |
|---|---|
| Decoder-only (GPT) | 去掉 encoder 和 cross-attn，在莎士比亚文本上做字符级语言模型 |
| Encoder-only (BERT) | MLM 预训练，加分类头 |
| 推理加速 | 实现 **KV Cache** |
| 现代组件 | RoPE、RMSNorm、SwiGLU、GQA |
| 分词 | 自己写一个 BPE tokenizer |
| 工程 | 混合精度训练（AMP）、`torch.compile` |

---

## 时间预估

| 阶段 | 时间 | 里程碑 |
|---|---|---|
| 0-2 | 2 天 | 注意力全部写完，测试通过 |
| 3-6 | 2.5 天 | 完整模型能在小 batch 上过拟合 |
| 7 | 1-2 天 | 玩具任务准确率 ≈100%，真实任务的 loss 正常下降 |
| 8 | 1 天 | 能翻译句子，BLEU 有数值 |
| 9 | 不限 | 自由发挥 |

## 参考资料
- 论文：*Attention Is All You Need* (Vaswani et al., 2017)
- **The Annotated Transformer**（哈佛 NLP），逐行讲解，写完自己的版本后可以拿来对照
- Andrej Karpathy：*Let's build GPT: from scratch* 视频及 nanoGPT
- Jay Alammar：*The Illustrated Transformer*，图解直观
