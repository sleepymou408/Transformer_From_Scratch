import torch
import torch.nn as nn
import math
import torch.nn.functional as F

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
        self.register_buffer('pe',pe)

    def forward(self,x):
        N,S,D = x.shape
        output = x + self.pe[:,:S,:]
        output = self.dropout(output)
        return output


class MultiHeadAttention(nn.Module):
    """
    应用于Transformer的多头注意力类。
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
        并行计算所有注意力头（带有掩码）的注意力输出。
        N表示批量大小, S表示源序列长度, T表示目标序列长度, 
        E代表Embedding的词表维度。
        输入：
        - query: 用作查询的张量, query.shape = (N,S,E)
        - key: 用作键的张量, key.shape = (N,T,E)
        - value: 用作值的张量, value.shape = (N,T,E)
        - attn_mask: 掩码, mask[i,j] == 0代表原序列中第i个token不会影响查询中第j个token。
        """

        N,S,E = query.shape
        T = value.shape[1]

        Q = self.query(query).reshape((N,S,self.num_heads, self.head_dim)).transpose(1,2)
        K = self.key(key).reshape((N,T,self.num_heads, self.head_dim)).transpose(1,2)
        V = self.value(value).reshape((N,T,self.num_heads, self.head_dim)).transpose(1,2)

        # 这里转置的原因是，torch.matmul只会取shape的末两位进行矩阵乘法，
        # 我们做的是 N * self.num_heads 个矩阵乘法，因此需要把第二、三个维度互换。

        scores = torch.matmul(Q, K.transpose(2,3)) / math.sqrt(self.head_dim) 
        # shape = (N,self.num_heads,S,T)

        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, float('-inf'))
            # 把掩码对应的位置替换为负无穷。这里是因为我们要做softmax，替换为负无穷后softmax之后值仍然为0.
            # softmax之后赋值，所有维度数值之和就不为1了。
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_drop(attn_weights)

        output = torch.matmul(attn_weights,V) 
        # output.shape = (N,self.num_heads,S,self.head_dim)
        output = output.transpose(1,2).contiguous().reshape(N,S,-1)
        output = self.outproj(output)

        return output

class FFN(nn.Module):
    def __init__(self, embed_dim=512, ffn_dim=2048, dropout=0.1):
        """
        两层全连接层，中间有激活函数ReLU。
        """
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(ffn_dim, embed_dim)

    def forward(self, x):
        return self.fc2(self.dropout(self.relu(self.fc1(x))))

class EncoderLayer(nn.Module):
    def __init__(self, input_dim=512):
        super().__init__()
        self.self_attn = MultiHeadAttention()
        self.ffn = FFN()
        self.norm_self = nn.LayerNorm(input_dim)
        self.norm_ffn = nn.LayerNorm(input_dim)
        self.dropout_self = nn.Dropout(0.1)
        self.dropout_ffn = nn.Dropout(0.1)

    def forward(self, src, src_mask=None):
        x = src
        src = self.self_attn(src,src,src,src_mask)
        src = self.dropout_self(src)
        src = src + x
        src = self.norm_self(src)

        x = src
        src = self.ffn(src)
        src = self.dropout_ffn(src)
        src = src + x
        src = self.norm_ffn(src)

        return src


class DecoderLayer(nn.Module):
    def __init__(self, input_dim=512):
        super().__init__()
        self.self_attn = MultiHeadAttention()
        self.cross_attn = MultiHeadAttention()
        self.ffn = FFN()

        self.dropout_self = nn.Dropout(0.1)
        self.dropout_cross = nn.Dropout(0.1)
        self.dropout_ffn = nn.Dropout(0.1)

        self.norm_self = nn.LayerNorm(input_dim)
        self.norm_cross = nn.LayerNorm(input_dim)
        self.norm_ffn = nn.LayerNorm(input_dim)

    def forward(self, tgt, memory, tgt_mask=None,src_mask=None):
        """
        输入：
        - tgt: 输入解码器层的序列,tgt.shape = (N,T,D)
        - memory: 来自编码器的上下文变量, memory.shape = (N,S,D)
        - tgt_mask: 掩码, tgt_mask.shape = (T,T)
        """
        # 自注意力层
        x = tgt
        tgt = self.self_attn(query=tgt,key=tgt,value=tgt,attn_mask=tgt_mask)
        tgt = self.dropout_self(tgt)
        tgt = tgt + x
        tgt = self.norm_self(tgt)
        # E-D 注意力层
        x = tgt
        tgt = self.cross_attn(query=tgt,key=memory,value=memory,attn_mask=src_mask)
        tgt = self.dropout_cross(tgt)
        tgt = x + tgt
        tgt = self.norm_cross(tgt)
        # FFN
        x = tgt
        tgt = self.ffn(tgt)
        tgt = self.dropout_ffn(tgt)
        tgt = x + tgt
        tgt = self.norm_ffn(tgt)

        return tgt
