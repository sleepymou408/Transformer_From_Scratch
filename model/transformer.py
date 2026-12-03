import copy
import math
import torch
import torch.nn as nn
from model.transformer_layer import *

def clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


class TDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers=6):
        super().__init__()
        self.layers = clones(decoder_layer, num_layers)
        self.num_layers = num_layers

    def forward(self, tgt, memory, tgt_mask=None, src_mask=None):
        output = tgt
        for mod in self.layers:
            output = mod(output, memory, tgt_mask, src_mask)
        return output

class TEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers=6):
        super().__init__()
        self.layers = clones(encoder_layer, num_layers)
        self.num_layers = num_layers

    def forward(self,src,src_mask=None):
        output = src
        for module in self.layers:
            output = module(output, src_mask)
        return output

class Transformer(nn.Module):
    def __init__(self, vocab_size,
                embed_dim=512, num_heads=8, 
                num_encoder_layers=6, num_decoder_layers=6,
                ffn_dim=2048, dropout=0.1, max_len=5000):
        super().__init__()
        self.embed_dim = embed_dim
        self.src_embed = nn.Embedding(vocab_size, embed_dim)
        self.tgt_embed = self.src_embed
        self.pe = PositionalEncoding(embed_dim, max_len)
        self.encoder = TEncoder(EncoderLayer(),)
        self.decoder = TDecoder(DecoderLayer(),)
        self.out_proj = nn.Linear(embed_dim, vocab_size,bias=False)
        self.out_proj.weight = self.tgt_embed.weight

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

        nn.init.normal_(self.src_embed.weight, mean=0.0, std=self.embed_dim ** -0.5)

    def forward(self, src,tgt,src_mask=None,tgt_mask=None):
        src = self.src_embed(src) * math.sqrt(self.embed_dim)
        src = self.pe(src)
        memory = self.encoder(src,src_mask)

        tgt = self.tgt_embed(tgt) * math.sqrt(self.embed_dim)
        tgt = self.pe(tgt)
        tgt = self.decoder(tgt,memory,tgt_mask=tgt_mask,src_mask=src_mask)
        
        output = self.out_proj(tgt)
        return output