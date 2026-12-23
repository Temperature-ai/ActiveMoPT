# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""Shared decoder architecture for query updates and satellite localization."""

from torch import nn
from torch.nn import functional as F


class DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(256, 8, dropout=0.1)
        self.multihead_attn = nn.MultiheadAttention(256, 8, dropout=0.1)
        self.linear1 = nn.Linear(256, 2048)
        self.linear2 = nn.Linear(2048, 256)
        self.norm1 = nn.LayerNorm(256)
        self.norm2 = nn.LayerNorm(256)
        self.norm3 = nn.LayerNorm(256)
        self.dropout = nn.Dropout(0.1)

    def forward(self, state, query, memory, position, mask):
        q = state + query
        update = self.self_attn(q, q, state)[0]
        state = self.norm1(state + self.dropout(update))
        update = self.multihead_attn(
            state + query, memory + position, memory, key_padding_mask=mask
        )[0]
        state = self.norm2(state + self.dropout(update))
        update = self.linear2(self.dropout(F.relu(self.linear1(state))))
        return self.norm3(state + self.dropout(update))


class LocationDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList(DecoderLayer() for _ in range(6))
        self.decoder.norm = nn.LayerNorm(256)
        for p in self.parameters():
            if p.ndim > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, features, mask, query, position, *, return_intermediate=False):
        memory = features.flatten(2).permute(2, 0, 1)
        position = position.flatten(2).permute(2, 0, 1)
        state = query = query.transpose(0, 1)
        intermediate = []
        for layer in self.decoder.layers:
            state = layer(state, query, memory, position, mask.flatten(1))
            if return_intermediate:
                intermediate.append(self.decoder.norm(state).transpose(0, 1))
        if return_intermediate:
            return intermediate
        return self.decoder.norm(state).transpose(0, 1)
