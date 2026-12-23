from typing import List

import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import clip
from nltk import tokenize as text_tokenize
# if nltk not work well add the following command
# nltk.download('punkt')
from einops import rearrange, repeat
from transformers import AutoTokenizer, T5EncoderModel, T5Model

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# CARE: This has a trailing ReLU!!
def get_mlp(channels: List[int], add_batchnorm: bool = True) -> nn.Sequential:
    """Construct and MLP for use in other models.

    Args:
        channels (List[int]): List of number of channels in each layer.
        add_batchnorm (bool, optional): Whether to add BatchNorm after each layer. Defaults to True.

    Returns:
        nn.Sequential: Output MLP
    """
    if add_batchnorm:
        return nn.Sequential(
            *[
                nn.Sequential(
                    nn.Linear(channels[i - 1], channels[i]), nn.BatchNorm1d(channels[i]), nn.ReLU()
                )
                for i in range(1, len(channels))
            ]
        )
    else:
        return nn.Sequential(
            *[
                nn.Sequential(nn.Linear(channels[i - 1], channels[i]), nn.ReLU())
                for i in range(1, len(channels))
            ]
        )


def get_mlp2(channels: List[int], add_batchnorm: bool = True) -> nn.Sequential:
    """Construct and MLP for use in other models without RELU in the final layer.

    Args:
        channels (List[int]): List of number of channels in each layer.
        add_batchnorm (bool, optional): Whether to add BatchNorm after each layer. Defaults to True.

    Returns:
        nn.Sequential: Output MLP
    """
    if add_batchnorm:
        return nn.Sequential(
            *[
                nn.Sequential(
                    nn.Linear(channels[i - 1], channels[i]), nn.BatchNorm1d(channels[i]), nn.ReLU()
                ) if i < len(channels) - 1
                else
                nn.Sequential(
                    nn.Linear(channels[i - 1], channels[i]), nn.BatchNorm1d(channels[i])
                )
                for i in range(1, len(channels))
            ]
        )
    else:
        return nn.Sequential(
            *[
                nn.Sequential(nn.Linear(channels[i - 1], channels[i]), nn.ReLU())
                if i < len(channels) - 1
                else nn.Sequential(nn.Linear(channels[i - 1], channels[i]))
                for i in range(1, len(channels))
            ]
        )

class LanguageEncode_CLIP(torch.nn.Module):
    def __init__(self, device, embedding_dim,
                 intra_module_num_layers=2, intra_module_num_heads=4,
                 clip_path=None
                 ):
        """Language encoder to encode a set of hints for each sentence"""
        super(LanguageEncode_CLIP, self).__init__()
        self.device = device
        self.embedding_dim = embedding_dim
        self.dim = 768
        self.inter_mlp = get_mlp2([self.dim, embedding_dim], add_batchnorm=True)
        clip_path = clip_path or os.environ.get("ACTIVEMOPT_CLIP_PATH")
        clip_path = clip_path or str(PROJECT_ROOT / "assets" / "clip" / "ViT-L-14.pt")
        if not os.path.exists(clip_path):
            clip_path = "ViT-L/14"
        self.encoder, _ = clip.load(clip_path, device=self.device)

    def forward(self, descriptions):
        descriptions = clip.tokenize(descriptions).to(self.device)
        with torch.no_grad():
            description_encodings = self.encoder.encode_text(descriptions).float()  # [B, DIM]
        description_encodings = self.inter_mlp(description_encodings)
        return description_encodings
