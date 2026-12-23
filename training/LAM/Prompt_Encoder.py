import numpy as np
import torch
import torch.nn as nn
from typing import Any, Optional, Tuple, Type
from LAM.Image_Encoder import build_position_encoding
import math

class Prompt_Encoder(nn.Module):
    def __init__(self, embed_dim: int, input_image_size: Tuple[int, int] = (512, 512)):
        super().__init__()
        self.embed_dim = embed_dim
        self.input_image_size = input_image_size

        # 用标准Sine位置编码
        self.pe_layer = PositionEmbeddingSine(self.embed_dim // 2)

        # 各类型prompt的独立embedding
        self.text_embedding = nn.Embedding(1, embed_dim)       # text
        self.point_embedding = nn.Embedding(1, embed_dim)      # positive point only
        self.box_embeddings = nn.Embedding(2, embed_dim)       # box corner (top-left, bottom-right)

    def _encode_points(self, points: torch.Tensor) -> torch.Tensor:
        """
        points: (B, N_point, 2)
        """
        B, N_point, _ = points.shape
        pos_enc = self.pe_layer.forward_with_coords(points, self.input_image_size)  # (B, N_point, C)

        # 只有一种positive点
        # type_emb = self.point_embedding.weight[0]  # (C,)
        # type_emb = type_emb.unsqueeze(0).unsqueeze(0)  # (1, 1, C)
        # type_emb = type_emb.expand(B, N_point, -1)  # (B, N_point, C)

        # return pos_enc + type_emb
        return pos_enc

    def _encode_boxes(self, boxes: torch.Tensor) -> torch.Tensor:
        """
        boxes: (B, 1, 4)  (cx, cy, w, h)
        """
        boxes = boxes[:, 0, :]  # (B, 4)
        x1 = boxes[:, 0] - boxes[:, 2] / 2
        y1 = boxes[:, 1] - boxes[:, 3] / 2
        x2 = boxes[:, 0] + boxes[:, 2] / 2
        y2 = boxes[:, 1] + boxes[:, 3] / 2

        coords = torch.stack([
            torch.stack([x1, y1], dim=-1),  # (B, 2)
            torch.stack([x2, y2], dim=-1)   # (B, 2)
        ], dim=1)  # (B, 2, 2)

        pos_enc = self.pe_layer.forward_with_coords(coords, self.input_image_size)  # (B, 2, C)

        # type_emb = self.box_embeddings.weight.unsqueeze(0)  # (1, 2, C)
        # type_emb = type_emb.expand(boxes.shape[0], -1, -1)  # (B, 2, C)

        # return pos_enc + type_emb
        return pos_enc

    def forward(
        self,
        text_features: torch.Tensor,
        points: Optional[torch.Tensor] = None,
        boxes: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        text_features: (B, C)
        points: (B, N_point, 2)
        boxes: (B, 1, 4)
        """
        batch_size = text_features.size(0)
        embeddings = []

        # text
        # text_emb = self.text_embedding.weight.unsqueeze(0) + text_features.unsqueeze(1)  # (B, 1, C)
        text_emb = text_features.unsqueeze(1)
        embeddings.append(text_emb)

        # points
        if points is not None:
            point_emb = self._encode_points(points)  # (B, N_point, C)
            embeddings.append(point_emb)

        # boxes
        if boxes is not None:
            box_emb = self._encode_boxes(boxes)  # (B, 2, C)
            embeddings.append(box_emb)

        # Concatenate all prompts
        all_embeddings = torch.cat(embeddings, dim=1)  # (B, N_prompts, C)
        return all_embeddings

class PositionEmbeddingRandom(nn.Module):
    """
    Positional encoding using random spatial frequencies.
    """

    def __init__(self, num_pos_feats: int = 64, scale: Optional[float] = None) -> None:
        super().__init__()
        if scale is None or scale <= 0.0:
            scale = 1.0
        self.register_buffer(
            "positional_encoding_gaussian_matrix",
            scale * torch.randn((2, num_pos_feats)),
        )

    def _pe_encoding(self, coords: torch.Tensor) -> torch.Tensor:
        """Positionally encode points that are normalized to [0,1]."""
        # assuming coords are in [0, 1]^2 square and have d_1 x ... x d_n x 2 shape
        coords = 2 * coords - 1
        coords = coords @ self.positional_encoding_gaussian_matrix
        coords = 2 * np.pi * coords
        # outputs d_1 x ... x d_n x C shape
        return torch.cat([torch.sin(coords), torch.cos(coords)], dim=-1)

    def forward(self, size: Tuple[int, int]) -> torch.Tensor:
        """Generate positional encoding for a grid of the specified size."""
        h, w = size
        device: Any = self.positional_encoding_gaussian_matrix.device
        grid = torch.ones((h, w), device=device, dtype=torch.float32)
        y_embed = grid.cumsum(dim=0) - 0.5
        x_embed = grid.cumsum(dim=1) - 0.5
        y_embed = y_embed / h
        x_embed = x_embed / w

        pe = self._pe_encoding(torch.stack([x_embed, y_embed], dim=-1))
        return pe.permute(2, 0, 1)  # C x H x W

    def forward_with_coords(
        self, coords_input: torch.Tensor, image_size: Tuple[int, int]
    ) -> torch.Tensor:
        """Positionally encode points that are not normalized to [0,1]."""
        coords = coords_input.clone()
        coords[:, :, 0] = coords[:, :, 0] / image_size[1]
        coords[:, :, 1] = coords[:, :, 1] / image_size[0]

        return self._pe_encoding(coords.to(torch.float))  # B x N x C


class PositionEmbeddingSine(nn.Module):
    """
    Standard Sine-Cosine Positional Encoding as used in Transformer models.
    """

    def __init__(self, num_pos_feats: int = 64, temperature: float = 10000, normalize: bool = True,
                 scale: Optional[float] = None) -> None:
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, size: Tuple[int, int]) -> torch.Tensor:
        """Generate positional encoding for a grid of the specified size."""
        h, w = size
        y_embed = torch.arange(h, dtype=torch.float32).unsqueeze(1).repeat(1, w)
        x_embed = torch.arange(w, dtype=torch.float32).unsqueeze(0).repeat(h, 1)

        if self.normalize:
            y_embed = y_embed / (h - 1) * self.scale
            x_embed = x_embed / (w - 1) * self.scale

        dim_t = torch.arange(self.num_pos_feats // 2, dtype=torch.float32)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed.unsqueeze(-1) / dim_t
        pos_y = y_embed.unsqueeze(-1) / dim_t

        pos_x = torch.stack((pos_x.sin(), pos_x.cos()), dim=-1)
        pos_y = torch.stack((pos_y.sin(), pos_y.cos()), dim=-1)

        pos = torch.cat((pos_y, pos_x), dim=-1).permute(2, 0, 1)  # C x H x W
        return pos

    def forward_with_coords(self, coords_input: torch.Tensor, image_size: Tuple[int, int]) -> torch.Tensor:
        """Positionally encode arbitrary coordinates."""
        coords = coords_input.clone()
        coords[..., 0] = coords[..., 0] * image_size[1] * self.scale
        coords[..., 1] = coords[..., 1] * image_size[0] * self.scale

        dim_t = torch.arange(self.num_pos_feats // 2, dtype=torch.float32)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats).to(coords.device)

        pos_x = coords[..., 0].unsqueeze(-1) / dim_t
        pos_y = coords[..., 1].unsqueeze(-1) / dim_t

        pos_x = torch.stack((pos_x.sin(), pos_x.cos()), dim=-1)
        pos_y = torch.stack((pos_y.sin(), pos_y.cos()), dim=-1)

        pos = torch.cat((pos_y, pos_x), dim=-1)  # B x N x C
        b, n0, n1, n2 = pos.size()
        pos = pos.view(b, n0, n1 * n2)
        return pos