import math
from typing import Optional, Tuple

import torch
import torch.nn as nn


class PromptEncoder(nn.Module):
    def __init__(self, embed_dim: int, input_image_size: Tuple[int, int] = (512, 512)):
        super().__init__()
        self.embed_dim = embed_dim
        self.input_image_size = input_image_size
        self.pe_layer = PositionEmbeddingSine(self.embed_dim // 2)

    def _encode_points(self, points: torch.Tensor) -> torch.Tensor:
        """
        points: (B, N_point, 2)
        """
        (B, N_point, _) = points.shape
        pos_enc = self.pe_layer.forward_with_coords(points, self.input_image_size)
        return pos_enc

    def _encode_boxes(self, boxes: torch.Tensor) -> torch.Tensor:
        """
        boxes: (B, 1, 4)  (cx, cy, w, h)
        """
        boxes = boxes[:, 0, :]
        x1 = boxes[:, 0] - boxes[:, 2] / 2
        y1 = boxes[:, 1] - boxes[:, 3] / 2
        x2 = boxes[:, 0] + boxes[:, 2] / 2
        y2 = boxes[:, 1] + boxes[:, 3] / 2
        coords = torch.stack(
            [torch.stack([x1, y1], dim=-1), torch.stack([x2, y2], dim=-1)], dim=1
        )
        pos_enc = self.pe_layer.forward_with_coords(coords, self.input_image_size)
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
        embeddings = []
        text_emb = text_features.unsqueeze(1)
        embeddings.append(text_emb)
        if points is not None:
            point_emb = self._encode_points(points)
            embeddings.append(point_emb)
        if boxes is not None:
            box_emb = self._encode_boxes(boxes)
            embeddings.append(box_emb)
        all_embeddings = torch.cat(embeddings, dim=1)
        return all_embeddings


class PositionEmbeddingSine(nn.Module):
    """
    Standard Sine-Cosine Positional Encoding as used in Transformer models.
    """

    def __init__(
        self,
        num_pos_feats: int = 64,
        temperature: float = 10000,
        normalize: bool = True,
        scale: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward_with_coords(
        self, coords_input: torch.Tensor, image_size: Tuple[int, int]
    ) -> torch.Tensor:
        """Positionally encode arbitrary coordinates."""
        coords = coords_input.clone()
        coords[..., 0] = coords[..., 0] * image_size[1] * self.scale
        coords[..., 1] = coords[..., 1] * image_size[0] * self.scale
        dim_t = torch.arange(self.num_pos_feats // 2, dtype=torch.float32)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats).to(
            coords.device
        )
        pos_x = coords[..., 0].unsqueeze(-1) / dim_t
        pos_y = coords[..., 1].unsqueeze(-1) / dim_t
        pos_x = torch.stack((pos_x.sin(), pos_x.cos()), dim=-1)
        pos_y = torch.stack((pos_y.sin(), pos_y.cos()), dim=-1)
        pos = torch.cat((pos_y, pos_x), dim=-1)
        (b, n0, n1, n2) = pos.size()
        pos = pos.view(b, n0, n1 * n2)
        return pos
