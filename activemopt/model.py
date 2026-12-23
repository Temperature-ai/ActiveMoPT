# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import math

import torch
import torch.nn.functional as F
from torch import nn

from .decoder import LocationDecoder
from .prompts import PromptEncoder


class PositionEmbeddingSine(nn.Module):
    def __init__(
        self, num_pos_feats=64, temperature=10000, normalize=False, scale=None
    ):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, mask):
        assert mask is not None
        not_mask = ~mask
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps = 1e-06
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale
        dim_t = torch.arange(
            self.num_pos_feats, dtype=torch.float32, device=mask.device
        )
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)
        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack(
            (pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4
        ).flatten(3)
        pos_y = torch.stack(
            (pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4
        ).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos


class PolicyFusionAdapter(nn.Module):
    """Small policy-only residual MLP over separately projected state inputs."""

    def __init__(self, hidden_dim, dropout=0.1):
        super().__init__()
        self.input = nn.Linear(hidden_dim * 3, hidden_dim)
        self.hidden = nn.Linear(hidden_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, query_state, satellite_state, visited_state):
        state = self.input(
            torch.cat([query_state, satellite_state, visited_state], dim=-1)
        )
        update = self.output(self.dropout(F.gelu(self.hidden(state))))
        return self.norm(state + update)


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            (nn.Linear(n, k) for (n, k) in zip([input_dim] + h, h + [output_dim]))
        )

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class VisionEncoder(nn.Module):
    def __init__(self, path):
        super().__init__()
        from transformers import AutoModel

        self.body = AutoModel.from_pretrained(path, local_files_only=True)

    def forward(self, images):
        tokens = self.body(images).last_hidden_state[:, 1:]
        return tokens.transpose(1, 2).reshape(len(images), 768, 36, 36).contiguous()


class LanguageEncoder(nn.Module):
    def __init__(self, path):
        super().__init__()
        import clip

        self.encoder, _ = clip.load(str(path), device="cpu")
        self.inter_mlp = nn.Sequential(
            nn.Sequential(nn.Linear(768, 256), nn.BatchNorm1d(256))
        )

    def forward(self, texts):
        import clip

        tokens = clip.tokenize(texts).to(self.encoder.token_embedding.weight.device)
        return self.inter_mlp(self.encoder.encode_text(tokens).float())


class ActiveMoPT(nn.Module):
    """Prompt-preserving localizer and two-head action policy."""

    def __init__(self, dinov2_path, clip_path):
        super().__init__()
        self.image_encoder = nn.Sequential(
            VisionEncoder(dinov2_path), PositionEmbeddingSine(128, normalize=True)
        )
        self.language_encoder = LanguageEncoder(clip_path)
        self.prompt_encoder = PromptEncoder(256)
        self.input_proj = nn.Sequential(
            nn.Conv2d(768, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )
        self.transform_query = LocationDecoder()
        self.transform_new_query = LocationDecoder()
        self.transformer = LocationDecoder()
        self.class_embed = nn.Linear(256, 2)
        self.bbox_embed = MLP(256, 256, 4, 3)
        self.policy_query_norm = nn.LayerNorm(256)
        self.policy_sat_norm = nn.LayerNorm(256)
        self.policy_query_proj = nn.Linear(256, 256)
        self.policy_sat_proj = nn.Linear(256, 256)
        self.policy_visited_proj = nn.Linear(54, 256)
        self.policy_fusion = PolicyFusionAdapter(256)
        self.policy_context_norm = nn.LayerNorm(11)
        self.policy_context_proj = nn.Linear(11, 256)
        self.policy_last_view_embed = nn.Embedding(55, 256)
        self.policy_stop_head = MLP(256, 256, 1, 3)
        self.policy_view_head = MLP(256, 256, 54, 3)
        self.eval().requires_grad_(False)

    def train_stage(self, stage):
        if stage not in ("adapt", "sft", "grpo"):
            raise ValueError(stage)
        self.eval().requires_grad_(False)
        for name, module in self.named_children():
            if (
                name
                in ("transform_new_query", "transformer", "class_embed", "bbox_embed")
                if stage == "adapt"
                else name.startswith("policy_")
            ):
                module.requires_grad_(True).train(stage != "grpo")
        return [p for p in self.parameters() if p.requires_grad]

    def encode(self, images):
        if images.shape[1:] != (3, 512, 512):
            raise ValueError("Expected RGB images resized to 512 x 512")
        features = self.input_proj(self.image_encoder[0](images))
        mask = features.new_zeros((len(images), 36, 36), dtype=torch.bool)
        return features, mask, self.image_encoder[1](mask).to(features)

    def decode(self, satellite, query, *, auxiliary=False):
        src, mask, pos = satellite
        state = self.transformer(src, mask, query, pos, return_intermediate=auxiliary)
        if auxiliary:
            *intermediate, state = state
        logits = self.class_embed(state)
        boxes = self.bbox_embed(state).sigmoid()
        score, index = logits.softmax(-1)[..., 0].max(1)
        result = dict(
            logits=logits,
            boxes=boxes,
            box=boxes[torch.arange(len(index), device=index.device), index],
            confidence=score,
            query=query,
            state=state,
        )
        if auxiliary:
            result["aux_outputs"] = [
                dict(logits=self.class_embed(h), boxes=self.bbox_embed(h).sigmoid())
                for h in intermediate
            ]
        return result

    def forward(self, views, satellite, texts, points=None, boxes=None):
        """Process equal-length histories [batch, time, 3, 512, 512]."""
        query = F.normalize(
            self.prompt_encoder(self.language_encoder(texts), points, boxes), dim=-1
        )
        reference = self.encode(satellite)
        for t, image in enumerate(views.unbind(1)):
            src, mask, pos = self.encode(image)
            update = self.transform_query if t == 0 else self.transform_new_query
            query = update(src, mask, query, pos)
            if t == 0:
                initial = self.decode(reference, query)
                previous = query
            if t == views.size(1) - 2:
                previous = query
        final = initial
        if views.size(1) > 1:
            # train_stage enables only the trainable submodules during adaptation.
            auxiliary = self.transformer.training and torch.is_grad_enabled()
            final = self.decode(reference, query, auxiliary=auxiliary)
        with torch.no_grad():
            prior = initial if views.size(1) <= 2 else self.decode(reference, previous)
        return initial, dict(final, previous_box=prior["box"])

    def policy(self, result, history, available):
        """Use zero-based view IDs and a boolean [batch,54] availability mask."""
        visited = F.one_hot(history, 54).sum(1).bool()
        valid = available & ~visited
        query = self.policy_query_proj(
            self.policy_query_norm(result["query"].detach().mean(1))
        )
        satellite = self.policy_sat_proj(
            self.policy_sat_norm(result["state"].detach().mean(1))
        )
        state = self.policy_fusion(
            query, satellite, self.policy_visited_proj(visited.to(query))
        )
        count = visited.sum(1, keepdim=True).to(query) / 54
        box = result["box"]
        context = torch.cat(
            [
                box,
                result["confidence"][:, None],
                box - result["previous_box"],
                count,
                count,
            ],
            1,
        ).detach()
        state = (
            state
            + self.policy_context_proj(self.policy_context_norm(context))
            + self.policy_last_view_embed(history[:, -1])
        )
        stop = self.policy_stop_head(state).squeeze(-1)
        views = self.policy_view_head(state).masked_fill(~valid, -torch.inf)
        return stop, views
