
import math
import os
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torchvision.models.feature_extraction import create_feature_extractor
from LAM.tools.ops import NestedTensor, is_main_process

PROJECT_ROOT = Path(__file__).resolve().parents[1]

class PositionEmbeddingSine(nn.Module):

    def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, tensor_list: NestedTensor):
        x = tensor_list.tensors
        mask = tensor_list.mask
        assert mask is not None
        not_mask = ~mask
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos


class PositionEmbeddingLearned(nn.Module):

    def __init__(self, num_pos_feats=256):
        super().__init__()
        self.row_embed = nn.Embedding(50, num_pos_feats)
        self.col_embed = nn.Embedding(50, num_pos_feats)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.uniform_(self.row_embed.weight)
        nn.init.uniform_(self.col_embed.weight)

    def forward(self, tensor_list: NestedTensor):
        x = tensor_list.tensors
        h, w = x.shape[-2:]
        i = torch.arange(w, device=x.device)
        j = torch.arange(h, device=x.device)
        x_emb = self.col_embed(i)
        y_emb = self.row_embed(j)
        pos = torch.cat([
            x_emb.unsqueeze(0).repeat(h, 1, 1),
            y_emb.unsqueeze(1).repeat(1, w, 1),
        ], dim=-1).permute(2, 0, 1).unsqueeze(0).repeat(x.shape[0], 1, 1, 1)
        return pos


def build_position_encoding(position_embedding, hidden_dim=256):
    N_steps = hidden_dim // 2
    if position_embedding in ('v2', 'sine'):
        # TODO find a better way of exposing other arguments
        position_embedding = PositionEmbeddingSine(N_steps, normalize=True)
    elif position_embedding in ('v3', 'learned'):
        position_embedding = PositionEmbeddingLearned(N_steps)
    else:
        raise ValueError(f"not supported {position_embedding}")

    return position_embedding


class FrozenBatchNorm2d(torch.nn.Module):

    def __init__(self, n):
        super(FrozenBatchNorm2d, self).__init__()
        self.register_buffer("weight", torch.ones(n))
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):
        num_batches_tracked_key = prefix + 'num_batches_tracked'
        if num_batches_tracked_key in state_dict:
            del state_dict[num_batches_tracked_key]

        super(FrozenBatchNorm2d, self)._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs)

    def forward(self, x):
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        eps = 1e-5
        scale = w * (rv + eps).rsqrt()
        bias = b - rm * scale
        return x * scale + bias

class BackboneBase(nn.Module):

    def __init__(self, embed_dim, backbone_name, backbone: nn.Module, train_backbone: bool, num_channels:int, return_interm_layers: bool):
        super().__init__()
        if not train_backbone:
            for name, parameter in backbone.named_parameters():
                if not train_backbone:
                    parameter.requires_grad_(False)

        if backbone_name.find('vit_') != -1:
            self.body = create_feature_extractor(backbone, {'encoder.ln':'feat'})
        if backbone_name == 'dino':
            self.body = backbone
        if backbone_name == 'clip':
            self.body = backbone
            self.inter_mlp = get_mlp2([1024, 768], add_batchnorm=True)
        self.backbone_name = backbone_name
        self.num_channels = num_channels


    def forward(self, tensor_list: NestedTensor):
        if self.backbone_name.find('vit_') != -1:
            x = self.body(tensor_list.tensors)['feat']
            b, _, c = x.shape
            token = x[:,0,:]
            x = x[:,1:].contiguous().view(b, 32, 32, c).permute(0, 3, 1, 2).contiguous()
        if self.backbone_name == 'dino':
            x = self.body(tensor_list.tensors).last_hidden_state
            b, _, c = x.shape
            token = x[:, 0, :]

            # x = x[:, 1:].contiguous().view(b, 36, 36, c).permute(0, 3, 1, 2).contiguous()
            if x[:, 1:].shape[1] == 73*73:
                x = x[:, 1:].contiguous().view(b, 73, 73, c).permute(0, 3, 1, 2).contiguous()
            if x[:, 1:].shape[1] == 36 * 36:
                x = x[:, 1:].contiguous().view(b, 36, 36, c).permute(0, 3, 1, 2).contiguous()
            if x[:, 1:].shape[1] == 18 * 18:
                x = x[:, 1:].contiguous().view(b, 18, 18, c).permute(0, 3, 1, 2).contiguous()




        if self.backbone_name == 'clip':
            # 获取 patch embeddings（含 [CLS] token）
            with torch.cuda.amp.autocast():
                x = self.body.visual.conv1(tensor_list.tensors).float()  # (B, C=768, H/patch, W/patch) → e.g. (1, 1024, 14, 14)
                x = x.reshape(x.shape[0], x.shape[1], -1)  # → (1, 1024, 196)
                x = x.permute(0, 2, 1)  # → (1, 196, 1024)

                class_embedding = self.body.visual.class_embedding.to(x.dtype)
                class_embedding = class_embedding.unsqueeze(0).expand(x.shape[0], -1, -1)  # (1, 1, 1024)
                x = torch.cat([class_embedding, x], dim=1)  # → (1, 197, 1024)

                x = x + self.body.visual.positional_embedding.to(x.dtype)
                x = self.body.visual.ln_pre(x).float()

                # Transformer 处理前：x.shape == (B, 197, 1024)，含 spatial + [CLS]
                x = x.permute(1, 0, 2)  # (197, B, 1024) for transformer
                x = self.body.visual.transformer(x).float()   # transformer encoder
                x = x.permute(1, 0, 2)  # (B, 197, 1024)

            b, l, c = x.shape
            x = self.inter_mlp(x.view(b * l, c).float()).view(b, l, 768)
            token = x[:, 0, :]
            x = x[:, 1:, :].contiguous().view(b, 16, 16, 768).permute(0, 3, 1, 2).contiguous().float()

        out: Dict[str, NestedTensor] = {}
        m = tensor_list.mask
        mask = F.interpolate(m[None].float(), size=x.shape[-2:]).to(torch.bool)[0]
        out['out'] = NestedTensor(x, mask)
        return out, token

# from peft import get_peft_model, LoraConfig, TaskType
# from types import MethodType
# peft_config = LoraConfig(
#     task_type=TaskType.FEATURE_EXTRACTION,
#     r=4,
#     lora_alpha=16,
#     target_modules=["query", "value"],  # 可选 "k_proj" "o_proj" 也可以
#     lora_dropout=0.1,
#     bias="none"
# )
#
# # ✅ Step 4: 强制替换 forward 和 call
# def patched_forward(self, x):
#     return self.base_model(pixel_values=x)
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

class Backbone(BackboneBase):

    def __init__(self, embed_dim, device, name: str, train_backbone: bool,
                 return_interm_layers: bool, pretrained: bool,
                 dinov2_path: str = None, clip_path: str = None):
        if name.find('vit_') != -1:
            backbone = getattr(torchvision.models, name)(
                weights='IMAGENET1K_SWAG_E2E_V1'
            )
            num_channels = 1024
        if name == 'dino':
            from transformers import AutoImageProcessor, AutoModel
            dinov2_path = dinov2_path or os.environ.get("ACTIVEMOPT_DINOV2_PATH")
            dinov2_path = dinov2_path or str(PROJECT_ROOT / "assets" / "models" / "dinov2-base")
            backbone = AutoModel.from_pretrained(dinov2_path)
            num_channels = 768

        if name == 'clip':
            import clip
            clip_path = clip_path or os.environ.get("ACTIVEMOPT_CLIP_PATH")
            clip_path = clip_path or str(PROJECT_ROOT / "assets" / "clip" / "ViT-L-14.pt")
            if not os.path.exists(clip_path):
                clip_path = "ViT-L/14"
            backbone, _ = clip.load(clip_path, device=device)
            num_channels = 768
            # backbone = get_peft_model(backbone, peft_config)
            # backbone.forward = MethodType(patched_forward, backbone)
            # backbone.__call__ = backbone.forward

        super().__init__(embed_dim, name, backbone, train_backbone, num_channels, return_interm_layers)


class Joiner(nn.Sequential):

    def __init__(self, backbone, position_embedding):
        super().__init__(backbone, position_embedding)

    def forward(self, tensor_list: NestedTensor):
        xs, token = self[0](tensor_list)
        out: List[NestedTensor] = []
        pos = []
        for name, x in xs.items():
            out.append(x)
            pos.append(self[1](x).to(x.tensors.dtype))

        return out, pos, token


def build_image_encoder(backbone, position_embedding, hidden_dim, embed_dim, device,
                        train_backbone=True, pretrained=False,
                        dinov2_path: str = None, clip_path: str = None):
    position_embedding = build_position_encoding(position_embedding, hidden_dim)
    backbone = Backbone(embed_dim, device, backbone, train_backbone, False,
                        pretrained=pretrained, dinov2_path=dinov2_path,
                        clip_path=clip_path)
    model = Joiner(backbone, position_embedding)
    model.num_channels = backbone.num_channels
    return model
