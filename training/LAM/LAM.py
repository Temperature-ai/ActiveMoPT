# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import torch
import torch.nn.functional as F
from torch import nn
from torch.autograd import Variable
from LAM.Image_Encoder import build_image_encoder, FrozenBatchNorm2d
from LAM.Prompt_Encoder import Prompt_Encoder
from LAM.tools.ops import NestedTensor, nested_tensor_from_tensor_list, unused
from LAM.Location_Decoder import build_location_decoder
from torchvision.transforms import Resize
from utils.policy_training import policy_state_ablation_flags
# from LAM.language_encoder import LanguageEncode_CLIP as language_encoder
from LAM.language_encoder import LanguageEncode_CLIP as language_encoder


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
        state = self.input(torch.cat([query_state, satellite_state, visited_state], dim=-1))
        update = self.output(self.dropout(F.gelu(self.hidden(state))))
        return self.norm(state + update)


class LAM(nn.Module):
    def __init__(self,
                 backbone,
                 position_embedding,
                 hidden_dim,
                 embed_dim,
                 num_classes,
                 num_queries,
                 query_img_shape,
                 device,
                 train_backbone = True,
                 aux_loss=False,
                 pretrained=False,
                 dinov2_path=None,
                 clip_path=None,
                 policy_action_space_size=55,
                 policy_state_encoder="legacy_sum",
                 policy_context_features="none",
                 policy_adapter_dropout=0.1,
                 policy_detach_localization=True,
                 policy_state_ablation="full"):
        super().__init__()
        self.image_encoder = build_image_encoder(
            backbone, position_embedding, hidden_dim, embed_dim, device,
            train_backbone, pretrained, dinov2_path=dinov2_path,
            clip_path=clip_path
        )
        self.prompt_encoder = Prompt_Encoder(embed_dim, (query_img_shape[0], query_img_shape[1]))
        self.embed_dim = embed_dim
        self.input_proj = nn.Sequential(
            nn.Conv2d(self.image_encoder.num_channels, embed_dim, 3, 1, 1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(),
            nn.Conv2d(embed_dim, embed_dim, 1, 1, 0),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU())

        self.language_encoder = language_encoder(
            device=device, embedding_dim=self.embed_dim, clip_path=clip_path
        )

        # self.linear_proj = nn.Sequential(
        #     nn.Linear(self.image_encoder.num_channels, embed_dim),
        #     nn.ReLU())

        # self.Aggregation = IAM(embed_dim, 8)
        self.transform_query = build_location_decoder(hidden_dim=hidden_dim, pre_norm=False, query=False)
        self.transform_new_query = build_location_decoder(hidden_dim=hidden_dim, pre_norm=False, query=False)
        self.transformer = build_location_decoder(hidden_dim=hidden_dim, pre_norm=False, query=False)
        hidden_dim = self.transformer.d_model

        self.class_embed = nn.Linear(hidden_dim, num_classes + 1)
        self.bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        self.policy_action_space_size = int(policy_action_space_size)
        self.policy_num_views = self.policy_action_space_size - 1
        self.policy_state_encoder = policy_state_encoder
        self.policy_context_features = policy_context_features
        self.policy_detach_localization = bool(policy_detach_localization)
        self.policy_state_ablation = policy_state_ablation
        if self.policy_state_encoder not in ("legacy_sum", "adapter"):
            raise ValueError(f"Unknown policy state encoder: {self.policy_state_encoder}")
        if self.policy_context_features not in ("none", "localization"):
            raise ValueError(f"Unknown policy context features: {self.policy_context_features}")
        self.policy_state_ablation_flags = policy_state_ablation_flags(
            self.policy_state_ablation
        )
        if (
            self.policy_state_ablation != "full"
            and (
                self.policy_state_encoder != "adapter"
                or self.policy_context_features != "localization"
            )
        ):
            raise ValueError(
                "policy state ablations require adapter state encoding with "
                "localization context"
            )
        self.policy_visited_proj = nn.Linear(self.policy_num_views, hidden_dim)
        self.policy_action_head = MLP(hidden_dim, hidden_dim, self.policy_action_space_size, 3)
        self.policy_stop_head = MLP(hidden_dim, hidden_dim, 1, 3)
        self.policy_view_head = MLP(hidden_dim, hidden_dim, self.policy_num_views, 3)
        # These modules are only activated by policy_state_encoder="adapter".
        # Keeping them separate from the localization path makes the no-harm
        # contract explicit: the adapter consumes detached localization state.
        self.policy_query_norm = nn.LayerNorm(hidden_dim)
        self.policy_sat_norm = nn.LayerNorm(hidden_dim)
        self.policy_query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.policy_sat_proj = nn.Linear(hidden_dim, hidden_dim)
        self.policy_fusion = PolicyFusionAdapter(hidden_dim, policy_adapter_dropout)
        self.policy_context_norm = nn.LayerNorm(11)
        self.policy_context_proj = nn.Linear(11, hidden_dim)
        self.policy_last_view_embed = nn.Embedding(self.policy_num_views + 1, hidden_dim)
        # self.query_embed = nn.Embedding(num_queries, hidden_dim)

        self.num_queries = num_queries
        self.aux_loss = aux_loss

    def forward(
        self,
        qimgs: NestedTensor,
        reimgs: NestedTensor = None,
        q_xys=None,
        q_boxes=None,
        texts=None,
        policy_visited=None,
        policy_state_lengths=None,
        policy_last_view_ids=None,
        policy_image_features=None,
    ):
        if policy_visited is not None:
            return self.forward_policy(
                qimgs,
                reimgs,
                q_xys,
                q_boxes,
                texts,
                policy_visited,
                policy_state_lengths,
                policy_last_view_ids,
                policy_image_features,
            )

        if isinstance(qimgs, torch.Tensor) and qimgs.dim() == 5:
            return self.forward_mv(qimgs, reimgs, q_xys, q_boxes, texts)

        if isinstance(qimgs, (list, torch.Tensor)):
            qimgs = nested_tensor_from_tensor_list(qimgs)
        if isinstance(reimgs, (list, torch.Tensor)):
            reimgs = nested_tensor_from_tensor_list(reimgs)

        qfeatures, qpos, qtoken = self.image_encoder(qimgs)
        refeatures, repos, retoken = self.image_encoder(reimgs)

        qsrc, qmask = qfeatures[-1].decompose()
        resrc, remask = refeatures[-1].decompose()

        text_embeding = self.language_encoder(texts)
        prompt_embedding = self.prompt_encoder(text_embeding, q_xys, q_boxes)

        prompt_embedding = F.normalize(prompt_embedding, dim=-1)

        # print('text:', prompt_embedding[:, 0, :].mean(), texts, '\n')
        # print('point:', prompt_embedding[:, 1, :].mean(), q_xys, '\n')
        # print('box:', prompt_embedding[:, 2, :].mean(), q_boxes, '\n')
        # print('box_2:', prompt_embedding[:, 3, :].mean(), q_boxes, '\n')

        assert remask is not None
        assert qmask is not None
        # resrc, aux, token = self.Aggregation(self.input_proj(qsrc),
        #                               self.input_proj(resrc),
        #                               prompt_embedding.permute(1, 0, 2),
        #                               self.linear_proj(qtoken).unsqueeze(0),
        #                               self.linear_proj(retoken).unsqueeze(0))

        enhanced_query = self.transform_query(self.input_proj(qsrc), qmask, prompt_embedding, qpos[-1])[0]
        hs = self.transformer(self.input_proj(resrc), remask, enhanced_query[-1], repos[-1])[0]

        outputs_class = self.class_embed(hs)

        outputs_coord = self.bbox_embed(hs).sigmoid()

        # out = {'pred_logits': outputs_class[-1], 'pred_boxes': outputs_coord[-1], 'aux_out': aux}
        out = {'pred_logits': outputs_class[-1], 'pred_boxes': outputs_coord[-1], 'aux_out': [hs[-1], enhanced_query[-1]]}

        if self.aux_loss:
            out['aux_outputs'] = self._set_aux_loss(outputs_class, outputs_coord)
        return out

    def _encode_policy_image_batch(self, images, image_keys=None, feature_cache=None):
        """Encode unique frozen-backbone images and restore their batch order."""
        if feature_cache is None or image_keys is None:
            images_nested = nested_tensor_from_tensor_list(images)
            features, positions, _ = self.image_encoder(images_nested)
            source, mask = features[-1].decompose()
            return source, mask, positions[-1]

        if len(image_keys) != images.shape[0]:
            raise ValueError("image cache keys must match the flattened image batch")
        if any(parameter.requires_grad for parameter in self.image_encoder.parameters()):
            raise RuntimeError("image feature caching requires a frozen image encoder")

        missing = {}
        for index, key in enumerate(image_keys):
            if key in missing:
                if hasattr(feature_cache, "deduplicated"):
                    feature_cache.deduplicated += 1
                continue
            if key not in feature_cache:
                missing[key] = index
        if missing:
            missing_keys = list(missing)
            missing_indices = torch.tensor(
                [missing[key] for key in missing_keys],
                device=images.device,
                dtype=torch.long,
            )
            unique_images = images.index_select(0, missing_indices)
            unique_nested = nested_tensor_from_tensor_list(unique_images)
            features, positions, _ = self.image_encoder(unique_nested)
            source, mask = features[-1].decompose()
            position = positions[-1]
            for row, key in enumerate(missing_keys):
                feature_cache[key] = (
                    source[row].detach().clone(),
                    mask[row].detach().clone(),
                    position[row].detach().clone(),
                )

        ordered = [feature_cache[key] for key in image_keys]
        return tuple(torch.stack([entry[index] for entry in ordered]) for index in range(3))

    def encode_policy_images(
        self,
        qimgs,
        reimgs,
        q_image_keys=None,
        re_image_keys=None,
        feature_cache=None,
    ):
        """Return raw image features reusable by policy, reference, and replay forwards."""
        if qimgs.dim() != 5:
            raise ValueError(
                f"encode_policy_images expects qimgs [B, x, 3, H, W], got {tuple(qimgs.shape)}"
            )
        if reimgs is None:
            raise ValueError("encode_policy_images requires satellite reference images")
        qimgs_flat = qimgs.flatten(0, 1)
        flat_q_keys = None
        if q_image_keys is not None:
            flat_q_keys = [key for row in q_image_keys for key in row]
        qsrc, qmask, qpos = self._encode_policy_image_batch(
            qimgs_flat,
            flat_q_keys,
            feature_cache,
        )
        resrc, remask, repos = self._encode_policy_image_batch(
            reimgs,
            re_image_keys,
            feature_cache,
        )
        return {
            "qsrc": qsrc,
            "qmask": qmask,
            "qpos": qpos,
            "resrc": resrc,
            "remask": remask,
            "repos": repos,
        }

    def forward_policy(
        self,
        qimgs,
        reimgs,
        q_xys,
        q_boxes,
        texts,
        visited,
        state_lengths,
        last_view_ids=None,
        image_features=None,
    ):
        """Predict the next UAV view action or STOP from an expert policy state."""
        if qimgs.dim() != 5:
            raise ValueError(
                f"forward_policy expects qimgs of shape [B, x, 3, H, W], got {tuple(qimgs.shape)}"
            )
        if visited.shape[1] != self.policy_num_views:
            raise ValueError(
                f"visited has {visited.shape[1]} views, expected {self.policy_num_views}"
            )
        if reimgs is None:
            raise ValueError("forward_policy requires the currently available satellite reference image")

        batch_size, max_views = qimgs.shape[0], qimgs.shape[1]
        if image_features is None:
            image_features = self.encode_policy_images(qimgs, reimgs)
        qsrc = image_features["qsrc"]
        qmask = image_features["qmask"]
        qpos_last = image_features["qpos"]
        resrc = image_features["resrc"]
        remask = image_features["remask"]
        repos_last = image_features["repos"]

        text_embeding = self.language_encoder(texts)
        query_state = self.prompt_encoder(text_embeding, q_xys, q_boxes)
        query_state = F.normalize(query_state, dim=-1)
        if query_state.shape[0] != batch_size:
            raise ValueError(
                f"prompt batch ({query_state.shape[0]}) does not match policy batch ({batch_size})"
            )

        projected_qsrc = self.input_proj(qsrc)
        channels, height, width = projected_qsrc.shape[1:]
        projected_qsrc = projected_qsrc.view(batch_size, max_views, channels, height, width)
        qmask = qmask.view(batch_size, max_views, *qmask.shape[1:])
        qpos_last = qpos_last.view(batch_size, max_views, *qpos_last.shape[1:])

        query_state = self.transform_query(
            projected_qsrc[:, 0],
            qmask[:, 0],
            query_state,
            qpos_last[:, 0],
        )[0][-1]
        initial_query_state = query_state.clone()
        previous_query_state = query_state.clone()

        for view_idx in range(1, max_views):
            active = torch.nonzero(state_lengths > view_idx, as_tuple=False).flatten()
            if active.numel() == 0:
                continue
            refined = self.transform_new_query(
                projected_qsrc[active, view_idx],
                qmask[active, view_idx],
                query_state[active],
                qpos_last[active, view_idx],
            )[0][-1]
            previous_query_state = previous_query_state.clone()
            previous_query_state[active] = query_state[active]
            query_state = query_state.clone()
            query_state[active] = refined

        pooled_query = query_state.mean(dim=1)
        projected_resrc = self.input_proj(resrc)
        decoder_hs = self.transformer(
            projected_resrc,
            remask,
            query_state,
            repos_last,
        )[0][-1]
        decoder_state = decoder_hs.mean(dim=1)
        if self.policy_state_encoder == "adapter":
            adapter_states = (
                (
                    query_state.detach(),
                    decoder_hs.detach(),
                    projected_resrc.detach(),
                    previous_query_state.detach(),
                )
                if self.policy_detach_localization
                else (query_state, decoder_hs, projected_resrc, previous_query_state)
            )
            policy_state = self._adapter_policy_state(
                adapter_states[0],
                adapter_states[1],
                visited,
                state_lengths,
                last_view_ids,
                adapter_states[2],
                remask,
                adapter_states[3],
                repos_last,
                initial_query_state.detach()
                if self.policy_detach_localization
                else initial_query_state,
            )
        else:
            visited_state = self.policy_visited_proj(visited.to(dtype=pooled_query.dtype))
            policy_state = pooled_query + decoder_state + visited_state
        with torch.no_grad():
            policy_box, policy_confidence = self._best_localization_prediction(decoder_hs)
        return {
            "policy_logits": self.policy_action_head(policy_state),
            "policy_stop_logits": self.policy_stop_head(policy_state),
            "policy_view_logits": self.policy_view_head(policy_state),
            "policy_pred_boxes": policy_box,
            "policy_pred_confidence": policy_confidence,
        }

    def _adapter_policy_state(
        self,
        query_state,
        satellite_state,
        visited,
        state_lengths,
        last_view_ids,
        projected_resrc,
        remask,
        previous_query_state,
        repos,
        initial_query_state,
    ):
        """Fuse localization state, detached for policy-only training when configured."""
        flags = self.policy_state_ablation_flags
        policy_satellite_state = satellite_state
        if not flags["dynamic_localization"]:
            with torch.no_grad():
                policy_satellite_state = self.transformer(
                    projected_resrc,
                    remask,
                    initial_query_state,
                    repos,
                )[0][-1]
        pooled_query = query_state.mean(dim=1)
        pooled_satellite = policy_satellite_state.mean(dim=1)
        query_policy = self.policy_query_proj(self.policy_query_norm(pooled_query))
        sat_policy = self.policy_sat_proj(self.policy_sat_norm(pooled_satellite))
        policy_visited = visited
        if not flags["acquisition_history"]:
            policy_visited = torch.zeros_like(visited)
        visited_policy = self.policy_visited_proj(
            policy_visited.to(dtype=pooled_query.dtype)
        )
        policy_state = self.policy_fusion(query_policy, sat_policy, visited_policy)

        if (
            self.policy_context_features == "localization"
            and flags["explicit_localization_context"]
        ):
            context = self._policy_localization_context(
                policy_satellite_state,
                projected_resrc,
                remask,
                previous_query_state,
                repos,
                state_lengths,
                visited,
                dynamic_localization=flags["dynamic_localization"],
                acquisition_history=flags["acquisition_history"],
            )
            policy_state = policy_state + self.policy_context_proj(self.policy_context_norm(context))
            if flags["acquisition_history"]:
                if last_view_ids is None:
                    raise ValueError(
                        "localization policy context requires ordered last_view_ids"
                    )
                last_view_ids = last_view_ids.to(
                    device=visited.device,
                    dtype=torch.long,
                )
                if (
                    (last_view_ids < 0)
                    | (last_view_ids >= self.policy_num_views)
                ).any():
                    raise ValueError("last_view_ids must be valid global view IDs")
                policy_state = policy_state + self.policy_last_view_embed(
                    last_view_ids
                )
        return policy_state

    def _policy_localization_context(
        self,
        decoder_hs,
        projected_resrc,
        remask,
        previous_query_state,
        repos,
        state_lengths,
        visited,
        dynamic_localization=True,
        acquisition_history=True,
    ):
        """Read frozen localization predictions without exposing a gradient path."""
        with torch.no_grad():
            current_box, current_confidence = self._best_localization_prediction(decoder_hs)
            if dynamic_localization and acquisition_history:
                previous_decoder_hs = self.transformer(
                    projected_resrc,
                    remask,
                    previous_query_state,
                    repos,
                )[0][-1]
                previous_box, _ = self._best_localization_prediction(
                    previous_decoder_hs
                )
            else:
                previous_box = current_box
            if acquisition_history:
                step_index = state_lengths.to(
                    dtype=decoder_hs.dtype
                ) / float(max(self.policy_num_views, 1))
                visited_count = visited.sum(
                    dim=1,
                    dtype=decoder_hs.dtype,
                ) / float(max(self.policy_num_views, 1))
            else:
                step_index = torch.zeros_like(
                    state_lengths,
                    dtype=decoder_hs.dtype,
                )
                visited_count = torch.zeros_like(step_index)
            return torch.cat(
                [
                    current_box,
                    current_confidence.unsqueeze(-1),
                    current_box - previous_box,
                    step_index.unsqueeze(-1),
                    visited_count.unsqueeze(-1),
                ],
                dim=-1,
            )

    def _best_localization_prediction(self, decoder_hs):
        class_probabilities = self.class_embed(decoder_hs).softmax(dim=-1)[..., :-1]
        object_confidence = class_probabilities.max(dim=-1).values
        confidence, query_index = object_confidence.max(dim=1)
        boxes = self.bbox_embed(decoder_hs).sigmoid()
        selected_boxes = boxes.gather(
            1,
            query_index[:, None, None].expand(-1, 1, boxes.shape[-1]),
        ).squeeze(1)
        return selected_boxes, confidence

    def forward_mv(self, qimgs, reimgs, q_xys, q_boxes, texts):
        """Iteratively refine each prompt query with its own pair's UAV views.

        Inputs follow the new scence dataloader convention:
            qimgs:   [M, x, 3, H, W] -- M pairs, x views per pair (first is the main)
            reimgs:  [M, 3, H, W]   -- same satellite replicated M times
            q_xys:   [M, 1, 2], q_boxes: [M, 1, 4], texts: list[M]

        For pair m, query T[m] attends sequentially to its own x views only.
        """
        if qimgs.dim() != 5:
            raise ValueError(
                f"forward_mv expects qimgs of shape [M, x, 3, H, W], got {tuple(qimgs.shape)}"
            )
        M, x = qimgs.shape[0], qimgs.shape[1]
        qimgs_flat = qimgs.flatten(0, 1)
        qimgs_nested = nested_tensor_from_tensor_list(qimgs_flat)
        if isinstance(reimgs, (list, torch.Tensor)):
            reimgs = nested_tensor_from_tensor_list(reimgs)

        qfeatures, qpos, qtoken = self.image_encoder(qimgs_nested)
        refeatures, repos, retoken = self.image_encoder(reimgs)

        qsrc, qmask = qfeatures[-1].decompose()
        resrc, remask = refeatures[-1].decompose()

        text_embeding = self.language_encoder(texts)
        T = self.prompt_encoder(text_embeding, q_xys, q_boxes)
        T = F.normalize(T, dim=-1)
        if T.shape[0] != M:
            raise ValueError(
                f"prompt batch ({T.shape[0]}) does not match number of pairs ({M})"
            )

        projected_qsrc = self.input_proj(qsrc)
        c, h_q, w_q = projected_qsrc.shape[1:]
        projected_qsrc = projected_qsrc.view(M, x, c, h_q, w_q)
        qmask = qmask.view(M, x, *qmask.shape[1:])
        qpos_last = qpos[-1].view(M, x, *qpos[-1].shape[1:])
        
        # ori_query
        view_src = projected_qsrc[:, 0]
        view_mask = qmask[:, 0]
        view_pos = qpos_last[:, 0]
        T = self.transform_query(view_src, view_mask, T, view_pos)[0][-1]
        T0 = T

        # new_query
        if x > 1:
            for view_idx in range(1, x):
                view_src = projected_qsrc[:, view_idx]
                view_mask = qmask[:, view_idx]
                view_pos = qpos_last[:, view_idx]
                T = self.transform_new_query(view_src, view_mask, T, view_pos)[0][-1]
        Tx = T

        resrc = self.input_proj(resrc)

        # for T0
        hs0 = self.transformer(resrc, remask, T0, repos[-1])[0]
        outputs_class0 = self.class_embed(hs0)
        outputs_coord0 = self.bbox_embed(hs0).sigmoid()

        # for final
        hs = self.transformer(resrc, remask, Tx, repos[-1])[0]
        outputs_class = self.class_embed(hs)
        outputs_coord = self.bbox_embed(hs).sigmoid()

        out = {
            'pred_logits': outputs_class[-1],
            'pred_boxes': outputs_coord[-1],
            'aux_out': [hs[-1], Tx],
            't0_outputs': {
                'pred_logits': outputs_class0[-1],
                'pred_boxes': outputs_coord0[-1],
            }
        }
        if self.aux_loss:
            out['aux_outputs'] = self._set_aux_loss(outputs_class, outputs_coord)
        return out

    @unused
    def _set_aux_loss(self, outputs_class, outputs_coord):
        return [{'pred_logits': a, 'pred_boxes': b} for a, b in zip(outputs_class[:-1], outputs_coord[:-1])]

    def freeze_bn(self):
        for m in self.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, FrozenBatchNorm2d)):
                m.eval()

def autopad(k, p=None, d=1):  # kernel, padding, dilation
    # Pad to 'same' shape outputs
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p

class Conv(nn.Module):
    # Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)
    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        return self.act(self.conv(x))

class SpatialGate(nn.Module):
    def __init__(self):
        super().__init__()
        kernel_size = 7
        self.compress = ChannelPool()
        self.spatial = Conv(2, 1, kernel_size, 1, (kernel_size - 1) // 2, act=nn.Sigmoid())

    def forward(self, x):
        x_compress = self.compress(x)
        scale = self.spatial(x_compress)
        return x * scale

class ChannelPool(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return torch.cat((torch.max(x, 1)[0].unsqueeze(1), torch.mean(x, 1).unsqueeze(1)), dim=1)

class TargetAwareFusion(nn.Module):
    # zxue defined fusion module
    def __init__(self, c):
        super(TargetAwareFusion, self).__init__()
        self.cos = torch.nn.functional.cosine_similarity
        self.code = nn.Sequential(
            nn.Linear(c, int(c // 2)),
            nn.ReLU(),
            nn.Linear(int(c // 2), c))
        self.sigmoid = torch.nn.Sigmoid()
        self.cosVConvLayer = nn.Sequential(
            nn.Conv2d(c, c // 16, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(c // 16, c, 1, bias=False)
        )
        self.spatialAttLayer = SpatialGate()

    def forward(self, x, x_q_cls):

        pred_mask = torch.einsum('bchw,bc->bhw', x, self.code(x_q_cls)).unsqueeze(1)

        similarity_value_b = self.cos(self.sigmoid(pred_mask).flatten(2), x.flatten(2), 2).unsqueeze(-1).unsqueeze(-1)
        similarity_logits = self.cosVConvLayer(similarity_value_b)

        f_fusion = self.sigmoid(similarity_logits) * x
        # f_fusion = x
        f_fusion = self.spatialAttLayer(f_fusion)

        return f_fusion, pred_mask, similarity_logits

class Gloal_Aggregation_Supervision(nn.Module):
    def __init__(self, c):
        super(Gloal_Aggregation_Supervision, self).__init__()
        self.object_encoder = nn.Sequential(
            Conv(c, c, 3, p=1),
            Conv(c, c, 1)
        )
        self.object_aware = TargetAwareFusion(c)
        self.reshape_object = nn.Sequential(
            nn.Conv2d(c, 1, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid()
        )

    def forward(self, x, x_q_cls):

        x_object, pred_mask_object, similarity_logits_object = self.object_aware(self.object_encoder(x), x_q_cls)

        return x_object, pred_mask_object, similarity_logits_object

class MHSA_layer(nn.Module):
    def __init__(self,
                 d_model,
                 nhead,
                 dim_feedforward=2048,
                 dropout=0.1,
                 activation="relu",
                 require_linear = True):
        super().__init__()
        # Self-Attention模块
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # FFN模块
        # Implementation of Feedforward model
        self.require_linear = require_linear
        if self.require_linear:
            self.linear1 = nn.Linear(d_model, dim_feedforward)
            self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.activation = nn.ReLU() if activation == "relu" else nn.GELU()

    def forward(self, src):
        src2 = self.self_attn(src, src, src)[0]
        src = self.norm1(src + src2)
        if self.require_linear:
            src2 = self.linear2(self.activation(self.linear1(src)))
            src = self.norm2(src+ src2)
        return src

class MHCA_layer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu"):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.activation = nn.ReLU() if activation == "relu" else nn.GELU()

    def forward(self, resrc, qsrc):
        tgt2 = self.self_attn(resrc, resrc, resrc)[0]
        tgt = self.norm1(resrc+tgt2)
        tgt2 = self.multihead_attn(query=tgt2, key=qsrc, value=qsrc)[0]
        tgt = self.norm2(tgt+tgt2)
        tgt2 = self.linear2(self.activation(self.linear1(tgt)))
        tgt = self.norm3(tgt+tgt2)
        return tgt

class IAM(nn.Module):
    def __init__(self, in_c, num_heads, n_times=4):
        super().__init__()
        self.n_times = n_times
        self.MHSA_re = nn.ModuleList([MHSA_layer(in_c, num_heads) for _ in range(self.n_times)])
        self.MHSA_q  = nn.ModuleList([MHSA_layer(in_c, num_heads) for _ in range(self.n_times)])
        self.MHCA_prompt = nn.ModuleList([MHCA_layer(in_c, num_heads) for _ in range(self.n_times)])
        self.MHCA_req = nn.ModuleList([MHCA_layer(in_c, num_heads) for _ in range(self.n_times)])
        self.focus = Gloal_Aggregation_Supervision(in_c)
        self.token_fusion = nn.Sequential(
            nn.Linear(in_c * 2, in_c * 4),
            nn.ReLU(),
            nn.Linear(in_c * 4, in_c),
            nn.ReLU()
        )

    def forward(self, x_q, x_s, prompts, qtoken, retoken):
        bs, c, qh, qw = x_q.size()
        bs, c, reh, rew = x_s.size()

        x_q = x_q.permute(2, 3, 0, 1).contiguous().view(qh * qw, bs, c)
        x_s = x_s.permute(2, 3, 0, 1).contiguous().view(reh * rew, bs, c)

        x_q = torch.cat((retoken, x_q), dim=0)
        x_s = torch.cat((qtoken, x_s), dim=0)

        for i in range(self.n_times):
            x_q = self.MHSA_q[i](x_q)
            x_q = self.MHCA_prompt[i](x_q, prompts)
            x_s = self.MHCA_req[i](x_s, x_q)
            x_s = self.MHSA_re[i](x_s)
        r_token = x_q[0]
        q_token = x_s[0]
        x_s = x_s[1:].permute(1, 2, 0).contiguous().view(bs, c, reh, rew)

        token = self.token_fusion(torch.cat((q_token, r_token), -1))

        x, pred_mask_object, similarity_logits_object= self.focus(x_s, token)
        aux = [pred_mask_object, similarity_logits_object]
        return x, aux, token

# class IAM(nn.Module):
#     def __init__(self, in_c, num_heads, n_times=4):
#         super().__init__()
#         self.n_times = n_times
#         self.MHSA_re = nn.ModuleList([MHSA_layer(in_c, num_heads, require_linear=False) for _ in range(self.n_times)])
#         self.MHSA_q  = nn.ModuleList([MHSA_layer(in_c, num_heads, require_linear=False) for _ in range(self.n_times)])
#         self.MHCA_re_q = nn.ModuleList([MHCA_layer(in_c, num_heads) for _ in range(self.n_times)])
#         self.MHCA_q_re = nn.ModuleList([MHCA_layer(in_c, num_heads) for _ in range(self.n_times)])
#         self.MHSA_q_p = nn.ModuleList([MHSA_layer(in_c, num_heads) for _ in range(self.n_times)])
#         self.MHCA_re_q_p = nn.ModuleList([MHCA_layer(in_c, num_heads) for _ in range(self.n_times)])
#         self.focus = Gloal_Aggregation_Supervision(in_c)
#         self.token_fusion = nn.Sequential(
#             nn.Linear(in_c * 2, in_c * 4),
#             nn.ReLU(),
#             nn.Linear(in_c * 4, in_c),
#             nn.ReLU()
#         )
#
#     def forward(self, x_q, x_s, prompts, qtoken, retoken):
#         bs, c, qh, qw = x_q.size()
#         bs, c, reh, rew = x_s.size()
#
#         x_q = x_q.permute(2, 3, 0, 1).contiguous().view(qh * qw, bs, c)
#         x_s = x_s.permute(2, 3, 0, 1).contiguous().view(reh * rew, bs, c)
#
#         x_q = torch.cat((retoken, x_q), dim=0)
#         x_s = torch.cat((qtoken, x_s), dim=0)
#
#         for i in range(self.n_times):
#             x_q = self.MHSA_q[i](x_q)
#             x_s = self.MHSA_re[i](x_s)
#             x_q = self.MHCA_q_re[i](x_q, x_s)
#             x_s = self.MHCA_re_q[i](x_s, x_q)
#             x_q = torch.cat((x_q, prompts), dim=0)
#             x_q = self.MHSA_q_p[i](x_q)
#             x_s = self.MHCA_re_q_p[i](x_s, x_q)
#
#         r_token = x_q[0]
#         q_token = x_s[0]
#         x_s = x_s[1:].permute(1, 2, 0).contiguous().view(bs, c, reh, rew)
#
#         token = self.token_fusion(torch.cat((q_token, r_token), -1))
#
#         x, pred_mask_object, similarity_logits_object= self.focus(x_s, token)
#         aux = [pred_mask_object, similarity_logits_object]
#         return x, aux, token

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


def draw_image(x, name):
    import matplotlib.pyplot as plt
    vis = x.detach().cpu().numpy()[0]
    vis = (vis - vis.min()) / (vis.max() - vis.min())
    vis = vis.mean(0)
    plt.imshow(vis)
    plt.axis('off')
    plt.imsave(name, vis)
