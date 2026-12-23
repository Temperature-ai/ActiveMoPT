# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import math
from functools import partial

import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import Resize
from copy import deepcopy
from LAM.tools.ops import box_cxcywh_to_xyxy, generalized_box_iou

from LAM.tools import ops
from LAM.tools.ops import accuracy, get_world_size, is_dist_avail_and_initialized


def is_parallel(model):
    # Returns True if model is of type DP or DDP
    return type(model) in (nn.parallel.DataParallel, nn.parallel.DistributedDataParallel)


def de_parallel(model):
    # De-parallelize a model: returns single-GPU model if model is of type DP or DDP
    return model.module if is_parallel(model) else model


class ModelEMA:
    """ Updated Exponential Moving Average (EMA) from https://github.com/rwightman/pytorch-image-models
    Keeps a moving average of everything in the model state_dict (parameters and buffers)
    For EMA details see https://www.tensorflow.org/api_docs/python/tf/train/ExponentialMovingAverage
    """

    def __init__(self, model, decay=0.9999, tau=2000, updates=0):
        # Create EMA
        self.ema = deepcopy(de_parallel(model)).eval()  # FP32 EMA
        # if next(model.parameters()).device.type != 'cpu':
        #     self.ema.half()  # FP16 EMA
        self.updates = updates  # number of EMA updates
        self.decay = lambda x: decay * (1 - math.exp(-x / tau))  # decay exponential ramp (to help early epochs)
        for p in self.ema.parameters():
            p.requires_grad_(False)

    def update(self, model):
        # Update EMA parameters
        with torch.no_grad():
            self.updates += 1
            d = self.decay(self.updates)

            msd = de_parallel(model).state_dict()  # model state_dict
            for k, v in self.ema.state_dict().items():
                if v.dtype.is_floating_point:
                    v *= d
                    v += (1 - d) * msd[k].detach()

    def update_attr(self, model, include=(), exclude=('process_group', 'reducer')):
        # Update EMA attributes
        copy_attr(self.ema, model, include, exclude)


class PromptAwareSemanticLoss(nn.Module):
    def __init__(self, temperature=0.07, normalize=True, weight=0.01):
        super().__init__()
        self.temperature = temperature
        self.normalize = normalize
        self.weight = weight

    def forward(self, inputs, selected_prompts):
        """
        decoder_feats: (B, N, C)
        prompt_embeds: (B, M, C)
        """
        decoder_feats, prompt_embeds = inputs

        # 取 mean embedding（也可以改为 CLS token、max pooling等）
        decoder_repr = decoder_feats.mean(dim=1)  # (B, C)
        prompt_repr = prompt_embeds.mean(dim=1)  # (B, C)

        if self.normalize:
            decoder_repr = F.normalize(decoder_repr, dim=-1)
            prompt_repr = F.normalize(prompt_repr, dim=-1)

        # similarity matrix: (B, B)
        logits = decoder_repr @ prompt_repr.T / self.temperature

        # positive targets: diagonal is correct match
        targets = torch.arange(logits.size(0), device=logits.device)

        loss_i2t = F.cross_entropy(logits, targets)
        loss_t2i = F.cross_entropy(logits.T, targets)
        loss1 = (loss_i2t + loss_t2i) / 2 * self.weight

        B, M, C = prompt_embeds.shape
        loss2 = torch.tensor(0.0).to(prompt_embeds.device)
        # if len(selected_prompts[0]) == 1:
        #     loss2 += 0
        #
        # if len(selected_prompts[0]) == 2 and M==2:
        #     if self.normalize:
        #         modal_1 = F.normalize(prompt_embeds[:,0,:], dim=-1)
        #         modal_2 = F.normalize(prompt_embeds[:,1,:], dim=-1)
        #     # similarity matrix: (B, B)
        #     logits = modal_1 @ modal_2.T / self.temperature
        #
        #     # positive targets: diagonal is correct match
        #     targets = torch.arange(logits.size(0), device=logits.device)
        #
        #     loss_i2t = F.cross_entropy(logits, targets)
        #     loss_t2i = F.cross_entropy(logits.T, targets)
        #     loss2 = (loss_i2t + loss_t2i) / 2 * self.weight
        #
        # if len(selected_prompts[0]) == 2 and M==3:
        #     if self.normalize:
        #         if 'text' in selected_prompts[0]:
        #             modal_1 = F.normalize((prompt_embeds[:,0,:] + prompt_embeds[:,1,:]) / 2, dim=-1)
        #             modal_2 = F.normalize(prompt_embeds[:,2,:], dim=-1)
        #         else:
        #             modal_1 = F.normalize(prompt_embeds[:, 0, :], dim=-1)
        #             modal_2 = F.normalize((prompt_embeds[:,1,:] + prompt_embeds[:,2,:]) / 2, dim=-1)
        #     # similarity matrix: (B, B)
        #     logits = modal_1 @ modal_2.T / self.temperature
        #
        #     # positive targets: diagonal is correct match
        #     targets = torch.arange(logits.size(0), device=logits.device)
        #
        #     loss_i2t = F.cross_entropy(logits, targets)
        #     loss_t2i = F.cross_entropy(logits.T, targets)
        #     loss2 = (loss_i2t + loss_t2i) / 2 * self.weight
        #
        # if M == 4:
        #     if self.normalize:
        #         modal_1 = F.normalize(prompt_embeds[:, 0, :], dim=-1)
        #         modal_2 = F.normalize((prompt_embeds[:,1,:] + prompt_embeds[:,2,:]) / 2, dim=-1)
        #         modal_3 = F.normalize(prompt_embeds[:, 3, :], dim=-1)
        #     group = [[modal_1, modal_2], [modal_1, modal_3], [modal_2, modal_3]]
        #     loss2 = 0
        #     for g in group:
        #         m_1, m_2 = g
        #         # similarity matrix: (B, B)
        #         logits = m_1 @ m_2.T / self.temperature
        #
        #         # positive targets: diagonal is correct match
        #         targets = torch.arange(logits.size(0), device=logits.device)
        #
        #         loss_i2t = F.cross_entropy(logits, targets)
        #         loss_t2i = F.cross_entropy(logits.T, targets)
        #         loss2 += (loss_i2t + loss_t2i) / 2 * self.weight
        #     loss2 = loss2 / 3

        return loss1, loss2


class DiceBCELoss(nn.Module):
    def __init__(self, weight):
        super(DiceBCELoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss(reduction='mean')
        self.weight = weight

    def forward(self, inputs, targets, smooth=1):
        # flatten label and prediction tensors
        inputs1 = torch.sigmoid(inputs).view(-1)
        targets = targets.contiguous().view(-1)
        intersection = (inputs1 * targets).sum()
        dice_loss = 1 - (2. * intersection + smooth) / (inputs1.sum() + targets.sum() + smooth)

        BCE = self.bce(inputs.view(-1), targets)
        Dice_BCE = BCE + dice_loss
        return Dice_BCE * self.weight

class NegEnt(nn.Module):
    def __init__(self, weight):
        super(NegEnt, self).__init__()
        self.weight = weight
        self.bce = nn.BCEWithLogitsLoss(reduction='mean')

    def forward(self, logits):
        return self.bce(logits, torch.ones_like(logits)) * self.weight


class contrastive_loss(nn.Module):
    def __init__(self, weight):
        super(contrastive_loss, self).__init__()
        self.weight = weight

    def forward(self, inputs):
        bs, ch, w, h = inputs.size()
        return torch.mean(torch.norm(inputs, p=1) / (w * h * ch)) * self.weight


class Feature_loss(nn.Module):
    def __init__(self, weight=0.1):
        super(Feature_loss, self).__init__()
        self.weight = weight
        self.diceBCE = DiceBCELoss(0.01)
        self.negEnt = NegEnt(0.01)

    def forward(self, inputs, targets):
        loss = 0
        x_pred_mask, x_ccs_logit = inputs
        b, c, h, w = x_pred_mask.size()
        torch_resize = Resize([h, w], interpolation=0)  # 定义Resize类对象
        mask = torch_resize(targets)
        loss += self.diceBCE(x_pred_mask, mask)
        loss += self.negEnt(x_ccs_logit)

        return loss * self.weight


def loss_noharm_rescue(
    tx_iou,
    t0_iou,
    eps=0.0,
    margin=0.0,
    w_no_harm=3.0,
    w_rescue_margin=1.0,
    w_rescue_cross50=0.5,
):
    if tx_iou.numel() == 0:
        return tx_iou.sum() * 0.0

    success_mask = (t0_iou >= 0.5).to(tx_iou.dtype)
    fail_mask = (t0_iou < 0.5).to(tx_iou.dtype)

    loss_no_harm = success_mask * F.relu(0.5 + eps - tx_iou)
    loss_rescue_margin = fail_mask * F.relu(t0_iou + margin - tx_iou)
    loss_rescue_cross50 = fail_mask * F.relu(0.5 - tx_iou)

    return (
        w_no_harm * loss_no_harm.mean()
        + w_rescue_margin * loss_rescue_margin.mean()
        + w_rescue_cross50 * loss_rescue_cross50.mean()
    )


class HungarianMatcher(nn.Module):
    """
    此Matcher计算真实框和网络预测之间的分配
    因为预测多于目标，对最佳预测进行1对1匹配。
    """

    def __init__(self, cost_class: float = 1, cost_bbox: float = 1, cost_giou: float = 1):
        super().__init__()
        # 这是Cost中分类错误的相对权重
        self.cost_class = cost_class
        # 这是Cost中边界框坐标L1误差的相对权重
        self.cost_bbox = cost_bbox
        # 这是Cost中边界框giou损失的相对权重
        self.cost_giou = cost_giou
        assert cost_class != 0 or cost_bbox != 0 or cost_giou != 0, "all costs cant be 0"

    @torch.no_grad()
    def forward(self, outputs, targets):
        # 获得输入的batch_size和query数量
        bs, num_queries = outputs["pred_logits"].shape[:2]

        # 将预测结果的batch维度进行平铺
        # [batch_size * num_queries, num_classes]
        out_prob = outputs["pred_logits"].flatten(0, 1).softmax(-1)
        # [batch_size * num_queries, 4]
        out_bbox = outputs["pred_boxes"].flatten(0, 1)

        # 将真实框进行concat
        tgt_ids = torch.cat([v["labels"] for v in targets])
        tgt_bbox = torch.cat([v["boxes"] for v in targets])

        # 计算分类成本。预测越准值越小。
        cost_class = -out_prob[:, tgt_ids]

        # 计算预测框和真实框之间的L1成本。预测越准值越小。
        cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)

        # 计算预测框和真实框之间的IOU成本。预测越准值越小。
        cost_giou = -generalized_box_iou(box_cxcywh_to_xyxy(out_bbox), box_cxcywh_to_xyxy(tgt_bbox))
        # 最终的成本矩阵
        C = self.cost_bbox * cost_bbox + self.cost_class * cost_class + self.cost_giou * cost_giou
        C = C.view(bs, num_queries, -1).cpu()

        sizes = [len(v["boxes"]) for v in targets]
        # 对每一张图片进行指派任务，也就是找到真实框对应的num_queries里面最接近的预测结果，也就是指派num_queries里面一个预测框去预测某一个真实框
        indices = [linear_sum_assignment(c[i]) for i, c in enumerate(C.split(sizes, -1))]
        # 返回指派的结果
        return [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in indices]


class SetCriterion_old(nn.Module):
    """
    计算DETR的损失。该过程分为两个步骤：
    1、计算了真实框和模型输出之间的匈牙利分配
    2、根据分配结果计算损失
    """

    def __init__(self, num_classes, matcher, weight_dict, eos_coef, losses):
        super().__init__()
        # 类别数量
        self.num_classes = num_classes
        # 用于匹配的匹配类HungarianMatcher
        self.matcher = matcher
        # 损失的权值分配
        self.weight_dict = weight_dict
        # 背景的权重
        self.eos_coef = eos_coef
        # 需要计算的损失
        self.losses = losses
        # 种类的权重
        empty_weight = torch.ones(self.num_classes + 1)
        empty_weight[-1] = self.eos_coef
        self.register_buffer('empty_weight', empty_weight)

    def forward(self, outputs, targets):
        # 首先计算不属于辅助头的损失
        outputs_without_aux = {k: v for k, v in outputs.items() if k != 'aux_outputs'}
        # 通过matcher计算每一个图片，预测框和真实框的对应情况
        indices = self.matcher(outputs_without_aux, targets)

        # 计算这个batch中所有图片的总的真实框数量
        # 计算所有节点的目标框的平均数量，以实现标准化
        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=next(iter(outputs.values())).device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

        # 计算所有的损失
        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_boxes))

        # 在辅助损失的情况下，我们对每个中间层的输出重复此过程。
        if 'aux_outputs' in outputs:
            for i, aux_outputs in enumerate(outputs['aux_outputs']):
                indices = self.matcher(aux_outputs, targets)
                for loss in self.losses:
                    if loss == 'masks':
                        continue
                    kwargs = {}
                    if loss == 'labels':
                        kwargs = {'log': False}
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_boxes, **kwargs)
                    l_dict = {k + f'_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)
        return losses

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        # 根据名称计算损失
        loss_map = {
            'labels': self.loss_labels,
            'cardinality': self.loss_cardinality,
            'boxes': self.loss_boxes,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def loss_labels(self, outputs, targets, indices, num_boxes, log=True):
        assert 'pred_logits' in outputs
        # 获得输出中的分类部分
        src_logits = outputs['pred_logits']

        # 找到预测结果中有对应真实框的预测框
        idx = self._get_src_permutation_idx(indices)
        # 获得整个batch所有框的类别
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(src_logits.shape[:2], self.num_classes, dtype=torch.int64, device=src_logits.device)
        # 将其中对应的预测框设置为目标类别，否则为背景
        target_classes[idx] = target_classes_o

        # 计算交叉熵
        loss_ce = F.cross_entropy(src_logits.transpose(1, 2), target_classes, self.empty_weight)
        losses = {'loss_ce': loss_ce}
        if log:
            # TODO this should probably be a separate loss, not hacked in this one here
            losses['class_error'] = 100 - accuracy(src_logits[idx], target_classes_o)[0]
        return losses

    @torch.no_grad()
    def loss_cardinality(self, outputs, targets, indices, num_boxes):
        pred_logits = outputs['pred_logits']
        device = pred_logits.device

        # 计算每个batch真实框的数量
        tgt_lengths = torch.as_tensor([len(v["labels"]) for v in targets], device=device)
        # 计算不是背景的预测数
        card_pred = (pred_logits.argmax(-1) != pred_logits.shape[-1] - 1).sum(1)
        # 然后将不是背景的预测数和真实情况做一个l1损失
        card_err = F.l1_loss(card_pred.float(), tgt_lengths.float())
        losses = {'cardinality_error': card_err}
        return losses

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        assert 'pred_boxes' in outputs
        # 找到预测结果中有对应真实框的预测框
        idx = self._get_src_permutation_idx(indices)
        # 将预测结果中有对应真实框的预测框取出
        src_boxes = outputs['pred_boxes'][idx]
        # 取出真实框
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)

        # 预测框和所有的真实框计算l1的损失
        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')
        # 计算giou损失
        loss_giou = 1 - torch.diag(
            ops.generalized_box_iou(ops.box_cxcywh_to_xyxy(src_boxes), ops.box_cxcywh_to_xyxy(target_boxes)))
        # 返回两个损失
        losses = {}
        losses['loss_bbox'] = loss_bbox.sum() / num_boxes
        losses['loss_giou'] = loss_giou.sum() / num_boxes
        return losses

    def _get_src_permutation_idx(self, indices):
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

def build_loss_old(num_classes, dec_layers=6, aux_loss=False):
    # 用到的真实框与预测框的匹配器
    matcher = HungarianMatcher(cost_class=1, cost_bbox=5, cost_giou=2)
    # 不同损失的权重
    weight_dict = {'loss_ce': 1, 'loss_bbox': 5, 'loss_giou': 2}
    # TODO this is a hack
    if aux_loss:
        aux_weight_dict = {}
        for i in range(dec_layers - 1):
            aux_weight_dict.update({k + f'_{i}': v for k, v in weight_dict.items()})
        weight_dict.update(aux_weight_dict)
    # 要计算的三个内容
    losses = ['labels', 'boxes', 'cardinality']

    # 构建损失的类
    criterion = SetCriterion(num_classes, matcher=matcher, weight_dict=weight_dict,
                             eos_coef=0.1, losses=losses)
    return criterion

class SetCriterion(nn.Module):
    """
    DETR-style loss + soft gain loss for multi-view localization.
    """

    def __init__(
        self,
        num_classes,
        matcher,
        weight_dict,
        eos_coef,
        losses,
        gain_margin=0.0,
        gain_tau=0.2,
        gain_loss_type='soft_gain',
        noharm_eps=0.0,
        noharm_margin=0.0,
        noharm_w_no_harm=3.0,
        noharm_w_rescue_margin=1.0,
        noharm_w_rescue_cross50=0.5,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        self.losses = losses

        self.gain_margin = gain_margin
        self.gain_tau = gain_tau
        self.gain_loss_type = gain_loss_type
        self.noharm_eps = noharm_eps
        self.noharm_margin = noharm_margin
        self.noharm_w_no_harm = noharm_w_no_harm
        self.noharm_w_rescue_margin = noharm_w_rescue_margin
        self.noharm_w_rescue_cross50 = noharm_w_rescue_cross50

        empty_weight = torch.ones(self.num_classes + 1)
        empty_weight[-1] = self.eos_coef
        self.register_buffer('empty_weight', empty_weight)

    def forward(self, outputs, targets):
        # 只把最终输出送进 Hungarian matcher，避免 aux_out / t0_outputs 干扰
        outputs_main = {
            'pred_logits': outputs['pred_logits'],
            'pred_boxes': outputs['pred_boxes'],
        }

        indices = self.matcher(outputs_main, targets)

        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = torch.as_tensor(
            [num_boxes],
            dtype=torch.float,
            device=outputs_main['pred_logits'].device
        )
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

        losses = {}

        # final Tx 的正常 DETR loss
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs_main, targets, indices, num_boxes))

        # T0 分支：第一个 view 的单视角 baseline
        if 't0_outputs' in outputs:
            t0_outputs = outputs['t0_outputs']
            t0_indices = self.matcher(t0_outputs, targets)

            # T0 也保留原始 DETR 监督，避免解冻 decoder/head 后单视角输出退化。
            for loss in self.losses:
                kwargs = {}
                if loss == 'labels':
                    kwargs = {'log': False}
                t0_loss_dict = self.get_loss(loss, t0_outputs, targets, t0_indices, num_boxes, **kwargs)
                losses.update({f't0_{k}': v for k, v in t0_loss_dict.items()})

            final_iou, t0_iou = self._matched_final_t0_iou(
                outputs_main,
                t0_outputs,
                targets,
                indices,
                t0_indices,
            )

            if self.gain_loss_type in ('soft_gain', 'soft_plus_noharm'):
                losses['loss_soft_gain'] = self._loss_soft_gain_from_iou(final_iou, t0_iou)

            if self.gain_loss_type in ('noharm_rescue', 'soft_plus_noharm'):
                losses['loss_noharm_rescue'] = loss_noharm_rescue(
                    final_iou,
                    t0_iou,
                    eps=self.noharm_eps,
                    margin=self.noharm_margin,
                    w_no_harm=self.noharm_w_no_harm,
                    w_rescue_margin=self.noharm_w_rescue_margin,
                    w_rescue_cross50=self.noharm_w_rescue_cross50,
                )
                losses.update(self.noharm_rescue_stats(final_iou, t0_iou))

        # 原来的 aux decoder loss
        if 'aux_outputs' in outputs:
            for i, aux_outputs in enumerate(outputs['aux_outputs']):
                aux_main = {
                    'pred_logits': aux_outputs['pred_logits'],
                    'pred_boxes': aux_outputs['pred_boxes'],
                }
                aux_indices = self.matcher(aux_main, targets)

                for loss in self.losses:
                    if loss == 'masks':
                        continue
                    kwargs = {}
                    if loss == 'labels':
                        kwargs = {'log': False}
                    l_dict = self.get_loss(
                        loss, aux_main, targets, aux_indices, num_boxes, **kwargs
                    )
                    l_dict = {k + f'_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)

        return losses

    def _matched_final_t0_iou(self, final_outputs, t0_outputs, targets, final_indices, t0_indices):
        final_idx = self._get_src_permutation_idx(final_indices)
        t0_idx = self._get_src_permutation_idx(t0_indices)

        final_boxes = final_outputs['pred_boxes'][final_idx]
        t0_boxes = t0_outputs['pred_boxes'][t0_idx]

        if final_boxes.numel() == 0:
            zero = final_outputs['pred_boxes'].sum() * 0.0
            return zero.reshape(0), zero.detach().reshape(0)

        target_boxes_final = torch.cat(
            [t['boxes'][i] for t, (_, i) in zip(targets, final_indices)],
            dim=0
        )
        target_boxes_t0 = torch.cat(
            [t['boxes'][i] for t, (_, i) in zip(targets, t0_indices)],
            dim=0
        )

        final_iou = torch.diag(
            ops.box_iou(
                ops.box_cxcywh_to_xyxy(final_boxes),
                ops.box_cxcywh_to_xyxy(target_boxes_final)
            )[0]
        )

        with torch.no_grad():
            t0_iou = torch.diag(
                ops.box_iou(
                    ops.box_cxcywh_to_xyxy(t0_boxes),
                    ops.box_cxcywh_to_xyxy(target_boxes_t0)
                )[0]
            )

        return final_iou, t0_iou

    def _loss_soft_gain_from_iou(self, final_iou, t0_iou):
        if final_iou.numel() == 0:
            return final_iou.sum() * 0.0

        # 注意：t0_iou 已经 no_grad，不允许模型通过压低 T0 来获得 gain。
        gamma = 2.0
        d = final_iou - t0_iou
        loss_gain = F.relu(-d) - (torch.exp(gamma * d) - 1.0) / gamma

        return loss_gain.mean()

    def loss_soft_gain(self, final_outputs, t0_outputs, targets, final_indices, t0_indices):
        """
        Encourage final multi-view prediction to be better than T0 prediction.

        d = IoU(final, target) - IoU(T0, target)
        loss = relu(-d) - (exp(gamma * d) - 1) / gamma
        """
        final_iou, t0_iou = self._matched_final_t0_iou(
            final_outputs,
            t0_outputs,
            targets,
            final_indices,
            t0_indices,
        )
        return self._loss_soft_gain_from_iou(final_iou, t0_iou)

    @torch.no_grad()
    def noharm_rescue_stats(self, final_iou, t0_iou):
        if final_iou.numel() == 0:
            zero = final_iou.sum() * 0.0
            return {
                'noharm_violation_rate': zero.detach(),
                'rescue_candidate_rate': zero.detach(),
            }

        success_mask = t0_iou >= 0.5
        fail_mask = t0_iou < 0.5
        violation = success_mask & (final_iou < 0.5)
        success_count = success_mask.to(final_iou.dtype).sum()
        return {
            'noharm_violation_rate': (
                violation.to(final_iou.dtype).sum() / success_count.clamp(min=1.0)
            ).detach(),
            'rescue_candidate_rate': fail_mask.to(final_iou.dtype).mean().detach(),
        }

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            'labels': self.loss_labels,
            'cardinality': self.loss_cardinality,
            'boxes': self.loss_boxes,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def loss_labels(self, outputs, targets, indices, num_boxes, log=True):
        assert 'pred_logits' in outputs
        src_logits = outputs['pred_logits']

        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat(
            [t["labels"][J] for t, (_, J) in zip(targets, indices)]
        )

        target_classes = torch.full(
            src_logits.shape[:2],
            self.num_classes,
            dtype=torch.int64,
            device=src_logits.device
        )
        target_classes[idx] = target_classes_o

        loss_ce = F.cross_entropy(
            src_logits.transpose(1, 2),
            target_classes,
            self.empty_weight
        )

        losses = {'loss_ce': loss_ce}

        if log:
            losses['class_error'] = 100 - accuracy(src_logits[idx], target_classes_o)[0]

        return losses

    @torch.no_grad()
    def loss_cardinality(self, outputs, targets, indices, num_boxes):
        pred_logits = outputs['pred_logits']
        device = pred_logits.device

        tgt_lengths = torch.as_tensor(
            [len(v["labels"]) for v in targets],
            device=device
        )

        card_pred = (pred_logits.argmax(-1) != pred_logits.shape[-1] - 1).sum(1)
        card_err = F.l1_loss(card_pred.float(), tgt_lengths.float())

        return {'cardinality_error': card_err}

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        assert 'pred_boxes' in outputs

        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]

        target_boxes = torch.cat(
            [t['boxes'][i] for t, (_, i) in zip(targets, indices)],
            dim=0
        )

        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')

        loss_giou = 1 - torch.diag(
            ops.generalized_box_iou(
                ops.box_cxcywh_to_xyxy(src_boxes),
                ops.box_cxcywh_to_xyxy(target_boxes)
            )
        )

        losses = {}
        losses['loss_bbox'] = loss_bbox.sum() / num_boxes
        losses['loss_giou'] = loss_giou.sum() / num_boxes

        return losses

    def _get_src_permutation_idx(self, indices):
        batch_idx = torch.cat(
            [torch.full_like(src, i) for i, (src, _) in enumerate(indices)]
        )
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        batch_idx = torch.cat(
            [torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)]
        )
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

def build_loss(
    num_classes,
    dec_layers=6,
    aux_loss=False,
    gain_loss_type='soft_gain',
    loss_noharm_weight=1.0,
    loss_soft_gain_weight=1.0,
    noharm_eps=0.0,
    noharm_margin=0.0,
    noharm_w_no_harm=3.0,
    noharm_w_rescue_margin=1.0,
    noharm_w_rescue_cross50=0.5,
):
    if gain_loss_type not in ('none', 'soft_gain', 'noharm_rescue', 'soft_plus_noharm'):
        raise ValueError(f"Unsupported gain_loss_type: {gain_loss_type}")

    matcher = HungarianMatcher(cost_class=1, cost_bbox=5, cost_giou=2)

    weight_dict = {
        'loss_ce': 1,
        'loss_bbox': 5,
        'loss_giou': 2,
        't0_loss_ce': 1,
        't0_loss_bbox': 5,
        't0_loss_giou': 2,
    }
    if gain_loss_type == 'none':
        pass
    elif gain_loss_type == 'soft_gain':
        if loss_soft_gain_weight > 0:
            weight_dict.update({'loss_soft_gain': float(loss_soft_gain_weight)})
    elif gain_loss_type == 'noharm_rescue':
        if loss_noharm_weight > 0:
            weight_dict.update({'loss_noharm_rescue': float(loss_noharm_weight)})
    elif gain_loss_type == 'soft_plus_noharm':
        if loss_soft_gain_weight > 0:
            weight_dict.update({'loss_soft_gain': float(loss_soft_gain_weight)})
        if loss_noharm_weight > 0:
            weight_dict.update({'loss_noharm_rescue': float(loss_noharm_weight)})

    if aux_loss:
        aux_weight_dict = {}
        for i in range(dec_layers - 1):
            aux_weight_dict.update({
                k + f'_{i}': v
                for k, v in weight_dict.items()
                if k in ['loss_ce', 'loss_bbox', 'loss_giou']
            })
        weight_dict.update(aux_weight_dict)

    losses = ['labels', 'boxes', 'cardinality']

    criterion = SetCriterion(
        num_classes,
        matcher=matcher,
        weight_dict=weight_dict,
        eos_coef=0.1,
        losses=losses,
        gain_margin=0.0,
        gain_tau=0.2,
        gain_loss_type=gain_loss_type,
        noharm_eps=noharm_eps,
        noharm_margin=noharm_margin,
        noharm_w_no_harm=noharm_w_no_harm,
        noharm_w_rescue_margin=noharm_w_rescue_margin,
        noharm_w_rescue_cross50=noharm_w_rescue_cross50,
    )

    return criterion

def weights_init(net, init_type='normal', init_gain=0.02):
    def init_func(m):
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and classname.find('Conv') != -1:
            if init_type == 'normal':
                torch.nn.init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == 'xavier':
                torch.nn.init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == 'kaiming':
                torch.nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                torch.nn.init.orthogonal_(m.weight.data, gain=init_gain)
            else:
                raise NotImplementedError('initialization method [%s] is not implemented' % init_type)
        elif classname.find('BatchNorm2d') != -1:
            torch.nn.init.normal_(m.weight.data, 1.0, 0.02)
            torch.nn.init.constant_(m.bias.data, 0.0)

    print('initialize network with %s type' % init_type)
    net.apply(init_func)


def get_lr_scheduler(lr_decay_type, lr, min_lr, total_iters, warmup_iters_ratio=0.05, warmup_lr_ratio=0.1,
                     no_aug_iter_ratio=0.05, step_num=10):
    def yolox_warm_cos_lr(lr, min_lr, total_iters, warmup_total_iters, warmup_lr_start, no_aug_iter, iters):
        if iters <= warmup_total_iters:
            # lr = (lr - warmup_lr_start) * iters / float(warmup_total_iters) + warmup_lr_start
            lr = (lr - warmup_lr_start) * pow(iters / float(warmup_total_iters), 2) + warmup_lr_start
        elif iters >= total_iters - no_aug_iter:
            lr = min_lr
        else:
            lr = min_lr + 0.5 * (lr - min_lr) * (
                    1.0 + math.cos(
                math.pi * (iters - warmup_total_iters) / (total_iters - warmup_total_iters - no_aug_iter))
            )
        return lr

    def step_lr(lr, decay_rate, step_size, iters):
        if step_size < 1:
            raise ValueError("step_size must above 1.")
        n = iters // step_size
        out_lr = lr * decay_rate ** n
        return out_lr

    if lr_decay_type == "cos":
        warmup_total_iters = min(max(warmup_iters_ratio * total_iters, 1), 3)
        warmup_lr_start = max(warmup_lr_ratio * lr, 1e-6)
        no_aug_iter = min(max(no_aug_iter_ratio * total_iters, 1), 15)
        func = partial(yolox_warm_cos_lr, lr, min_lr, total_iters, warmup_total_iters, warmup_lr_start, no_aug_iter)
    else:
        decay_rate = (min_lr / lr) ** (1 / (step_num - 1))
        step_size = total_iters / step_num
        func = partial(step_lr, lr, decay_rate, step_size)

    return func


def set_optimizer_lr(optimizer, lr_scheduler_func, epoch, lr_scale_ratio):
    lr = lr_scheduler_func(epoch)
    for i, param_group in enumerate(optimizer.param_groups):
        param_group['lr'] = lr * lr_scale_ratio[i]
