from tqdm import tqdm
from utils.utils_bbox import DecodeBox
import torch
import torch.nn.functional as F
import numpy as np
from LAM.tools.ops import box_cxcywh_to_xyxy
from LAM.tools.ops import nested_tensor_from_tensor_list
import time


def _unwrap_model(model):
    return model.module if hasattr(model, "module") else model


class ImageFeatureCache(object):
    def __init__(self, cache_device="cpu"):
        self.cache_device = torch.device(cache_device)
        self.features = {}

    def get(self, model, image, image_name, device):
        key = str(image_name)
        if key not in self.features:
            image = image.to(device)
            if image.dim() == 4:
                if image.shape[0] != 1:
                    raise ValueError(f"ImageFeatureCache expects one image per key, got {tuple(image.shape)}")
                image = image.squeeze(0)
            nested = nested_tensor_from_tensor_list([image])
            features, pos, token = model.image_encoder(nested)
            src, mask = features[-1].decompose()
            self.features[key] = {
                "src": src.detach().to(self.cache_device),
                "mask": mask.detach().to(self.cache_device),
                "pos": pos[-1].detach().to(self.cache_device),
            }
        cached = self.features[key]
        return {
            "src": cached["src"].to(device),
            "mask": cached["mask"].to(device),
            "pos": cached["pos"].to(device),
        }


class CachedAccCalculate(object):
    def __init__(self, model, dataloader, input_shape, batch_size, image_feature_cache=None):
        self.model = model
        self.base_model = _unwrap_model(model)
        self.dataloader = dataloader
        self.batch_size = batch_size
        self.DecodeBox = DecodeBox()
        self.input_shape_np = np.array((input_shape[0], input_shape[1]))
        self.image_feature_cache = image_feature_cache or ImageFeatureCache()
        self.last_ious = []

    def _device(self):
        return next(self.base_model.parameters()).device

    def _forward_from_cache(self, q_img, re_img, q_xys, q_boxes, texts, query_names, sat_names):
        device = self._device()
        q_name = query_names[0] if query_names else "__query_0"
        sat_name = sat_names[0] if sat_names else "__sat_0"

        q_feature = self.image_feature_cache.get(self.base_model, q_img[0], q_name, device)
        re_feature = self.image_feature_cache.get(self.base_model, re_img[0], sat_name, device)

        q_xys = q_xys.to(device)
        q_boxes = q_boxes.to(device)

        text_embedding = self.base_model.language_encoder(texts)
        prompt_embedding = self.base_model.prompt_encoder(text_embedding, q_xys, q_boxes)
        prompt_embedding = F.normalize(prompt_embedding, dim=-1)

        query_src = self.base_model.input_proj(q_feature["src"])
        enhanced_query = self.base_model.transform_query(
            query_src, q_feature["mask"], prompt_embedding, q_feature["pos"]
        )[0]

        ref_src = self.base_model.input_proj(re_feature["src"])
        hs = self.base_model.transformer(
            ref_src, re_feature["mask"], enhanced_query[-1], re_feature["pos"]
        )[0]

        outputs_class = self.base_model.class_embed(hs)
        outputs_coord = self.base_model.bbox_embed(hs).sigmoid()
        return {
            "pred_logits": outputs_class[-1],
            "pred_boxes": outputs_coord[-1],
            "aux_out": [hs[-1], enhanced_query[-1]],
        }

    def calculate(self):
        steps = len(self.dataloader)
        print('Evaluation begins...')
        pbar = tqdm(total=steps, desc=f'Evaluating...', postfix=dict, mininterval=0.3)

        acc_50 = 0
        acc_25 = 0
        acc_50_topk3 = 0
        acc_25_topk3 = 0
        acc_25_topk5 = 0
        acc_50_topk5 = 0
        IoUs = []
        device = self._device()
        input_shape = torch.unsqueeze(torch.from_numpy(self.input_shape_np), 0).to(device)

        with torch.no_grad():
            for batch in self.dataloader:
                q_img, re_img, q_xys, q_boxes, targets, re_mask, texts = batch[:7]
                query_names = batch[7] if len(batch) > 7 else []
                sat_names = batch[8] if len(batch) > 8 else []
                targets = [{key: ann[key].to(device) for key in ann} for ann in targets]

                outputs = self._forward_from_cache(
                    q_img, re_img, q_xys, q_boxes, texts, query_names, sat_names
                )
                decoded_list = self.DecodeBox(outputs, input_shape)
                if len(decoded_list) == 0:
                    IoUs.append(0.0)
                    pbar.update(1)
                    continue
                decoded = torch.cat([out for out in decoded_list])
                if len(decoded) == 0:
                    IoUs.append(0.0)
                    pbar.update(1)
                    continue

                confidence = decoded[:, 4]
                max_loc = torch.argwhere(confidence == confidence.max())
                result = decoded[max_loc[0][0], :].unsqueeze(0)

                gt_bbox = targets[0]['boxes'].clone()
                gt_bbox[:, [0, 2]] = gt_bbox[:, [0, 2]] * input_shape[0][0]
                gt_bbox[:, [1, 3]] = gt_bbox[:, [1, 3]] * input_shape[0][1]
                gt_bbox = box_cxcywh_to_xyxy(gt_bbox)

                IoU = self.bbox_iou(result, gt_bbox)
                for iou in IoU:
                    IoUs.append(iou)
                    if iou > 0.5:
                        acc_50 += 1
                    if iou > 0.25:
                        acc_25 += 1
                pbar.update(1)

        pbar.close()
        if IoUs:
            print('Evaluation completes!, average IoU: %.2f%%' % (torch.tensor(IoUs).mean() * 100))
        else:
            print('Evaluation completes!, no samples evaluated')
        self.last_ious = [float(iou) for iou in IoUs]
        return acc_25, acc_50, acc_25_topk3, acc_50_topk3, acc_25_topk5, acc_50_topk5

    def bbox_iou(self, box1, box2, x1y1x2y2=True):
        if x1y1x2y2:
            b1_x1, b1_y1, b1_x2, b1_y2 = box1[:, 0], box1[:, 1], box1[:, 2], box1[:, 3]
            b2_x1, b2_y1, b2_x2, b2_y2 = box2[:, 0], box2[:, 1], box2[:, 2], box2[:, 3]
        else:
            b1_x1, b1_x2 = box1[:, 0] - box1[:, 2] / 2, box1[:, 0] + box1[:, 2] / 2
            b1_y1, b1_y2 = box1[:, 1] - box1[:, 3] / 2, box1[:, 1] + box1[:, 3] / 2
            b2_x1, b2_x2 = box2[:, 0] - box2[:, 2] / 2, box2[:, 0] + box2[:, 2] / 2
            b2_y1, b2_y2 = box2[:, 1] - box2[:, 3] / 2, box2[:, 1] + box2[:, 3] / 2

        inter_rect_x1 = torch.max(b1_x1, b2_x1)
        inter_rect_y1 = torch.max(b1_y1, b2_y1)
        inter_rect_x2 = torch.min(b1_x2, b2_x2)
        inter_rect_y2 = torch.min(b1_y2, b2_y2)
        inter_area = torch.clamp(inter_rect_x2 - inter_rect_x1, 0) * torch.clamp(inter_rect_y2 - inter_rect_y1, 0)
        b1_area = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
        b2_area = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
        return inter_area / (b1_area + b2_area - inter_area + 1e-16)


class Acc_calculate(object):
    def __init__(self, model, dataloader, input_shape, batch_size):
        self.model = model
        self.dataloader = dataloader
        self.batch_size = batch_size
        self.input_shape = np.array((input_shape[0], input_shape[1]))
        self.DecodeBox = DecodeBox()
        self.input_shape = torch.unsqueeze(torch.from_numpy(self.input_shape), 0).cuda()

    def calculate(self):

        steps = len(self.dataloader)
        print('Evaluation begins...')
        pbar = tqdm(total=steps, desc=f'Evaluating...', postfix=dict, mininterval=0.3)

        acc_50 = 0
        acc_25 = 0
        acc_50_topk3 = 0
        acc_25_topk3 = 0
        acc_25_topk5 = 0
        acc_50_topk5 = 0

        # for processing dataset
        iou_0_25 = []
        iou_25_50 = []
        iou_50_ = []

        IoUs = []

        for i, batch in enumerate(self.dataloader):
            if True:
                q_img, re_img, q_xys, q_boxes, targets, re_mask, texts = batch[:7]
                b, _, _, _ = q_img.size()
                with torch.no_grad():
                    q_img = q_img.cuda()
                    reimg = re_img.cuda()
                    q_xys = q_xys.cuda()
                    q_boxes = q_boxes.cuda()
                    targets = [{key: ann[key].cuda() for key in ann} for ann in targets]
                    # re_mask = re_mask.cuda()

                    outputs = self.model(q_img, reimg, q_xys, q_boxes, texts)

                    hs = outputs['aux_out'][0]

                    outputs = self.DecodeBox(outputs, self.input_shape)

                    outputs = torch.cat([out for out in outputs])

                    confidence = outputs[:, 4]
                    max_loc = torch.argwhere(confidence == confidence.max())
                    result = outputs[max_loc[0][0], :].unsqueeze(0)

                    gt_bbox = targets[0]['boxes']
                    gt_bbox[:, [0, 2]] = gt_bbox[:, [0, 2]] * self.input_shape[0][0]
                    gt_bbox[:, [1, 3]] = gt_bbox[:, [1, 3]] * self.input_shape[0][1]
                    gt_bbox = box_cxcywh_to_xyxy(gt_bbox)

                    IoU = self.bbox_iou(result, gt_bbox)
                    for iou in IoU:
                        IoUs.append(iou)
                        if iou > 0.5:
                            acc_50 += 1
                            # save_np = hs.detach().cpu().numpy()[0]
                            # np.save('tsne_wloss/' + str(i) + '.npy', save_np)
                            # iou_50_.append([queryimg_names[0], rsimg_names[0], result.detach().cpu().numpy()[0]])
                        if iou > 0.25:
                            acc_25 += 1
                    #     if i > 0.25 and i <= 0.5:
                    #         iou_25_50.append([queryimg_names[0], rsimg_names[0], result.detach().cpu().numpy()[0]])
                    # if i <= 0.25:
                    #     iou_0_25.append([queryimg_names[0], rsimg_names[0], result.detach().cpu().numpy()[0]])

                # flag_50 = 0
                # flag_25 = 0
                #
                # max_topk, max_topk_loc = torch.topk(confidence, k=3, largest=True)
                # for loc in max_topk_loc:
                #     result  = outputs[loc, :].unsqueeze(0)
                #     IoU = self.bbox_iou(result, gt_bbox).sum()
                #     if IoU>0.5 and flag_50 == 0:
                #             acc_50_topk3 += 1
                #             flag_50 = 1
                #     if IoU>0.25 and flag_25 == 0:
                #             acc_25_topk3 += 1
                #             flag_25 = 1
                #
                # flag_50 = 0
                # flag_25 = 0
                #
                # max_topk, max_topk_loc = torch.topk(confidence, k=5, largest=True)
                # for loc in max_topk_loc:
                #     result = outputs[loc, :].unsqueeze(0)
                #     IoU = self.bbox_iou(result, gt_bbox).sum()
                #     if IoU > 0.5 and flag_50 == 0:
                #         acc_50_topk5 += 1
                #         flag_50 = 1
                #     if IoU > 0.25 and flag_25 == 0:
                #         acc_25_topk5 += 1
                #         flag_25 = 1
            pbar.update(1)
        pbar.close()
        print('Evaluation completes!, average IoU: %.2f%%' % (torch.tensor(IoUs).mean() * 100))
        # np.save('dataset_analysis/iou_0_25_test.npy', np.asarray(iou_0_25, dtype = object))
        # np.save('dataset_analysis/iou_25_50_test.npy', np.asarray(iou_25_50, dtype = object))
        # np.save('dataset_analysis/iou_50_test.npy', np.asarray(iou_50_, dtype = object))
        return acc_25, acc_50, acc_25_topk3, acc_50_topk3, acc_25_topk5, acc_50_topk5

    def bbox_iou(self, box1, box2, x1y1x2y2=True):
        if x1y1x2y2:
            # Get the coordinates of bounding boxes
            b1_x1, b1_y1, b1_x2, b1_y2 = box1[:, 0], box1[:, 1], box1[:, 2], box1[:, 3]
            b2_x1, b2_y1, b2_x2, b2_y2 = box2[:, 0], box2[:, 1], box2[:, 2], box2[:, 3]
        else:
            # Transform from center and width to exact coordinates
            b1_x1, b1_x2 = box1[:, 0] - box1[:, 2] / 2, box1[:, 0] + box1[:, 2] / 2
            b1_y1, b1_y2 = box1[:, 1] - box1[:, 3] / 2, box1[:, 1] + box1[:, 3] / 2
            b2_x1, b2_x2 = box2[:, 0] - box2[:, 2] / 2, box2[:, 0] + box2[:, 2] / 2
            b2_y1, b2_y2 = box2[:, 1] - box2[:, 3] / 2, box2[:, 1] + box2[:, 3] / 2

        # get the coordinates of the intersection rectangle
        inter_rect_x1 = torch.max(b1_x1, b2_x1)
        inter_rect_y1 = torch.max(b1_y1, b2_y1)
        inter_rect_x2 = torch.min(b1_x2, b2_x2)
        inter_rect_y2 = torch.min(b1_y2, b2_y2)
        # Intersection area
        inter_area = torch.clamp(inter_rect_x2 - inter_rect_x1, 0) * torch.clamp(inter_rect_y2 - inter_rect_y1, 0)
        # Union Area
        b1_area = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
        b2_area = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)

        # print(box1, box1.shape)
        # print(box2, box2.shape)
        return inter_area / (b1_area + b2_area - inter_area + 1e-16)
