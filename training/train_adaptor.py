import warnings

warnings.filterwarnings("ignore")

# This script is for multi-view fine-tuning where the later-view adaptor,
# satellite decoder, and output heads are trainable.
# It loads a single-view / MoPT checkpoint, copies `transform_query` weights into
# `transform_new_query` when needed, freezes all other modules, and trains with
# `forward_mv` through fit_one_epoch(..., use_multiview=True).

import datetime
import os
import pickle
import time
from pathlib import Path
from functools import partial
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist

import torch.nn as nn
import torch.optim as optim
from torch import nn
from torch.utils.data import DataLoader

from LAM.LAM import LAM as LAM
from LAM.training_func import (ModelEMA, PromptAwareSemanticLoss, build_loss, get_lr_scheduler, set_optimizer_lr, weights_init)
from utils.callbacks import EvalCallback, LossHistory
from utils.eval_permutation import index_eval_view_plan, load_or_create_eval_view_plan, select_eval_views
from utils.training_mv_helpers import (
    apply_freeze_by_adaptor_train_scope,
    metric_from_values,
    score_eval_best,
    write_command,
    write_config,
)
from utils.utils import (get_classes, seed_everything, show_config,worker_init_fn)
from utils.utils_fit import fit_one_epoch
from utils.utils_bbox import DecodeBox
from eval_multiview import CachedMultiviewEvaluator, empty_metrics, group_by_satellite, update_metrics
from torch.optim import lr_scheduler
import argparse

PROJECT_ROOT = Path(__file__).resolve().parent


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ('yes', 'true', 't', '1', 'y'):
        return True
    if value in ('no', 'false', 'f', '0', 'n'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


def _metric_from_values(values, metric):
    return metric_from_values(values, metric)


def _score_eval_best(metrics, metric, modes):
    return score_eval_best(metrics, metric, modes)


def _append_adaptor_eval_best_metrics(log_dir, epoch, metrics, metric, score, best_score, saved):
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "adaptor_eval_best_metrics.txt")
    write_header = not os.path.exists(log_path) or os.path.getsize(log_path) == 0
    with open(log_path, "a") as handle:
        if write_header:
            handle.write(
                "epoch\tmetric\tscore\tbest_score\tsaved\tmode\tsamples\tskipped\tacc25\tacc50\tmiou\n"
            )
        score_text = "nan" if score is None else f"{score:.8f}"
        best_text = "nan" if best_score is None else f"{best_score:.8f}"
        for mode, values in metrics.items():
            total = values["total"]
            acc25 = _metric_from_values(values, "acc25")
            acc50 = _metric_from_values(values, "acc50")
            miou = _metric_from_values(values, "miou")
            handle.write(
                f"{epoch}\t{metric}\t{score_text}\t{best_text}\t{int(saved)}\t{mode}\t"
                f"{total}\t{values['skipped']}\t"
                f"{'nan' if acc25 is None else f'{acc25:.8f}'}\t"
                f"{'nan' if acc50 is None else f'{acc50:.8f}'}\t"
                f"{'nan' if miou is None else f'{miou:.8f}'}\n"
            )


def run_adaptor_eval_best(raw_model, args, val_lines, save_dir, log_dir, device, epoch, loss_history):
    if not args.eval_best:
        return

    data_root = args.data_root
    scene_groups = group_by_satellite(val_lines)
    view_plan, _ = load_or_create_eval_view_plan(args.eval_best_view_plan, val_lines, args.seed, max_views=4)
    view_plan_index = index_eval_view_plan(view_plan)
    eval_lines = val_lines
    if args.eval_best_max_samples is not None:
        eval_lines = val_lines[: args.eval_best_max_samples]

    previous_training = raw_model.training
    raw_model.eval()
    decode_box = DecodeBox()
    input_shape_tensor = torch.unsqueeze(torch.from_numpy(np.array([args.re_imgsz, args.re_imgsz])), 0).to(device)
    evaluator = CachedMultiviewEvaluator(
        raw_model,
        data_root,
        [args.re_imgsz, args.re_imgsz],
        [args.q_imgsz, args.q_imgsz],
        device,
        decode_box,
        input_shape_tensor,
        eval_batch_size=args.eval_best_batch_size,
        cache_device=args.eval_best_cache_device,
        amp=args.eval_best_amp,
        amp_dtype=args.eval_best_amp_dtype,
    )
    metrics = {mode: empty_metrics() for mode in args.eval_best_modes}

    print(
        f"[EvalBest] epoch={epoch} samples={len(eval_lines)} modes={args.eval_best_modes} "
        f"metric={args.eval_best_metric}",
        flush=True,
    )
    eval_start_time = time.time()
    total_eval_lines = len(eval_lines)
    for line_index, line in enumerate(eval_lines, start=1):
        scene_lines = scene_groups[line["satellite_image_path"]]
        for ann in line["annotations"]:
            mode_to_view_paths = {}
            for mode in args.eval_best_modes:
                view_paths = select_eval_views(view_plan_index, scene_lines, line, mode)
                if view_paths is None:
                    metrics[mode]["skipped"] += 1
                    continue
                mode_to_view_paths[mode] = view_paths
            if not mode_to_view_paths:
                continue
            iou_by_mode = evaluator.evaluate_prefixes(line, ann, mode_to_view_paths, args.re_imgsz)
            for mode, iou in iou_by_mode.items():
                update_metrics(metrics[mode], iou)
        if line_index % 1000 == 0 or line_index == total_eval_lines:
            elapsed = time.time() - eval_start_time
            print(
                f"[EvalBest] progress epoch={epoch} lines={line_index}/{total_eval_lines} "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )

    score = _score_eval_best(
        metrics,
        args.eval_best_metric,
        args.eval_best_modes,
    )
    best_attr = "eval_best_score"
    previous_best = getattr(loss_history, best_attr, None) if loss_history is not None else None
    saved = score is not None and (previous_best is None or score >= previous_best)
    best_score = previous_best
    if saved:
        if loss_history is not None:
            setattr(loss_history, best_attr, score)
        best_score = score
        best_path = os.path.join(save_dir, args.eval_best_path)
        print(f"Save eval-best adaptor model to {args.eval_best_path} ({args.eval_best_metric}={score:.6f}, epoch={epoch})")
        torch.save(raw_model.state_dict(), best_path)
    elif score is not None:
        print(f"[EvalBest] keep previous best ({args.eval_best_metric}={previous_best:.6f}); current={score:.6f}")
    else:
        print("[EvalBest] no valid samples; best_eval.pth not updated")

    _append_adaptor_eval_best_metrics(log_dir, epoch, metrics, args.eval_best_metric, score, best_score, saved)
    if previous_training:
        raw_model.train()
        raw_model.freeze_bn()


parser = argparse.ArgumentParser(description='LAM training')
parser.add_argument('--local-rank', type=int, default=0)
parser.add_argument('--world_size', type=int, default=4)
parser.add_argument('--master_port', type=int, default=29500)

parser.add_argument('--weights', default=str(PROJECT_ROOT.parent / 'checkpoints/init.pth'), type=str, help='pretrained weights')
parser.add_argument('--refcoco_weights', default=str(PROJECT_ROOT / 'assets/checkpoints/refcoco_pretrain_best.pth'), type=str, help='RefCOCO pretrain weights')
parser.add_argument('--init_weights', default='mopt', choices=['mopt', 'refcoco', 'custom'], help='which initialization checkpoint to load')
parser.add_argument('--dinov2_path', default=str(PROJECT_ROOT / 'assets/models/dinov2-base'), type=str, help='local DINOv2 backbone directory')
parser.add_argument('--clip_path', default=str(PROJECT_ROOT / 'assets/clip/ViT-L-14.pt'), type=str, help='local CLIP ViT-L/14 weights path')
parser.add_argument('--data_root', default='/path/to/', type=str, help='dataset root')
parser.add_argument('--data_split', default='', type=str, help='pretrained weights')
parser.add_argument('--re_imgsz', default=512, type=int, help='image size of the reference images')
parser.add_argument('--q_imgsz', default=512, type=int, help='image size of the query images')
parser.add_argument('--backbone', default='dino', type=str, help='backbone selection')
parser.add_argument('--pretrained', default=True, type=str2bool, nargs='?', const=True, help='whether to load pretrained model')
parser.add_argument('--freeze', default=False, type=str2bool, nargs='?', const=True, help='whether freeze the backbone parameters')
parser.add_argument('--start_epoch', default=0, type=int, help='where to start training')
parser.add_argument('--freeze_epochs', default=50, type=int, help='freeze training epochs')
parser.add_argument('--epochs', default=20, type=int, help='trianing epochs')
parser.add_argument('--val_batch', default=64, type=int, help='batch size')
parser.add_argument('--local_batch', default=4, type=int, help='number of prompt-target pairs sampled per scene')
parser.add_argument('--min_views', default=2, type=int, help='minimum UAV views sampled per scene; must be >=2 when train_new_query_only=True')
parser.add_argument('--max_views', default=4, type=int, help='maximum UAV views sampled per scene')
parser.add_argument('--lr', default=1e-4, type=float, help='learning rate')
parser.add_argument('--optimizer', default='adamw', type=str, help='optimizer(adamw, adam, sgd)')
parser.add_argument('--momentum', default=0.9, type=float, help='momentum')
parser.add_argument('--weight_decay', default=1e-4, type=float, help='weight_decay')
parser.add_argument('--name', default=str(PROJECT_ROOT / 'outputs/adapt'), type=str, help='save_dir')
parser.add_argument('--output_dir', default=None, type=str, help='alias for --name')
parser.add_argument('--val', default=True, type=str2bool, nargs='?', const=True, help='whether to validate the model')
parser.add_argument('--val_times', default=1, type=int, help='validation times')
parser.add_argument('--eval_best', default=True, type=str2bool, nargs='?', const=True,
                    help='run multiview eval after each epoch and save the best eval checkpoint')
parser.add_argument('--eval_best_path', default='best_eval.pth', type=str,
                    help='checkpoint filename for the best model selected by multiview eval')
parser.add_argument('--eval_best_metric', default='acc50', choices=["acc25", "acc50", "miou"],
                    help='metric averaged over eval_best_modes to select best_eval.pth')
parser.add_argument('--eval_best_modes', nargs='+', default=['1', '2', '3', '4', 'random'],
                    choices=['1', '2', '3', '4', 'random'],
                    help='multiview modes used for eval-best checkpoint selection')
parser.add_argument('--eval_best_max_samples', default=1000, type=int,
                    help='maximum validation records evaluated after each epoch; use -1 for all records')
parser.add_argument('--eval_best_batch_size', default=4, type=int,
                    help='number of prefix queries decoded together during eval-best')
parser.add_argument('--eval_best_cache_device', default='cpu', choices=['cpu', 'cuda'],
                    help='where eval-best cached image features are stored')
parser.add_argument('--eval_best_amp', default=False, type=str2bool, nargs='?', const=True,
                    help='enable autocast during eval-best forward passes')
parser.add_argument('--eval_best_amp_dtype', default='float16', choices=['float16', 'bfloat16'],
                    help='autocast dtype used when eval_best_amp is enabled')
parser.add_argument('--eval_best_view_plan', default=str(PROJECT_ROOT / 'eval_multiview_view_plan.npy'), type=str,
                    help='stable random view-order plan used by eval-best')
parser.add_argument('--gain_loss_type', default='soft_gain',
                    choices=['none', 'soft_gain', 'noharm_rescue', 'soft_plus_noharm'],
                    help='multi-view gain objective used between T0 and final Tx; none removes all gain terms')
parser.add_argument('--loss_noharm_weight', default=1.0, type=float,
                    help='outer weight for loss_noharm_rescue in the criterion weight dict')
parser.add_argument('--loss_soft_gain_weight', default=1.0, type=float,
                    help='outer weight for loss_soft_gain in the criterion weight dict')
parser.add_argument('--noharm_eps', default=0.0, type=float,
                    help='no-harm slack above the acc50 threshold')
parser.add_argument('--noharm_margin', default=0.0, type=float,
                    help='minimum Tx-over-T0 IoU margin requested for T0-failed samples')
parser.add_argument('--noharm_w_no_harm', default=3.0, type=float,
                    help='internal no-harm term weight')
parser.add_argument('--noharm_w_rescue_margin', default=1.0, type=float,
                    help='internal rescue-margin term weight')
parser.add_argument('--noharm_w_rescue_cross50', default=0.5, type=float,
                    help='internal rescue-cross-50 term weight')
parser.add_argument('--aux_loss', default=True, type=str2bool, nargs='?', const=True, help='whether to use auxiliary loss')
parser.add_argument('--workers', default=8, type=int, help='num_workers')
parser.add_argument('--embed_dim', default=256, type=int, help='embed_dims')
parser.add_argument('--train_backbone', default=False, type=str2bool, nargs='?', const=True, help='whether to train backbone')
parser.add_argument('--random_prompts', default=False, type=str2bool, nargs='?', const=True, help='whether to use random prompts during training')
parser.add_argument('--prompt_mode', default='point', choices=['point', 'click', 'box', 'text', 'all', 'random'],
                    help='which prompt modality to use; click is an alias of point')
parser.add_argument('--train_file', default='train_MoP.npy', type=str, help='training npy file name')
parser.add_argument('--val_file', default='test_MoP.npy', type=str, help='validation/test npy file name')
parser.add_argument('--oracle_manifest', default='', type=str,
                    help='optional train-only oracle 2-view manifest.pkl; fixes each train sample to base+helpful UAV view')

parser.add_argument('--cuda', default=True, type=str2bool, nargs='?', const=True, help='whether to use cuda')
parser.add_argument('--seed', default=11, type=int, help='Random seed')
parser.add_argument('--distributed', default=True, type=str2bool, nargs='?', const=True, help='whether to use DDP mode')
parser.add_argument('--fp16', default=True, type=str2bool, nargs='?', const=True, help='whether to use FP16 training')

parser.add_argument(
    '--train_new_query_only',
    default=True,
    type=str2bool,
    nargs='?',
    const=True,
    help='legacy switch for adaptor-route freezing; when true, --adaptor_train_scope chooses the trainable surface'
)
parser.add_argument('--adaptor_train_scope', default='decoder_head', choices=['new_query_only', 'decoder_head'],
                    help='new_query_only trains only transform_new_query; decoder_head preserves the older adaptor/head scope')
args = parser.parse_args()
# assert not args.freeze, "Multiview training does not support freeze/unfreeze dataloader switch yet."

if __name__ == "__main__":
    Cuda = args.cuda
    seed = args.seed
    distributed = args.distributed
    fp16 = args.fp16
    if args.init_weights == 'refcoco':
        model_path = args.refcoco_weights
    else:
        model_path = args.weights
    input_shape_reimg = [args.re_imgsz, args.re_imgsz]
    input_shape_qimg = [args.q_imgsz, args.q_imgsz]
    backbone = args.backbone
    pretrained = args.pretrained
    Freeze_Train = False if args.train_new_query_only else args.freeze
    Init_Epoch = args.start_epoch
    Freeze_Epoch = args.epochs // 4
    Freeze_batch_size = int(args.val_batch / 2 * 3)
    UnFreeze_Epoch = args.epochs
    Unfreeze_batch_size = args.val_batch
    Init_lr = args.lr
    Min_lr = Init_lr * 0.01
    optimizer_type = args.optimizer
    momentum = args.momentum
    weight_decay = args.weight_decay
    save_period = 10000
    save_dir = args.output_dir or args.name
    eval_flag = args.val
    eval_period = args.val_times
    aux_loss = args.aux_loss
    num_workers = args.workers
    prompt_mode = 'random' if args.random_prompts else args.prompt_mode
    args.data_root = args.data_root if args.data_root.endswith(os.sep) else args.data_root + os.sep
    if args.eval_best_max_samples is not None and args.eval_best_max_samples < 0:
        args.eval_best_max_samples = None
    experiment_root_path = args.data_root

    train_data_path = os.path.join(args.data_root, args.data_split, args.train_file)
    val_data_path = os.path.join(args.data_root, args.data_split, args.val_file)
    seed_everything(seed)


    from utils.dataloader import LAMDataset, LAM_dataset_collate
    from utils.dataloader_scence import LAMDataset_Scence, LAM_dataset_collate_Scence

    ngpus_per_node = torch.cuda.device_count()
    if distributed:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(seconds=7200))
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ["RANK"])
        world_size = dist.get_world_size()
        device = torch.device("cuda", local_rank)
        if local_rank == 0:
            print(f"[{os.getpid()}] (rank = {rank}, local_rank = {local_rank}) training...")
            print("Gpu Device Count : ", ngpus_per_node)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        local_rank = 0
        rank = 0
        world_size = 1

    if device.type == "cuda":
        if device.index is not None:
            torch.cuda.set_device(device.index)
        fraction = os.environ.get("ACTIVEMOPT_CUDA_MEMORY_FRACTION")
        if fraction:
            torch.cuda.set_per_process_memory_fraction(float(fraction), torch.cuda.current_device() if device.index is None else device.index)

    if args.train_new_query_only:
        if args.max_views < 2:
            raise ValueError("train_new_query_only=True requires max_views >= 2, otherwise transform_new_query is never used.")
        if args.min_views < 2:
            if local_rank == 0:
                print("[Warning] min_views < 2 while train_new_query_only=True; reset min_views to 2.")
            args.min_views = 2

    num_classes = 1

    model = LAM(backbone,
                'sine',
                256,
                args.embed_dim,
                num_classes,
                100,
                input_shape_qimg,
                device,
                args.train_backbone,
                args.aux_loss,
                args.pretrained,
                dinov2_path=args.dinov2_path,
                clip_path=args.clip_path)

    loaded_new_query = False

    if model_path != '':
        if local_rank == 0:
            print('Load weights {}.'.format(model_path))

        model_dict = model.state_dict()
        
        pretrained_dict = torch.load(model_path, map_location=device)
        load_key, no_load_key, temp_dict = [], [], {}
        for k, v in pretrained_dict.items():
            if k in model_dict.keys() and np.shape(model_dict[k]) == np.shape(v):
                temp_dict[k] = v
                load_key.append(k)
            else:
                no_load_key.append(k)
        loaded_new_query = any(k.startswith('transform_new_query.') for k in load_key)
        model_dict.update(temp_dict)
        model.load_state_dict(model_dict)
        if local_rank == 0:
            print("\nSuccessful Load Key:", str(load_key)[:500], "……\nSuccessful Load Key Num:", len(load_key))
            print("\nFail To Load Key:", str(no_load_key)[:500], "……\nFail To Load Key num:", len(no_load_key))
            print("\n\033[1;33;44m温馨提示，head部分没有载入是正常现象，Backbone部分没有载入是错误的。\033[0m")

    # Most old checkpoints do not contain `transform_new_query`. Since it has the
    # same architecture as `transform_query`, initialize it from the trained
    # single-view query transformer instead of leaving it random.
    if args.train_new_query_only and not loaded_new_query:
        model.transform_new_query.load_state_dict(model.transform_query.state_dict(), strict=True)
        if local_rank == 0:
            print("\n[Init] transform_new_query <- transform_query")

    try:
        LAM_loss = build_loss(
            num_classes,
            aux_loss=args.aux_loss,
            gain_loss_type=args.gain_loss_type,
            loss_noharm_weight=args.loss_noharm_weight,
            loss_soft_gain_weight=args.loss_soft_gain_weight,
            noharm_eps=args.noharm_eps,
            noharm_margin=args.noharm_margin,
            noharm_w_no_harm=args.noharm_w_no_harm,
            noharm_w_rescue_margin=args.noharm_w_rescue_margin,
            noharm_w_rescue_cross50=args.noharm_w_rescue_cross50,
        )
    except TypeError:
        LAM_loss = build_loss(num_classes)
    feature_loss = PromptAwareSemanticLoss().to(device)

    def freeze_adaptor_scope(model, train_scope, local_rank=0):
        if not hasattr(model, 'transform_new_query'):
            raise AttributeError("Model has no attribute `transform_new_query`. Please update LAM.py first.")

        freeze_stats = apply_freeze_by_adaptor_train_scope(model, train_scope)

        if local_rank == 0:
            print(f"\n[Adaptor train scope] {train_scope}")
            print("[Trainable parameters]")
            for name in freeze_stats["trainable_names"]:
                print("  ", name)

            print(
                f"\nTrainable params: {freeze_stats['trainable_params'] / 1e6:.3f}M / "
                f"{freeze_stats['total_params'] / 1e6:.3f}M"
            )
        return freeze_stats


    freeze_stats = None
    if args.train_new_query_only:
        freeze_stats = freeze_adaptor_scope(model, args.adaptor_train_scope, local_rank)

    if local_rank == 0:
        criterion_weight_dict = {
            key: float(value)
            for key, value in LAM_loss.weight_dict.items()
        }
        print(f"\n[Criterion weight_dict] {criterion_weight_dict}")
        write_command(save_dir)
        write_config(
            save_dir,
            args,
            freeze_stats or {},
            extra={
                "criterion_weight_dict": criterion_weight_dict,
                "active_gain_loss_keys": [
                    key
                    for key in ("loss_soft_gain", "loss_noharm_rescue")
                    if key in criterion_weight_dict
                ],
                "gain_ablation_audit": {
                    "gain_loss_type": args.gain_loss_type,
                    "loss_soft_gain_weight": args.loss_soft_gain_weight,
                    "loss_noharm_weight": args.loss_noharm_weight,
                },
            },
        )
        time_str = datetime.datetime.strftime(datetime.datetime.now(), '%Y_%m_%d_%H_%M_%S')
        log_dir = os.path.join(save_dir, "loss_log")
        loss_history = LossHistory(log_dir, model, input_shape=input_shape_reimg)
    else:
        loss_history = None

    if fp16:
        from torch.amp import GradScaler as GradScaler

        scaler = GradScaler(device='cuda', enabled=args.fp16)
    else:
        scaler = None

    model_train = model.train()

    if Cuda:
        if distributed:
            model_train = model_train.cuda(local_rank)
            LAM_loss = LAM_loss.cuda(local_rank)
            model_train = torch.nn.parallel.DistributedDataParallel(model_train, device_ids=[local_rank],
                                                                    find_unused_parameters=True)
        else:
            model_train = torch.nn.DataParallel(model)
            cudnn.benchmark = True
            model_train = model_train.to(device)
            LAM_loss = LAM_loss.to(device)

    # ema = ModelEMA(model_train)

    train_lines = np.load(train_data_path, allow_pickle=True)
    val_lines = np.load(val_data_path, allow_pickle=True)

    if args.oracle_manifest:
        with open(args.oracle_manifest, 'rb') as handle:
            oracle_records = pickle.load(handle)
        if isinstance(oracle_records, dict) and 'records' in oracle_records:
            oracle_records = oracle_records['records']
        num_train = len(oracle_records)
    else:
        num_train = len(train_lines)
    num_val = len(val_lines)

    if local_rank == 0:
        show_config(
            model_path=model_path, input_shape_reimg=input_shape_reimg, input_shape_qimg=input_shape_qimg, \
            Init_Epoch=Init_Epoch, Freeze_Epoch=Freeze_Epoch, UnFreeze_Epoch=UnFreeze_Epoch, \
            Freeze_batch_size=Freeze_batch_size, Unfreeze_batch_size=Unfreeze_batch_size, Freeze_Train=Freeze_Train, \
            Init_lr=Init_lr, Min_lr=Min_lr, optimizer_type=optimizer_type, momentum=momentum, \
            save_period=save_period, save_dir=save_dir, num_workers=num_workers, num_train=num_train, num_val=num_val
        )
        wanted_step = 5e4 if optimizer_type == "sgd" else 1.5e4
        effective_train_batch_size = 1 if args.oracle_manifest else Unfreeze_batch_size
        total_step = num_train // effective_train_batch_size * UnFreeze_Epoch
        if total_step <= wanted_step:
            if num_train // effective_train_batch_size == 0:
                raise ValueError('数据集过小，无法进行训练，请扩充数据集。')
            wanted_epoch = wanted_step // (num_train // effective_train_batch_size) + 1
            print("\n\033[1;33;44m[Warning] 使用%s优化器时，建议将训练总步长设置到%d以上。\033[0m" % (
            optimizer_type, wanted_step))
            print(
                "\033[1;33;44m[Warning] 本次运行的总训练数据量为%d，Unfreeze_batch_size为%d，共训练%d个Epoch，计算出总训练步长为%d。\033[0m" % (
                num_train, effective_train_batch_size, UnFreeze_Epoch, total_step))
            print("\033[1;33;44m[Warning] 由于总训练步长为%d，小于建议总步长%d，建议设置总世代为%d。\033[0m" % (
            total_step, wanted_step, wanted_epoch))

    if True:
        UnFreeze_flag = True

        # Keep all BatchNorm layers in eval mode. If fit_one_epoch calls .train(),
        # it is still recommended to call raw_model.freeze_bn() inside fit_one_epoch
        # right after model_train.train().
        model.freeze_bn()

        batch_size = Freeze_batch_size if Freeze_Train else Unfreeze_batch_size

        if optimizer_type in ['adam', 'adamw']:
            Init_lr_fit = Init_lr
            Min_lr_fit = Min_lr
        else:
            nbs = 64
            lr_limit_max = 5e-2
            lr_limit_min = 5e-4
            Init_lr_fit = min(max(batch_size / nbs * Init_lr, lr_limit_min), lr_limit_max)
            Min_lr_fit = min(max(batch_size / nbs * Min_lr, lr_limit_min * 1e-2), lr_limit_max * 1e-2)

        trainable_params = []
        trainable_param_names = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                trainable_params.append(param)
                trainable_param_names.append(name)

        if local_rank == 0:
            print("\n[Optimizer parameters]")
            for name in trainable_param_names:
                print("  ", name)

        if len(trainable_params) == 0:
            raise ValueError("No trainable parameters found. Check transform_new_query name.")

        if args.train_new_query_only:
            allowed_trainable_prefixes = ('transform_new_query.',)
            if args.adaptor_train_scope == 'decoder_head':
                allowed_trainable_prefixes = (
                    'transform_new_query.',
                    'transformer.',
                    'class_embed.',
                    'bbox_embed.',
                )
            bad_names = [
                name for name in trainable_param_names
                if not name.startswith(allowed_trainable_prefixes)
            ]
            if len(bad_names) > 0:
                raise ValueError("Unexpected trainable parameters found: " + str(bad_names[:20]))

        param_dicts = [
            {
                "params": trainable_params,
                "lr": Init_lr_fit,
            }
        ]
        optimizer = {
            'adam': optim.Adam(param_dicts, Init_lr_fit, betas=(momentum, 0.999), weight_decay=weight_decay),
            'adamw': optim.AdamW(param_dicts, Init_lr_fit, betas=(momentum, 0.999), weight_decay=weight_decay),
            'sgd': optim.SGD(param_dicts, Init_lr_fit, momentum=momentum, nesterov=True, weight_decay=weight_decay),
        }[optimizer_type]
        lr_scale_ratio = [1, 0.1]

        lf = lambda x: (1 - x / UnFreeze_Epoch) * (1.0 - 0.01) + 0.01  # linear
        lr_scheduler_func = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
        lr_scheduler_func.last_epoch = Init_Epoch - 1

        if args.oracle_manifest:
            epoch_step = num_train // world_size
        else:
            epoch_step = len(np.unique([p['satellite_image_path'] for p in train_lines])) // world_size
        epoch_step_val = num_val // batch_size // world_size

        if epoch_step == 0 or epoch_step_val == 0:
            raise ValueError("数据集过小，无法继续进行训练，请扩充数据集。")

        train_dataset = LAMDataset_Scence(
            args.data_root, train_lines, input_shape_reimg, input_shape_qimg,
            args.local_batch,
            train=True, random_prompts=args.random_prompts,
            prompt_mode=prompt_mode,
            min_views=args.min_views, max_views=args.max_views,
            local_rank=local_rank, world_size=world_size,
            oracle_manifest=args.oracle_manifest
        )
        val_dataset = LAMDataset(args.data_root, val_lines, input_shape_reimg, input_shape_qimg, num_classes,
                                 train=False, random_prompts=args.random_prompts, prompt_mode=prompt_mode)
        eval_dataset = LAMDataset(args.data_root, val_lines, input_shape_reimg, input_shape_qimg, num_classes,
                                  train=False, random_prompts=args.random_prompts, prompt_mode=prompt_mode)

        if distributed:
            train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, shuffle=True, )
            val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False, )
            batch_size = batch_size // ngpus_per_node
            shuffle = False
        else:
            train_sampler = None
            val_sampler = None
            shuffle = True

        gen = DataLoader(train_dataset, shuffle=shuffle, batch_size=1, num_workers=num_workers,
                         pin_memory=True,
                         drop_last=True, collate_fn=LAM_dataset_collate_Scence, sampler=train_sampler,
                         worker_init_fn=partial(worker_init_fn, rank=rank, seed=seed))
        gen_val = DataLoader(val_dataset, shuffle=shuffle, batch_size=args.val_batch, num_workers=num_workers,
                             pin_memory=True,
                             drop_last=False, collate_fn=LAM_dataset_collate, sampler=val_sampler,
                             worker_init_fn=partial(worker_init_fn, rank=rank, seed=seed))
        gen_eval = DataLoader(val_dataset, shuffle=shuffle, batch_size=1, num_workers=num_workers, pin_memory=True,
                              drop_last=False, collate_fn=LAM_dataset_collate, sampler=None,
                              worker_init_fn=partial(worker_init_fn, rank=rank, seed=seed))

        if local_rank == 0:
            eval_callback = EvalCallback(model, gen_eval, input_shape_reimg, log_dir, Cuda, eval_flag=eval_flag,
                                         period=eval_period)
        else:
            eval_callback = None

        for epoch in range(Init_Epoch, UnFreeze_Epoch):

            if distributed:
                train_sampler.set_epoch(epoch)
            fit_one_epoch(model_train, model, LAM_loss, feature_loss, loss_history, eval_callback, optimizer, epoch,
                          epoch_step, epoch_step_val, gen, gen_val, UnFreeze_Epoch, Cuda, fp16, scaler, save_period,
                          save_dir, num_val, local_rank, use_multiview=True, skip_val=not eval_flag)
            if local_rank == 0:
                run_adaptor_eval_best(model, args, val_lines, save_dir, log_dir, device, epoch + 1, loss_history)
            lr_scheduler_func.step()

            if distributed:
                dist.barrier()

        if local_rank == 0:
            loss_history.writer.close()
