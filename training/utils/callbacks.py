import datetime
import os
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "log" / "matplotlib"))

import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use('Agg')
import scipy.signal
from matplotlib import pyplot as plt
from torch.utils.tensorboard import SummaryWriter
from utils.utils_acc import Acc_calculate, CachedAccCalculate
import shutil
import numpy as np

from PIL import Image
from tqdm import tqdm
from .utils import cvtColor, preprocess_input, resize_image
from .utils_bbox import DecodeBox
from .utils_map import get_coco_map, get_map


class LossHistory():
    def __init__(self, log_dir, model, input_shape):
        self.log_dir    = log_dir
        self.losses     = []
        # self.val_loss   = []
        self.acc        = []
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)
        self.writer     = SummaryWriter(self.log_dir)
        # try:
        #     dummy_input     = torch.randn(2, 3, input_shape[0], input_shape[1])
        #     self.writer.add_graph(model, dummy_input)
        # except:
        #     pass

    def append_loss(self, epoch, loss, avg_acc, acc25, acc50):
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)

        self.losses.append(loss)
        # self.val_loss.append(val_loss)
        self.acc.append(avg_acc)

        with open(os.path.join(self.log_dir, "epoch_loss.txt"), 'a') as f:
            f.write(str(loss))
            f.write("\n")
        # with open(os.path.join(self.log_dir, "epoch_val_loss.txt"), 'a') as f:
        #     f.write(str(val_loss))
        #     f.write("\n")
        with open(os.path.join(self.log_dir, "epoch_acc.txt"), 'a') as f:
            f.write('acc@.25:{:.4f}, acc@.50:{:.4f}'.format(acc25, acc50))
            f.write("\n")

        self.writer.add_scalar('loss', loss, epoch)
        # self.writer.add_scalar('val_loss', val_loss, epoch)
        self.writer.add_scalar('acc', avg_acc, epoch)
        self.loss_plot()

    def loss_plot(self):
        iters = range(len(self.losses))

        plt.figure()
        plt.plot(iters, self.losses, 'red', linewidth = 2, label='train loss')
        plt.plot(iters, self.acc, 'coral', linewidth = 2, label='avg acc')
        # try:
        #     if len(self.losses) < 25:
        #         num = 5
        #     else:
        #         num = 15
            
        #     plt.plot(iters, scipy.signal.savgol_filter(self.losses, num, 3), 'green', linestyle = '--', linewidth = 2, label='smooth train loss')
        #     plt.plot(iters, scipy.signal.savgol_filter(self.val_loss, num, 3), '#8B4513', linestyle = '--', linewidth = 2, label='smooth val loss')
        # except:
        #     pass

        plt.grid(True)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend(loc="upper right")

        plt.savefig(os.path.join(self.log_dir, "epoch_loss.png"))

        plt.cla()
        plt.close("all")

class EvalCallback():
    def __init__(self, net, loader, input_shape, log_dir, cuda, confidence=0.05, eval_flag=True, period=1):
        super(EvalCallback, self).__init__()
        
        self.net                = net
        self.loader             = loader
        self.input_shape        = input_shape
        self.log_dir            = log_dir
        self.confidence         = confidence
        self.eval_flag          = eval_flag
        self.period             = period
        self.maps       = [0]
        self.epoches    = [0]
        self.image_feature_cache = None
        if self.eval_flag:
            with open(os.path.join(self.log_dir, "epoch_map.txt"), 'a') as f:
                f.write(str(0))
                f.write("\n")
    
    def on_epoch_end(self, epoch, model_eval):
        if not self.eval_flag:
            return (0, 0, 0, 0, 0, 0)
        self.net       = model_eval
        self.evaluator = CachedAccCalculate(
            model_eval, self.loader, self.input_shape, 1,
            image_feature_cache=self.image_feature_cache,
        )
        self.image_feature_cache = self.evaluator.image_feature_cache
        acc_25, acc_50, acc_25_topk3, acc_50_topk3, acc_25_topk5, acc_50_topk5 = self.evaluator.calculate()
        return acc_25, acc_50, acc_25_topk3, acc_50_topk3, acc_25_topk5, acc_50_topk5
            
