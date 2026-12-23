<p align="center"><strong>ICLR 2027</strong></p>

<h1 align="center">ActiveMoPT</h1>

<h3 align="center">Towards Active Cross-View Object Geo-Localization</h3>

<p align="center">
  <a href="mailto:yaoshunyu306@gmail.com">Shunyu Yao</a><sup>1,*</sup> &nbsp;·&nbsp;
  <a href="mailto:zhangxh2023@zju.edu.cn">Xiaohan Zhang</a><sup>1,*,†</sup> &nbsp;·&nbsp;
  Zhuoran Yang<sup>1</sup> &nbsp;·&nbsp; Haoqi Lai<sup>1</sup><br>
  Qi Ming<sup>2</sup> &nbsp;·&nbsp; Xiaoxi Hu<sup>3</sup> &nbsp;·&nbsp; Hui-Liang Shen<sup>1</sup> &nbsp;·&nbsp;
  <a href="mailto:cao_siyuan@zju.edu.cn">Si-Yuan Cao</a><sup>4,5,‡</sup>
</p>

<p align="center">
  <sup>1</sup> College of Information Science and Electronic Engineering, Zhejiang University<br>
  <sup>2</sup> College of Computer Science, Beijing University of Technology<br>
  <sup>3</sup> State Key Laboratory of Intelligent Green Vehicle and Mobility, Tsinghua University<br>
  <sup>4</sup> Ningbo Global Innovation Center, Zhejiang University<br>
  <sup>5</sup> Jinhua Institute of Zhejiang University
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.19662"><img src="docs/figures/badge-arxiv.svg" alt="arXiv" height="32"></a>
  <a href="https://github.com/Temperature-ai/ActiveMoPT"><img src="docs/figures/badge-code.svg" alt="Code" height="32"></a>
  <a href="https://drive.google.com/drive/folders/1BGt-wQPR_OsY0eUjCqDDrU5_-OTbqI4L?usp=sharing"><img src="docs/figures/badge-dataset.svg" alt="Dataset" height="32"></a>
  <a href="#citation"><img src="docs/figures/badge-bibtex.svg" alt="BibTeX" height="32"></a>
</p>

<p align="center">
  <sub><sup>*</sup> 共同一作 &nbsp;·&nbsp; <sup>†</sup> 项目负责人 &nbsp;·&nbsp; <sup>‡</sup> 通讯作者</sub>
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;·&nbsp; <a href="DATA.md">数据格式</a> &nbsp;·&nbsp; <a href="training/README.md">训练细节</a>
</p>

<p align="center">
  <img src="docs/figures/teaser.png" alt="ActiveGeo: sequential viewpoint acquisition and satellite-image object localization" width="100%">
</p>

<p align="center"><em>逐步获取有效视角，自主决定何时停止观测，完成目标在卫星图中的定位。</em></p>

## 1. 安装环境

```bash
pip install -r requirements.txt
```

下面记录实际实验环境中的版本。

| 组件 | 版本 |
|---|---|
| Python | 3.9.25 |
| PyTorch | 2.5.1+cu121 |
| torchvision | 0.20.1+cu121 |
| CUDA (PyTorch build) | 12.1 |
| cuDNN | 9.1.0 |
| transformers | 4.57.6 |
| OpenAI CLIP | 1.0 |
| NumPy | 2.0.2 |
| Pillow | 11.3.0 |
| opencv-python-headless | 4.13.0.92 |
| SciPy | 1.13.1 |
| Matplotlib | 3.9.4 |
| tqdm | 4.67.3 |
| einops | 0.8.2 |
| NLTK | 3.9.2 |
| TensorBoard | 2.20.0 |
| pytest | 8.4.2 |


## 2. 准备数据和权重

ActiveGeo-858 标注与初始化权重：[Google Drive 下载](https://drive.google.com/drive/folders/1BGt-wQPR_OsY0eUjCqDDrU5_-OTbqI4L?usp=sharing)。

准备以下资源：

- **MoP-UAV：** 包含 `train_MoP.npy`、`test_MoP.npy` 和对应图像的数据集目录。
- **ActiveGeo-858：** 从发布目录直接下载标注文件和图像恢复脚本，按照数据集 README，使用 GeoText-1652 图像包恢复图像。
- **初始化权重：** `init.pth`，使用 `checkpoints/SHA256SUMS.txt` 校验。
- **预训练骨干网络：** DINOv2-Base 模型目录，以及 OpenAI CLIP 的 `ViT-L-14.pt`。

```bash
cd /path/to/ActiveGeo-858
python restore_images.py --geotext-root /path/to/GeoText_Dataset_Offcial
```

## 3. 训练

在 ActiveMoPT 目录下执行：

```bash
export MOP_ROOT=/path/to/MoP_UAV
export MOPT=/path/to/init.pth
export DINOV2=/path/to/dinov2-base
export CLIP=/path/to/ViT-L-14.pt
export RUN=outputs/activemopt

GPU_IDS=0,1 bash scripts/train.sh
```

脚本依次完成多视角适配、Oracle 生成、SFT 和 GRPO。训练使用 MoP-UAV，ActiveGeo-858 仅用于评估。权重和生成文件均保存在 `RUN` 下。

单卡设置 `GPU_IDS=0`。各阶段可以独立使用 1、2 或 4 张 GPU：

```bash
GPU_IDS=0,1,2,3 bash scripts/train.sh \
  --adapt-gpus 1 --oracle-gpus 4 --sft-gpus 4 --grpo-gpus 4
```

单独执行阶段可使用 `--stages adapt`、`--stages oracle`、`--stages sft` 或 `--stages grpo`，所需前置产物应已存在于同一个 `RUN` 下。新实验使用新的运行目录。完整参数见 `python -m activemopt train --help`。

### 权重选择协议

比较实验前应明确指定选模数据和指标。默认行为如下：

| 阶段 | 导出权重 | 默认规则 |
|---|---|---|
| 多视角适配 | `adapt/best.pt` | 默认使用 `last.pth`；可设置 `--adapt-checkpoint best_eval` 使用评估最优权重 |
| SFT | `sft/best.pt` | 对全部 SFT 轮次进行闭环评估，选择 Acc@0.25 最高的一轮；相同分数保留较早轮次 |
| GRPO | `grpo/best.pt` | 在评估间隔处进行闭环评估，选择最终 mIoU 最高的权重；相同分数保留较早权重 |

`--adapt-checkpoint` 支持 `last` 和 `best_eval`，决定后续 Oracle、SFT、GRPO 及评估使用哪份定位器权重。选择 `best_eval` 时，使用 `--adapt-selection-metric` 指定 `acc25`、`acc50` 或 `miou`，默认 `acc50`；相同分数保留较晚轮次。适配阶段每轮在 `--selection-file` 指定的数据上进行固定双视角评估，默认取前 3000 条记录；设置 `--adapt-eval-max-samples -1` 可评估全部记录。

```bash
GPU_IDS=0,1 bash scripts/train.sh \
  --adapt-checkpoint best_eval --adapt-selection-metric acc50
```

`--sft-selection-metric` 和 `--grpo-selection-metric` 均支持 `miou`、`acc25`、`acc50`。指标根据策略完成视角获取后的最终卫星图定位框计算，终止条件包括 STOP 和最多七次观测。SFT 使用 PBL 选模；GRPO 默认也使用 PBL，每 532 个提示组步骤评估一次，可通过 `--grpo-eval-prompt` 和 `--grpo-eval-interval` 修改。指定 `--fixed-sft-epoch N` 则跳过 SFT 指标选模。

默认 `--selection-file test_MoP.npy` 会使用 MoP-UAV 测试集进行监测和权重选择。ActiveGeo-858 不参与选模。如需独立验证集，请按相同格式准备 `val_MoP.npy`，确保它与训练集、测试集均不重叠，再执行：

```bash
GPU_IDS=0,1 bash scripts/train.sh \
  --selection-file val_MoP.npy \
  --sft-selection-metric acc25 --grpo-selection-metric acc25
```

选模规则应在训练前确定，恢复 GRPO 训练时保持一致。修改指标不会自动重新选择此前保存的权重。

### 固定验证模态组合

随机模态验证为每个验证条目分配一个可重复的非空模态组合，候选模态为 point、box、text。生成方式是先从 1、2、3 中等概率选择模态数量，再抽取相应模态；这不等于对七种组合等概率抽样。训练时仍独立随机采样模态。

代码不附带已有实验的组合表。加载器默认使用种子 11，在内存中生成配置；可通过 `ACTIVEMOPT_VALIDATION_PROMPT_SEED` 改变种子。也可以生成自己的配置文件并复用：

```bash
python scripts/generate_validation_prompts.py \
  --data-file "$MOP_ROOT/test_MoP.npy" --seed 11 \
  --output "$RUN/config/validation_prompts.json"
export ACTIVEMOPT_VALIDATION_PROMPTS="$RUN/config/validation_prompts.json"
```

使用独立验证集时，将示例清单替换成对应的验证清单。也可用 `--count N` 替代 `--data-file`。配置条数不能少于加载器消费的条目数；数据顺序变化也会改变组合的分配。该配置仅影响随机模态验证加载器，不改变固定 P/B/L/PB/PL/BL/PBL 评估和策略选模协议。

### 迁移训练目录

迁移 `RUN` 时保留其中的 `adapt/`、`sft/`、`grpo/` 目录结构。新生成权重中的依赖引用及选中权重的符号链接均使用相对路径，父目录改变后无需修改权重文件。在新机器上重新配置数据集和骨干网络路径即可。通过 `--localizer` 指定外部定位器时，脚本会将它复制到 `RUN/adapt/best.pt`。

加载器也支持带绝对路径引用的已有权重，优先尝试迁移目录内对应的定位器。直接调用训练或选模评估入口时，可用 `--base_weights /path/to/localizer.pth` 显式覆盖定位器。公开评估脚本可以通过下面的 `LOCALIZER` 指定定位器。

## 4. 评估

沿用训练环境变量，并设置 ActiveGeo-858 路径：

```bash
export ACTIVEGEO_ROOT=/path/to/ActiveGeo-858

DATASET=mop bash scripts/evaluate.sh
DATASET=activegeo bash scripts/evaluate.sh

# 重复评估已有条件时，指定新的输出目录。
STAGE=both DATASET=both EVAL_DIR="$RUN/eval_both" bash scripts/evaluate.sh
```

默认结果保存在 `RUN/eval/`，已有输出不会被覆盖。添加 `--limit 10` 可进行小样本检查，结果写入 `RUN/debug/eval_smoke/`。单独下载权重后，可以这样指定：

```bash
LOCALIZER=/path/to/localizer.pth POLICY=/path/to/policy.pth \
  DATASET=mop EVAL_DIR=outputs/evaluation bash scripts/evaluate.sh
```

快速测试命令为 `python -m pytest tests`。

<a id="citation"></a>

## 引用

如果我们的工作、代码或数据集对你的研究有帮助，请引用我们的论文。

```bibtex
@inproceedings{yao2027activegeo,
  title={Towards Active Cross-View Object Geo-Localization},
  author={Yao, Shunyu and Zhang, Xiaohan and Yang, Zhuoran and Lai, Haoqi and Ming, Qi and Hu, Xiaoxi and Shen, Hui-Liang and Cao, Si-Yuan},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027}
}
```
