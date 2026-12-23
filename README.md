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
  <sub><sup>*</sup> Equal contribution &nbsp;·&nbsp; <sup>†</sup> Project lead &nbsp;·&nbsp; <sup>‡</sup> Corresponding author</sub>
</p>

<p align="center">
  <a href="README_zh.md">中文说明</a> &nbsp;·&nbsp; <a href="DATA.md">Dataset format</a> &nbsp;·&nbsp; <a href="training/README.md">Training details</a>
</p>

<p align="center">
  <img src="docs/figures/teaser.png" alt="ActiveGeo: sequential viewpoint acquisition and satellite-image object localization" width="100%">
</p>

<p align="center"><em>Acquire informative views, decide when to stop, and localize the prompted object in the satellite image.</em></p>

## 1. Installation

```bash
pip install -r requirements.txt
```

The versions used in our experiments are listed below.

| Component | Version |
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

## 2. Data and weights

Download the ActiveGeo-858 annotations and `init.pth` from [Google Drive](https://drive.google.com/drive/folders/1BGt-wQPR_OsY0eUjCqDDrU5_-OTbqI4L?usp=sharing).

Prepare the following resources:

- **MoP-UAV:** the dataset directory containing `train_MoP.npy`, `test_MoP.npy`, and the corresponding images.
- **ActiveGeo-858:** download the annotation files and restoration script from the release folder, then restore the images according to the dataset README using the GeoText-1652 image archive.
- **Initialization checkpoint:** `init.pth`; verify it using `checkpoints/SHA256SUMS.txt`.
- **Pre-trained backbones:** a DINOv2-Base model directory and `ViT-L-14.pt` for OpenAI CLIP.

```bash
cd /path/to/ActiveGeo-858
python restore_images.py --geotext-root /path/to/GeoText_Dataset_Offcial
```

## 3. Training

Run the following commands from the ActiveMoPT directory:

```bash
export MOP_ROOT=/path/to/MoP_UAV
export MOPT=/path/to/init.pth
export DINOV2=/path/to/dinov2-base
export CLIP=/path/to/ViT-L-14.pt
export RUN=outputs/activemopt

GPU_IDS=0,1 bash scripts/train.sh
```

This runs multi-view adaptation, Oracle generation, supervised fine-tuning (SFT), and GRPO in order. Train on MoP-UAV; ActiveGeo-858 is evaluation-only. Checkpoints and generated artifacts are saved under `RUN`.

Set `GPU_IDS=0` for single-GPU training. Each stage can use 1, 2, or 4 GPUs independently:

```bash
GPU_IDS=0,1,2,3 bash scripts/train.sh \
  --adapt-gpus 1 --oracle-gpus 4 --sft-gpus 4 --grpo-gpus 4
```

Use `--stages adapt`, `--stages oracle`, `--stages sft`, or `--stages grpo` to execute individual stages; their inputs must already exist under the same `RUN`. Use a new run directory for a new experiment. See `python -m activemopt train --help` for all options.

### Checkpoint selection

Choose the selection split and policy selection metrics explicitly when comparing experiments. The defaults are:

| Stage | Saved checkpoint | Default rule |
|---|---|---|
| Adaptation | `adapt/best.pt` | `last.pth` by default; use `--adapt-checkpoint best_eval` to select the best evaluation checkpoint |
| SFT | `sft/best.pt` | Maximum closed-loop Acc@0.25 across all SFT epochs; ties keep the earlier epoch |
| GRPO | `grpo/best.pt` | Maximum closed-loop final mIoU at evaluation intervals; ties keep the earlier checkpoint |

`--adapt-checkpoint` accepts `last` or `best_eval` and determines the localizer used by Oracle, SFT, GRPO, and evaluation. With `best_eval`, choose `acc25`, `acc50`, or `miou` using `--adapt-selection-metric` (default `acc50`); ties keep the later epoch. Adaptation evaluates fixed two-view inputs after each epoch on the split specified by `--selection-file`, using its first 3000 rows by default. Set `--adapt-eval-max-samples -1` to evaluate the complete split.

```bash
GPU_IDS=0,1 bash scripts/train.sh \
  --adapt-checkpoint best_eval --adapt-selection-metric acc50
```

`--sft-selection-metric` and `--grpo-selection-metric` each accept `miou`, `acc25`, or `acc50`. These measure the final satellite box after policy-controlled acquisition, including STOP or the seven-view cap. SFT selection uses PBL. GRPO selection uses PBL by default and runs every 532 prompt-group steps; configure these using `--grpo-eval-prompt` and `--grpo-eval-interval`. `--fixed-sft-epoch N` bypasses SFT metric selection.

The default `--selection-file test_MoP.npy` uses the MoP-UAV test split for monitoring and checkpoint selection. ActiveGeo-858 is not used for selection. To use an independent validation split, prepare `val_MoP.npy` in the same schema, keep it disjoint from both training and testing, and run:

```bash
GPU_IDS=0,1 bash scripts/train.sh \
  --selection-file val_MoP.npy \
  --sft-selection-metric acc25 --grpo-selection-metric acc25
```

Select the rule before training and retain it when resuming a GRPO run. Changing a metric does not retroactively reselect previously saved checkpoints.

### Validation modality schedules

Random-modality validation assigns each validation entry a repeatable, nonempty combination of point, box, and text prompts. It first samples the number of modalities uniformly from one to three, then samples that many modalities. This is not uniform sampling over all seven combinations. Training modalities continue to be sampled independently.

No saved experiment schedule is distributed. Loaders generate a schedule in memory using seed 11 by default; set `ACTIVEMOPT_VALIDATION_PROMPT_SEED` to choose another seed. To generate and reuse your own schedule:

```bash
python scripts/generate_validation_prompts.py \
  --data-file "$MOP_ROOT/test_MoP.npy" --seed 11 \
  --output "$RUN/config/validation_prompts.json"
export ACTIVEMOPT_VALIDATION_PROMPTS="$RUN/config/validation_prompts.json"
```

Use the configured selection manifest instead of `test_MoP.npy` when using a validation split. Alternatively, pass `--count N` instead of `--data-file`. The schedule must contain at least as many entries as the loader consumes; changing data order changes the assigned combinations. This schedule only affects loaders using random-modality validation. It does not change fixed P/B/L/PB/PL/BL/PBL evaluation or policy-selection protocols.

### Moving a training run

Keep `adapt/`, `sft/`, and `grpo/` together when moving `RUN`. New checkpoint references and selected-checkpoint symlinks are relative, so changing the parent directory does not require rewriting weight files. Configure dataset and backbone paths on the destination machine. An external localizer supplied through `--localizer` is copied into `RUN/adapt/best.pt`.

Loading also supports existing checkpoints with absolute references. The loader first tries the matching localizer inside the moved run; a direct training or selection-evaluation entrypoint can override it with `--base_weights /path/to/localizer.pth`. Public evaluation accepts an explicit `LOCALIZER` path as shown below.

## 4. Evaluation

Keep the environment variables from training and configure the ActiveGeo-858 dataset path:

```bash
export ACTIVEGEO_ROOT=/path/to/ActiveGeo-858

DATASET=mop bash scripts/evaluate.sh
DATASET=activegeo bash scripts/evaluate.sh

# Use a separate output directory when re-evaluating existing conditions.
STAGE=both DATASET=both EVAL_DIR="$RUN/eval_both" bash scripts/evaluate.sh
```

Evaluation results are saved under `RUN/eval/` by default. Outputs are not overwritten. Append `--limit 10` for a smoke test, which writes under `RUN/debug/eval_smoke/`. To use separately downloaded model weights:

```bash
LOCALIZER=/path/to/localizer.pth POLICY=/path/to/policy.pth \
  DATASET=mop EVAL_DIR=outputs/evaluation bash scripts/evaluate.sh
```

Run the fast tests with `python -m pytest tests`.

<a id="citation"></a>

## Citation

If you find our work, code, or dataset useful for your research, please consider citing our paper.

```bibtex
@inproceedings{yao2027activegeo,
  title={Towards Active Cross-View Object Geo-Localization},
  author={Yao, Shunyu and Zhang, Xiaohan and Yang, Zhuoran and Lai, Haoqi and Ming, Qi and Hu, Xiaoxi and Shen, Hui-Liang and Cao, Si-Yuan},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027}
}
```
