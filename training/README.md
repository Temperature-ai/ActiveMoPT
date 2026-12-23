# Training

Run the four-stage pipeline from the repository root with `bash scripts/train.sh`. See the [main README](../README.md) for the environment, download links, data setup, checkpoint-selection rules, modality-schedule generator, and evaluation commands.

## Stages

1. **Multi-view adaptation:** train the incremental query module and localization decoder/head for 24 epochs. Sample two to four views, use AdamW with learning rate `5e-5`, and apply first/final detection supervision, decoder auxiliary losses, prompt semantic loss, and Preserve-Improve loss. The epsilon and margin of the latter are zero. Select the localizer for later stages with `--adapt-checkpoint last|best_eval` (default `last`). The `best_eval` checkpoint maximizes `--adapt-selection-metric` (default `acc50`) under fixed two-view evaluation after each epoch; ties keep the later epoch. Evaluation uses the first `--adapt-eval-max-samples` rows of the selection split (default 3000, or `-1` for the complete split).
2. **Oracle generation:** generate greedy trajectories over the training set in chunks of 25 scenes, then merge in manifest order. The gain threshold is `0.015`, the initial-success threshold is `0.70`, and at most seven views are used. Forced terminal states are excluded from two-head SFT losses.
3. **SFT:** train the two-head policy for 24 epochs with global batch 16 and AdamW learning rate `1e-4`. Evaluate each epoch in closed loop using PBL and select by `--sft-selection-metric` (default `acc25`). `--fixed-sft-epoch` selects an explicit epoch instead.
4. **GRPO:** train for two epochs using 32 trajectories per prompt group, eight groups per outer batch, and learning rate `1e-5`. Evaluate every `--grpo-eval-interval` group steps (default 532). Select by `--grpo-selection-metric` (default `miou`); `acc25` and `acc50` are also supported. Zero-advantage groups may skip optimizer updates. Selection uses PBL unless `--grpo-eval-prompt random` is specified.

The default selection manifest is `test_MoP.npy`, so MoP-UAV results under this configuration use test-set checkpoint selection. To select independently of testing, prepare a disjoint `val_MoP.npy` and set `--selection-file val_MoP.npy`. ActiveGeo-858 is evaluation-only.

## Devices and caching

`GPU_IDS` defines the available devices. Use `--adapt-gpus`, `--oracle-gpus`, `--sft-gpus`, and `--grpo-gpus` to allocate one, two, or four GPUs to individual stages. Adaptation defaults to one GPU and keeps four targets per GPU, so its global batch changes with GPU count. SFT keeps global batch 16; GRPO partitions each group of 32 trajectories across its devices. Sampling and floating-point reductions can differ across device counts.

The image-feature cache defaults to 4096 MiB per GPU, with CUDA memory fraction 0.72. SFT selection uses cached scene features and incremental query updates, with scalar fallback near decision boundaries. Use `--serial-selection-eval` to evaluate one target at a time; the inference CLI similarly accepts `--serial-eval`.

## Generated artifacts

Checkpoints, Oracle manifests, evaluation outputs, configuration snapshots, and caches belong under `RUN`. Completed stage directories are not overwritten. Reuse completed stages with `--stages` pointing to later stages, or use checkpoint arguments on the individual entrypoints for recovery.

New policy checkpoints reference their localizer relative to the checkpoint directory. Selected-checkpoint symlinks are also relative. Copy the whole run directory to move these dependencies together. The training and selection-evaluation entrypoints accept `--base_weights` to override a localizer reference explicitly.

Random-modality validation generates its fixed combinations from a seed; no saved combination table is bundled. The [generation script](../scripts/generate_validation_prompts.py) can write a user-generated schedule for `ACTIVEMOPT_VALIDATION_PROMPTS`. This schedule does not control training-time random modalities or fixed-modality benchmark evaluation.
