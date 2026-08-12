<div align="center">

# UMCL

### Unimodal-generated Multimodal Contrastive Learning for Cross-compression-rate Deepfake Detection

[![IJCV](https://img.shields.io/badge/IJCV-accepted-2f6fdd)](https://dl.acm.org/doi/10.1007/s11263-025-02606-0)
[![arXiv](https://img.shields.io/badge/arXiv-2511.18983-b31b1b)](https://arxiv.org/abs/2511.18983)
[![PyTorch](https://img.shields.io/badge/PyTorch-project-ee4c2c)](https://pytorch.org/)
[![Git LFS](https://img.shields.io/badge/model%20weights-Git%20LFS-7057ff)](https://git-lfs.com/)

Multimodal deepfake detection for `FaceForensics++ (FF++)`, combining facial image sequences, landmark dynamics, rPPG features, and CLIP text prompts.

</div>

---

## Highlights

- **Accepted by IJCV**: paper DOI and arXiv links are provided above.
- **Three-signal fusion**: video/rPPG, facial landmarks, and text-prompt embeddings.
- **Cross-compression setup**: training/evaluation workflows cover `raw`, `c23`, and `c40`.
- **Parallel training runner**: `train.sh` launches multiple jobs with configurable parallelism.
- **External model checkpoints**: trained `best_model_*.pt` files are intentionally not bundled in the current branch.

> This repository reflects the current research snapshot. Some dataset paths, CUDA device choices, and output roots still mirror the original lab environment and may need local edits before training.

## Table of Contents

- [Repository Status](#repository-status)
- [Architecture](#architecture)
- [Project Layout](#project-layout)
- [Installation](#installation)
- [Model Weights](#model-weights)
- [Dataset Preparation](#dataset-preparation)
- [Training](#training)
- [Evaluation](#evaluation)
- [Single-sample Inference](#single-sample-inference)
- [Important Arguments](#important-arguments)
- [Outputs](#outputs)
- [Known Limitations](#known-limitations)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)

## Repository Status

| Area | Current State |
| --- | --- |
| Dataset | FF++ only |
| Training entry | `train_main.py` |
| Evaluation entry | `test_alignment_all.py` |
| Inference entry | `inference.py` with a hardcoded `Args` example |
| Parallel runner | `train.sh` |
| Resume helpers | `train_resume_bs4.sh`, `train_resume_bs2.sh` |
| Model checkpoints | Not bundled in the current branch; keep large `.pt` files outside normal Git commits |
| Pretrained backbones | `module/rppg_weight/`, `module/LRNet_org_weights/` |

## Architecture

UMCL uses a multimodal PAD classifier implemented in `module/base_model.py`.

```text
Face frames                  -> rPPG / video backbone --+
Landmarks + landmark diff    -> DualLRNet --------------+--> Feature alignment --> Binary classifier
Text prompt templates        -> CLIP text encoder ------+
```

Main components:

- `ViT_ST_ST_Compact3_TDC_gra_sharp`: video/rPPG backbone.
- `DualLRNet`: landmark and landmark-difference encoder.
- Bundled `module/clip`: CLIP text encoder implementation.
- `PAD_Classifier`: three-branch fusion classifier.
- `FeatureAlignmentModule`: cosine-alignment layer for text, rPPG, and landmark embeddings.

The classifier outputs a two-class prediction:

- `0`: fake
- `1`: real

## Project Layout

```text
UMCL_Parallel/
|-- train_main.py                  # Main training script
|-- test_alignment_all.py          # Main evaluation script
|-- inference.py                   # Single-sample inference example
|-- train.sh                       # Parallel training runner
|-- train_resume_bs4.sh            # Resume helper for bs=4 recovery
|-- train_resume_bs2.sh            # Resume helper for bs=2 recovery
|-- test.sh                        # Evaluation shell script example
|-- config_val_160/                # FF++ split files
|-- module/
|   |-- base_model.py              # PAD_Classifier and feature alignment
|   |-- rPPG_model.py              # rPPG / video backbone
|   |-- landmark_model.py          # DualLRNet landmark encoder
|   |-- prompt_rppg.py             # Real/fake text prompt templates
|   |-- clip/                      # Bundled CLIP implementation
|   |-- LRNet_org_weights/         # Pretrained LRNet weights
|   `-- rppg_weight/               # Pretrained rPPG weights
|-- util/
|   |-- config.py                  # CLI argument definitions
|   |-- dataloader_FF_landmark.py  # FF++ frame/landmark dataloader
|   |-- loss_function.py           # Affinity loss helpers
|   |-- optim_tools.py             # AdamW parameter grouping
|   |-- phy_calc.py                # rPPG filtering and HR utilities
|   `-- logger.py                  # Logging helper
`-- model_results/                 # Checkpoints, metrics, logs, and run records
```

## Installation

Recommended runtime:

- Linux or WSL
- Python 3.9+
- CUDA-capable GPU
- Git LFS for model checkpoints

Minimal package set:

```bash
pip install torch torchvision numpy pillow scikit-learn scipy pytz tqdm ftfy regex
```

Install Git LFS before cloning or pulling model weights:

```bash
git lfs install
```

If PyTorch needs a specific CUDA build, install the matching PyTorch package first, then install the remaining dependencies.

## Model Weights

### Current Status

Trained `.pt` checkpoints are intentionally not bundled in the current branch. Keep large model files in local storage, a release asset, Git LFS with confirmed quota, or an external model registry.

The expected checkpoint layout is:

| Compression | Subsets |
| --- | --- |
| `raw` | `DF`, `F2F`, `FS`, `NT` |
| `c23` | `DF`, `F2F`, `FS`, `NT` |
| `c40` | `DF`, `F2F`, `FS`, `NT` |

Use this path pattern when restoring checkpoints locally:

```text
model_results/github_feedbackv2/runs/[<compression>]Demo_exper_init_1/FF++/all/<subset>/weight/best_model_<subset>.pt
```

If weights are distributed through Git LFS in a separate branch or release, install LFS before pulling:

```bash
git lfs install
git lfs pull
```

Pretrained backbone files:

```text
module/rppg_weight/Physformer_VIPL_fold1.pkl
module/LRNet_org_weights/g1.pth
module/LRNet_org_weights/g2.pth
```

## Dataset Preparation

### Expected Split Format

Dataset splits live in `config_val_160/`:

```text
FF++_train.txt
FF++_train2.txt
FF++_val.txt
FF++_test.txt
FF++_test2.txt
```

Each line uses:

```text
subset,subject,label
```

Examples:

```text
youtube,000,+1
Deepfakes,000_003,-1
```

Label meaning:

- `+1`: real
- `-1`: fake

### Expected FF++ Layout

`util/dataloader_FF_landmark.py` expects FF++ crops and landmark text files:

```text
FF++_landmark_c23/
|-- original_sequences/
|   `-- youtube/
|       `-- c23/
|           |-- crop_MTCNN/<subject>/face0/*.jpg
|           `-- video_landmark_new/<subject>.txt
`-- manipulated_sequences/
    |-- Deepfakes/
    |-- Face2Face/
    |-- FaceSwap/
    `-- NeuralTextures/
        `-- c23/
            |-- crop_MTCNN/<subject>/face0/*.jpg
            `-- video_landmark_new/<subject>.txt
```

Current hardcoded roots:

```python
self.real_root_dir = "/ssd7/chihyi/Dataset/DeepFake_Dataset/FF++_landmark_c23/original_sequences"
self.fake_root_dir = "/ssd7/chihyi/Dataset/DeepFake_Dataset/FF++_landmark_c23/manipulated_sequences"
```

Edit those paths before running on another machine.

### Landmark Requirements

Landmark files are loaded with `numpy.loadtxt()` and are expected to contain:

- one row per frame
- `136` values per row
- `68` landmark points in `(x, y)` format

Default sequence length is `160`. Samples with fewer than `seq_len - 30` usable frames are skipped.

## Training

### Direct Single-run Example

```bash
python train_main.py \
  --exper_name Demo_exper_init_1 \
  --train_dataset VIPL \
  --finetune_dataset FF++ \
  --subset DF \
  --comp_1_loader c23 \
  --comp_2_loader c40 \
  --comp_3_loader raw \
  --model_S 3 \
  --epoch 3 \
  --bs 4 \
  --lr 0.001 \
  --seq_len 160 \
  --train_rate c23 \
  --warmup true \
  --Mask_prob 0.0 \
  --Mask_percentage 0.5 \
  --text_prompt_filter false \
  --max_mask_count 2 \
  --text_prompt_weight 0.3 \
  --aff_alpha 0.5 \
  --aff_beta 0.3 \
  --phy_loss_w 0.1 \
  --CCTL_w 0.0 \
  --aff_loss_w 0.5 \
  --classifier_module mlp
```

### Parallel Training

`train.sh` runs a parallel grid across:

- compression rates: `raw`, `c23`, `c40`
- manipulation subsets: `DF`, `NT`, `FS`, `F2F`
- maximum parallel jobs: `4`

```bash
bash train.sh
```

Default output roots in `train.sh`:

```text
/ssd8/chihyu/Project/UMCL_Parallel/model_results/github_feedbackv2/runs
/ssd8/chihyu/Project/UMCL_Parallel/model_results/github_feedbackv2/runs/logs
```

Edit these paths if your project is not under `/ssd8/chihyu/Project/UMCL_Parallel`.

### Resume Helpers

For recovery after OOM or interrupted training:

```bash
bash train_resume_bs4.sh
bash train_resume_bs2.sh
```

The resume scripts write to dedicated `run_records/resume_*` folders and keep the original artifacts separate.

## Evaluation

### Direct Evaluation Example

```bash
python test_alignment_all.py \
  --exper_name "[c23]Demo_exper_init_1[Fix-Prompt_w=0.3][AffL-a_0.5_b0.3][WarmUp][phy_w0.1-CCTL_w0.0-AFF_w0.5][Mask_config-0.0_0.5_False_2][Classifier-mlp]" \
  --train_dataset VIPL \
  --finetune_dataset FF++ \
  --test_dataset FF++ \
  --subset DF \
  --cross_subset DF \
  --test_comp c23 \
  --comp_1_loader c23 \
  --comp_2_loader c40 \
  --comp_3_loader raw \
  --bs 1 \
  --seq_len 160 \
  --Mask_prob 0.0 \
  --Mask_percentage 0.0 \
  --text_prompt_filter true \
  --max_mask_count 0 \
  --text_prompt_weight 0.5 \
  --CCAL_alpha 0.5 \
  --CCAL_beta 0.5 \
  --aff_alpha 0.5 \
  --aff_beta 0.5 \
  --phy_loss_w 0.1 \
  --CCTL_w 0.5 \
  --aff_loss_w 0.5 \
  --classifier_module mlp
```

### Metrics

`test_alignment_all.py` reports:

- `AUC`
- `ACC`
- `APCER`
- `NPCER`
- `ACER`
- `TP / TN / FP / FN`

Prediction scores are saved as `.pkl` files under:

```text
2025_logger_beta03/test/<experiment_name>/FF++/all/<subset>/prob_save/
```

## Single-sample Inference

`inference.py` currently uses a hardcoded `Args` class rather than a standard CLI.

Edit the example at the bottom of `inference.py`:

```python
class Args:
    image_dir = "path/to/your/frames"
    landmark_path = "path/to/your/landmark.txt"
    checkpoint = "path/to/your/checkpoint.pt"
    rppg_path = "./module/rppg_weight/Physformer_VIPL_fold1.pkl"
    lrnet_comp = "c23"
    seq_len = 160
    device = "cuda"
```

Then run:

```bash
python inference.py
```

Output includes:

- predicted label: `real` or `fake`
- `prob_fake`
- `prob_real`
- `sim_tr`: text-rPPG similarity
- `sim_tl`: text-landmark similarity
- `sim_rl`: rPPG-landmark similarity

## Important Arguments

| Argument | Meaning |
| --- | --- |
| `--exper_name` | Experiment name used to build output folders |
| `--finetune_dataset` | Currently only `FF++` |
| `--subset` | Training subset: `DF`, `F2F`, `FS`, or `NT` |
| `--cross_subset` | Evaluation subset |
| `--train_rate` | Training compression: `raw`, `c23`, or `c40` |
| `--test_comp` | Evaluation compression |
| `--seq_len` | Clip length, default `160` |
| `--bs` | Batch size |
| `--output_root` | Model output root |
| `--log_root` | Log output root |
| `--text_prompt_weight` | Text-prompt feature weight |
| `--Mask_prob` | Probability of random modality masking |
| `--Mask_percentage` | Mask ratio |
| `--max_mask_count` | Maximum masked modalities |
| `--phy_loss_w` | Physiological loss weight |
| `--CCTL_w` | CCTL loss weight |
| `--aff_loss_w` | Affinity loss weight |
| `--classifier_module` | `mlp` or `trans_mlp` |

## Outputs

Training:

```text
model_results/<experiment_name>/FF++/all/<subset>/weight/
2025_logger_beta03/train/<experiment_name>/FF++/all/<subset>/
```

Parallel github-feedback run artifacts:

```text
model_results/github_feedbackv2/runs/
model_results/github_feedbackv2/runs/logs/
model_results/github_feedbackv2/runs/run_records/
```

Evaluation:

```text
2025_logger_beta03/test/<experiment_name>/FF++/all/<subset>/
2025_logger_beta03/test/<experiment_name>/FF++/all/<subset>/prob_save/
```

## Known Limitations

- FF++ is the only supported finetuning/evaluation dataset.
- Dataset roots are still hardcoded in `util/dataloader_FF_landmark.py`.
- `train_main.py` and `test_alignment_all.py` hardcode `CUDA_VISIBLE_DEVICES`.
- `inference.py` is not yet an argparse-based CLI.
- The project does not include a formal `requirements.txt` or `environment.yml`.
- Historical run artifacts, metrics, scores, and `__pycache__` files may exist in local working copies.
- The included LFS checkpoints are large. Pulling all weights requires substantial bandwidth and disk space.

## Troubleshooting

### Dataset not found

Check:

- `real_root_dir` and `fake_root_dir` in `util/dataloader_FF_landmark.py`
- subject names in `config_val_160/*.txt`
- `crop_MTCNN/<subject>/face0/*.jpg`
- `video_landmark_new/<subject>.txt`

### Wrong GPU

Update hardcoded device settings before running:

```python
os.environ["CUDA_VISIBLE_DEVICES"] = "..."
```

Known locations:

- `train_main.py`
- `test_alignment_all.py`

### Git LFS files did not download

Run:

```bash
git lfs install
git lfs pull
git lfs ls-files
```

### Final batch skipped

`test_alignment_all.py` skips batches where `face_images.shape[0] != batch_size`. This usually affects the final incomplete batch.

## Recommended Cleanup

High-value follow-up work:

1. Replace hardcoded dataset roots with CLI arguments or environment variables.
2. Remove hardcoded `CUDA_VISIBLE_DEVICES`.
3. Add `requirements.txt` or `environment.yml`.
4. Convert `inference.py` to a real CLI.
5. Move long-running training configuration into a YAML file.
6. Keep large checkpoints in Git LFS or an external model registry.
7. Exclude `__pycache__`, transient logs, and intermediate metrics from source control.

## Citation

Please cite the IJCV paper when using this project:

```bibtex
@article{umcl2025,
  title   = {Unimodal-generated Multimodal Contrastive Learning for Cross-compression-rate Deepfake Detection},
  journal = {International Journal of Computer Vision},
  year    = {2025},
  doi     = {10.1007/s11263-025-02606-0}
}
```

If author metadata is required, please update this BibTeX entry from the official publication page.
