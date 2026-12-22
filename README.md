<h1 align="center">DS-DiT (ECCV 2026)</h1>

<p align="center">
  <strong>Learning to Balance: Decoupled Siamese Diffusion Transformer<br>for Reference-Based Remote Sensing Image Super-Resolution</strong>
</p>

<p align="center">
  Bin Luo, Runmin Dong<sup>*</sup>, Zhaoyang Luo, Jinxiao Zhang, Jiyao Zhao, Fan Wei, Haohuan Fu<sup>*</sup><br>
  <sub>* Corresponding authors</sub>
</p>

<p align="center">
  <a href="https://doi.org/10.1007/978-3-032-37029-7_16">📄&nbsp;Paper</a>&ensp;
  <a href="https://arxiv.org/abs/2605.17980">↗&nbsp;arXiv</a>&ensp;
  <a href="https://drive.google.com/drive/folders/1UG8jui9aAAeRkcwcxj5CEwT1ijNq9qgJ?usp=drive_link">📦&nbsp;SECOND&nbsp;8×</a>&ensp;
  <a href="#quick-start">⚡&nbsp;Quick&nbsp;start</a>
</p>

<p align="center">Official PyTorch implementation for <strong>8×, 10×, and 16×</strong> remote sensing super-resolution.</p>

## Method

DS-DiT combines a low-resolution observation (LR) with a high-resolution reference (Ref) of the same area from a different date. It learns where to transfer texture without a change detection mask.

- **Decoupled siamese attention.** Two attention paths connect the noisy latent to LR and Ref separately. Both share the latent’s query, key, and value projections.
- **Patch-Level Weighting (PLW).** DS-DiT weighs LR structure and Ref texture separately for each patch.
- **Inference-time autoguidance.** DS-DiT uses the difference between velocity predictions under strong and weak reference conditions to guide sampling without extra training.

![DS-DiT architecture and the two attention paths in a transformer block.](assets/architecture.png)

## Results

![Visual comparisons at 8× and 16× on SECOND and FUSU.](assets/comparison.jpg)

**Visual comparison.** Rows (a–b) show SECOND and (c–d) show FUSU, each at 8× and 16×. In (c), DS-DiT (bottom right) recovers road markings while preserving the target’s sparser vegetation.

**Quantitative results.** DS-DiT achieved the lowest LPIPS, FID, and DISTS in all seven settings. It led on all five metrics for Real-RefRSSRD at 10×.

<div align="center">

| Dataset | Scale | LPIPS ↓ | FID ↓ | DISTS ↓ | CLIPIQA ↑ | MUSIQ ↑ |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| SECOND | 8× | 0.2174 | 15.87 | 0.1090 | 0.4698 | 49.04 |
| SECOND | 16× | 0.2905 | 21.58 | 0.1334 | 0.4875 | 48.65 |
| FUSU | 8× | 0.1741 | 13.01 | 0.1054 | 0.5306 | 52.84 |
| FUSU | 16× | 0.2301 | 19.52 | 0.1309 | 0.5339 | 53.21 |
| CNAM-CD | 8× | 0.2101 | 35.76 | 0.1109 | 0.4446 | 44.08 |
| CNAM-CD | 16× | 0.2789 | 45.79 | 0.1361 | 0.4325 | 43.35 |
| Real-RefRSSRD | 10× | 0.3261 | 31.56 | 0.1809 | 0.6456 | 57.09 |

</div>

SECOND, FUSU, and CNAM-CD use bicubic downsampling. Real-RefRSSRD pairs 10 m Sentinel-2 imagery with 1 m NAIP imagery.

## Quick start

Use a BF16-capable CUDA GPU with PyTorch ≥ 2.0 and a compatible torchvision build.

```bash
git clone https://github.com/B1nary-L/DS-DiT.git
cd DS-DiT
conda create -n dsdit python=3.10 -y
conda activate dsdit
python -m pip install -r requirements.txt
```

### Downloads

We release one DS-DiT checkpoint for **SECOND 8×**.

- [`0080000.pt`](https://drive.google.com/drive/folders/1Ye3tzVuvA-W-zZWCWqJY7GWVNkw-N5fQ) (6.04 GB) — DS-DiT checkpoint
- [`SECOND.tar`](https://drive.google.com/drive/folders/1YonjLo6MMFJ9yM2a2iE3MPR1pMh-WKUW) (5.12 GB) — SECOND dataset
- `sd3_medium.safetensors` — Stable Diffusion 3 Medium from [Hugging Face](https://huggingface.co/stabilityai/stable-diffusion-3-medium) or [ModelScope](https://www.modelscope.cn/models/AI-ModelScope/stable-diffusion-3-medium)

### Data layout

Extract `SECOND.tar` and arrange the files as shown. Inference requires both weight files and the test LR and Ref pairs. Add the corresponding HR targets for evaluation.

```text
preset/
├── checkpoints/0080000.pt
├── models/stable-diffusion-3-medium/sd3_medium.safetensors
└── datasets/SECOND/
    ├── test/
    │   ├── LR_x8/0001.png
    │   ├── Ref/0001.png
    │   └── HR/0001.png
    └── train/
        ├── LR_x8/0002.png
        ├── Ref/0002.png
        └── HR/0002.png
```

- Use matching filenames. Training matches by name, while inference pairs files in sorted order.
- Upsample LR to the target size with bicubic interpolation before loading. For SECOND 8×, resize 64 × 64 to 512 × 512. Use 512 × 512 for FUSU and CNAM-CD, and 480 × 480 for Real-RefRSSRD.

## Inference

**Single GPU** · SECOND 8× with 40 Euler steps and autoguidance

```bash
python infer_sr.py \
  --pretrained_model preset/models/stable-diffusion-3-medium/sd3_medium.safetensors \
  --checkpoint preset/checkpoints/0080000.pt \
  --lr_dir preset/datasets/SECOND/test/LR_x8 \
  --ref_dir preset/datasets/SECOND/test/Ref \
  --output_dir preset/output --image_size 512 \
  --sampler euler --steps 40 --seed 0 \
  --autog --ref_scale 1.0 --ref_scale_weak 0.0 --guidance 1.2
```

Use `--guidance 1.2` for SECOND and `1.1` for other datasets. Omit `--autog` to disable autoguidance.

**Four GPUs** · Set `autog=1` in `run_infer.sh` to match the example above. This changes the output directory from `preset/output/` to `preset/output_w1.2/`.

```bash
bash run_infer.sh
```

## Evaluation

We use [pytorch-fid](https://github.com/mseitzer/pytorch-fid) for FID and [IQA-PyTorch](https://github.com/chaofengc/IQA-PyTorch) for LPIPS, DISTS, CLIPIQA, and MUSIQ.

Set `SR` to the output directory and `HR` to the ground truth from the target date. Match filenames across the full test split.

```bash
python -m pip install pytorch-fid pyiqa

SR=preset/output
HR=preset/datasets/SECOND/test/HR

python -m pytorch_fid "$SR" "$HR" --device cuda:0
pyiqa lpips dists -t "$SR" -r "$HR" --device cuda
pyiqa clipiqa musiq -t "$SR" --device cuda
```

Report FID over the full test set and the mean per-image score for each remaining metric.

## Training

We initialize DS-DiT from Stable Diffusion 3 Medium and train one model per dataset and scale using conditional flow matching on four NVIDIA A100 GPUs. We use AdamW with a global batch size of 16, learning rate `5e-5`, and weight decay `0.001`.

Set `max_steps=80000` in `run_train.sh` to match the paper. The script defaults to 85,000 steps and saves checkpoints every 20,000 steps.

```bash
bash run_train.sh
```

For the first run, pass `results/000-dsdit/checkpoints/0080000.pt` to `--checkpoint` at inference.

## Citation

```bibtex
@inproceedings{luo2026learning,
  title={Learning to Balance: Decoupled Siamese Diffusion Transformer for Reference-Based Remote Sensing Image Super-Resolution},
  author={Luo, Bin and Dong, Runmin and Luo, Zhaoyang and Zhang, Jinxiao and Zhao, Jiyao and Wei, Fan and Fu, Haohuan},
  booktitle={European Conference on Computer Vision},
  pages={263--281},
  year={2026},
  organization={Springer}
}
```
