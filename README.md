<h1 align="center">DS-DiT</h1>

<p align="center">
  <strong>Learning to Balance: Decoupled Siamese Diffusion Transformer<br>for Reference-Based Remote Sensing Image Super-Resolution</strong>
</p>

<p align="center">
  Bin Luo, Runmin Dong<sup>*</sup>, Zhaoyang Luo, Jinxiao Zhang, Jiyao Zhao, Fan Wei, Haohuan Fu<sup>*</sup><br>
  <sup>*</sup> Corresponding authors
</p>

<p align="center">
  <a href="https://doi.org/10.1007/978-3-032-37029-7_16"><strong>ECCV 2026</strong></a> ·
  <a href="https://arxiv.org/abs/2605.17980">arXiv</a> ·
  <a href="https://arxiv.org/pdf/2605.17980">PDF</a> ·
  <a href="https://drive.google.com/drive/folders/1UG8jui9aAAeRkcwcxj5CEwT1ijNq9qgJ?usp=drive_link">SECOND 8× checkpoint &amp; data</a><br>
  <a href="#method">Method</a> ·
  <a href="#results">Results</a> ·
  <a href="#getting-started">Getting started</a> ·
  <a href="#inference">Inference</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#training">Training</a> ·
  <a href="#citation">Citation</a>
</p>

This repository contains the official PyTorch implementation of **DS-DiT** for reference-based remote sensing image super-resolution at **8×, 10×, and 16×**.

A high-resolution reference image can reveal the shape of a roof or the markings on a road. When the scene changes between acquisitions, the same reference can also introduce buildings where the target image shows open ground. DS-DiT learns how much to rely on the reference in each patch while preserving the structure of the low-resolution observation. It requires no change detection mask.

![Comparisons on SECOND and FUSU. Each row shows the target, the reference, and enlarged crops from the low-resolution input and seven super-resolution methods.](assets/comparison.jpg)

**Visual comparison.** Rows (a–b) show SECOND at 8× and 16×, and rows (c–d) show FUSU at the same scales. Each red box marks the area enlarged on the right. DS-DiT is the bottom-right crop in each row.

In **(b)**, the reference helps recover the outline of a courtyard at 16×. In **(c)**, the road still aligns across dates, but the vegetation has changed. DS-DiT recovers the road markings while preserving the sparser vegetation of the target.

## Method

DS-DiT takes a low-resolution image (LR) and a high-resolution reference (Ref) of the same area captured at a different time. We initialize the transformer from Stable Diffusion 3 Medium and train it with conditional flow matching.

- **[Decoupled siamese attention](models/dsdit_sr.py).** The noisy latent shares one set of query, key, and value projections across two attention paths. LR and Ref each attend jointly with the latent, so their tokens do not compete in a single attention softmax.
- **Patch-Level Weighting (PLW).** A small network predicts two weights per patch. It uses them to blend LR structure and Ref texture before adding the fused features to the denoising stream.
- **[Inference-time autoguidance](infer_sr.py).** At each sampling step, the same model predicts velocity twice, once with full reference attention and once with its direct contribution disabled. The difference guides reconstruction without extra training or a second model.

![DS-DiT architecture. A frozen VAE encodes LR and Ref. Each transformer block combines two attention paths and a patch-level weighting module.](assets/architecture.png)

## Results

DS-DiT achieved the lowest LPIPS, FID, and DISTS among the methods compared in the paper across all seven settings. On **Real-RefRSSRD 10×**, it also achieved the highest CLIPIQA and MUSIQ.

| Dataset | Scale | LPIPS ↓ | FID ↓ | DISTS ↓ | CLIPIQA ↑ | MUSIQ ↑ |
|:---|:---:|---:|---:|---:|---:|---:|
| SECOND | 8× | 0.2174 | 15.87 | 0.1090 | 0.4698 | 49.04 |
| SECOND | 16× | 0.2905 | 21.58 | 0.1334 | 0.4875 | 48.65 |
| FUSU | 8× | 0.1741 | 13.01 | 0.1054 | 0.5306 | 52.84 |
| FUSU | 16× | 0.2301 | 19.52 | 0.1309 | 0.5339 | 53.21 |
| CNAM-CD | 8× | 0.2101 | 35.76 | 0.1109 | 0.4446 | 44.08 |
| CNAM-CD | 16× | 0.2789 | 45.79 | 0.1361 | 0.4325 | 43.35 |
| Real-RefRSSRD | 10× | 0.3261 | 31.56 | 0.1809 | 0.6456 | 57.09 |

We used bicubic downsampling for SECOND, FUSU, and CNAM-CD. Real-RefRSSRD pairs 10 m Sentinel-2 imagery with 1 m NAIP imagery. See [Evaluation](#evaluation) for the tools and commands used to compute the five metrics.

## Getting started

### Environment

Use a CUDA GPU with BF16 support and a CUDA-enabled build of PyTorch 2.x with matching torchvision. Install the project dependencies from [`requirements..txt`](requirements..txt).

```bash
git clone https://github.com/B1nary-L/DS-DiT.git
cd DS-DiT
python -m pip install -r requirements..txt
```

### Downloads

The [Google Drive folder](https://drive.google.com/drive/folders/1UG8jui9aAAeRkcwcxj5CEwT1ijNq9qgJ?usp=drive_link) contains the SECOND dataset and **one DS-DiT checkpoint, trained on SECOND at 8×**. For other datasets or scales, follow the [training instructions](#training) to train a separate model.

1. Download [`0080000.pt`](https://drive.google.com/drive/folders/1Ye3tzVuvA-W-zZWCWqJY7GWVNkw-N5fQ) (6.04 GB) from `checkpoint/secondx8/` and save it as `preset/checkpoints/0080000.pt`.
2. Download [`SECOND.tar`](https://drive.google.com/drive/folders/1YonjLo6MMFJ9yM2a2iE3MPR1pMh-WKUW) (5.12 GB) from `dataset/`. Extract the archive and arrange the images as shown below.
3. Download the Stable Diffusion 3 Medium weights (`sd3_medium.safetensors`) from [Hugging Face](https://huggingface.co/stabilityai/stable-diffusion-3-medium) or [ModelScope](https://www.modelscope.cn/models/AI-ModelScope/stable-diffusion-3-medium). Place the file in `preset/models/stable-diffusion-3-medium/`. Inference uses the VAE. Training also uses the transformer weights.

### Prepare the data

For **inference**, prepare the two weight files and the test LR and Ref pairs. For **evaluation**, add the corresponding HR targets. The `train/` folders are only needed for training. The example below uses SECOND at 8×.

```text
preset/
├── checkpoints/0080000.pt
├── models/stable-diffusion-3-medium/sd3_medium.safetensors
└── datasets/SECOND/
    ├── train/
    │   ├── HR/0001.png
    │   ├── LR_x8/0001.png
    │   └── Ref/0001.png
    └── test/
        ├── HR/0002.png
        ├── LR_x8/0002.png
        └── Ref/0002.png
```

- **Pair images of the same area.** LR is the low-resolution observation, Ref is a high-resolution image from a different date, and HR is the ground truth at the LR acquisition date.
- **Match filenames across folders.** The [training dataset](dataset_sr.py) selects triplets by exact filename. Inference checks that LR and Ref counts match and pairs the two sorted lists by position. Use identical filenames to keep each pair aligned.
- **Upsample LR before loading.** Use bicubic interpolation to bring LR to the target size. For SECOND at 8×, downsample the 512 × 512 target to 64 × 64 and upsample it back to 512 × 512. The loaders do not resize images.
- Use **512 × 512** inputs for SECOND, FUSU, and CNAM-CD, and **480 × 480** for Real-RefRSSRD.

## Inference

**Single GPU.** Run [`infer_sr.py`](infer_sr.py) with the released SECOND 8× checkpoint. This command uses the paper's sampling settings and writes PNG files to `preset/output/`.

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

We used 40 [Euler](models/samplers.py) steps with `--guidance 1.2` for SECOND and `--guidance 1.1` for the other datasets. Omit `--autog` to disable autoguidance.

**Four GPUs.** [`run_infer.sh`](run_infer.sh) uses the same input paths. Set `autog=1` in the script for the paper's SECOND settings. With `guidance=1.2` the script saves results in `preset/output_w1.2/`. Its default `autog=0` writes to `preset/output/`.

```bash
bash run_infer.sh
```

## Evaluation

We use [pytorch-fid](https://github.com/mseitzer/pytorch-fid) for **FID** and [IQA-PyTorch](https://github.com/chaofengc/IQA-PyTorch) (`pyiqa`) for **LPIPS, DISTS, CLIPIQA, and MUSIQ**. Install the evaluation tools separately.

```bash
python -m pip install pytorch-fid pyiqa
```

The example below evaluates the single-GPU output on the SECOND test split. Use one reconstruction per test image and check that the filenames match the HR targets. For the four-GPU run with autoguidance, set `SR=preset/output_w1.2`.

```bash
SR=preset/output
HR=preset/datasets/SECOND/test/HR

# FID compares the two image distributions.
python -m pytorch_fid "$SR" "$HR" --device cuda:0

# Full-reference metrics compare each reconstruction with its HR target.
pyiqa lpips dists -t "$SR" -r "$HR" --device cuda

# No-reference metrics use only the reconstructed images.
pyiqa clipiqa musiq -t "$SR" --device cuda
```

For LPIPS and DISTS, `-r` points to **HR ground truth from the target date**. The `Ref/` folder contains images from a different date and serves as input to DS-DiT. Report one FID for the full test set and the mean per-image score for each of the other four metrics.

## Training

We trained a separate model for each dataset and scale on four NVIDIA A100 GPUs. [`run_train.sh`](run_train.sh) launches [`train_sr.py`](train_sr.py) with AdamW, a global batch size of 16, a learning rate of `5e-5`, and weight decay of `0.001`.

For SECOND 8×, use the directory layout above and set `max_steps=80000` in `run_train.sh` to match the paper. The script defaults to 85,000 steps and saves a checkpoint every 20,000 steps.

```bash
bash run_train.sh
```

With an empty `results/` directory, the 80,000-step checkpoint is `results/000-dsdit/checkpoints/0080000.pt`. Pass that path to `--checkpoint` in the [inference command](#inference) to evaluate your own model.

## Citation

```bibtex
@inproceedings{luo2026learning,
  title     = {Learning to Balance: Decoupled Siamese Diffusion Transformer for Reference-Based Remote Sensing Image Super-Resolution},
  author    = {Luo, Bin and Dong, Runmin and Luo, Zhaoyang and Zhang, Jinxiao and Zhao, Jiyao and Wei, Fan and Fu, Haohuan},
  booktitle = {Computer Vision -- ECCV 2026},
  series    = {Lecture Notes in Computer Science},
  volume    = {17074},
  pages     = {263--281},
  year      = {2026},
  doi       = {10.1007/978-3-032-37029-7_16}
}
```
