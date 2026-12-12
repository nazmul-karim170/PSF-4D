<h1 align="center">PSF-4D: A Progressive Sampling Framework for View-Consistent 4D Editing</h1>

<p align="center">
  <a href="https://doi.org/10.1016/j.cag.2026.104645"><img src="https://img.shields.io/badge/Computers%20%26%20Graphics-2026-1f6feb.svg" alt="Computers & Graphics 2026"></a>
  <a href="https://arxiv.org/abs/2503.11044"><img src="https://img.shields.io/badge/arXiv-2503.11044-b31b1b.svg" alt="arXiv"></a>
  <a href="LICENSE.md"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License"></a>
</p>

<p align="center">
Hasan Iqbal*, Nazmul Karim*, Umar Khalid, Azib Farooq, Zichun Zhong, Chen Chen, Jing Hua<br>
<sub>* equal contribution · Wayne State University · University of Central Florida · Miami University</sub>
</p>

<p align="center">
  <a href="https://doi.org/10.1016/j.cag.2026.104645">Paper (Computers &amp; Graphics)</a> ·
  <a href="https://arxiv.org/abs/2503.11044">arXiv</a>
</p>

> The repository name is `SPF-4D`; the method is **PSF-4D** (Progressive Sampling Framework for 4D editing).

## TL;DR

PSF-4D edits a dynamic (4D) scene from a text instruction using only the diffusion process itself, with no optical-flow or GAN helpers. An instruction-guided image editor is inflated into a text-to-video (T2V) editor, and the noise it starts from is controlled:

* **Auto-regressive noise model (ANM):** noise is correlated across time windows (`e_i = g e_(i-1) + sqrt(1-g^2) n_i`), which gives temporally coherent edits.
* **Cross-view noise model (CNM):** each view's noise is a shared component plus a view-specific one, which gives coherent edits across cameras.
* **View-consistent refinement (VCR):** renderings of the edited 4D model are re-noised, denoised, and blended with the rendered latents (`z = w z~ + (1-w) z`). The blend weight `w` decays over the refinement iterations.
* **View-aware position encoding (VPE):** camera extrinsics are embedded by a 2-layer MLP and added to the time embedding.

The edited views are fused into a 4D Gaussian Splatting model ([4DGaussians](https://github.com/hustvl/4DGaussians)). On DyNeRF, HyperNeRF and DyCheck scenes, PSF-4D outperforms Instruct-4D-to-4D and IN2N + HexPlane (tables below).

## Method

<p align="center"><img src="docs/assets/psf4d_method.svg" width="95%" alt="PSF-4D method overview"></p>

Fig. 2 of the paper has the full framework figure. Where each component lives in the code:

| Paper component | Code |
|---|---|
| ANM, Eq. (2), and CNM, Eq. (3) | [`psf4d/noise.py`](psf4d/noise.py) |
| T2V editor `eps_theta(z_t, t, kappa, I, C_T)`: instruction-guided SD editor inflated following Tune-A-Video | [`psf4d/editor.py`](psf4d/editor.py), [`psf4d/models/`](psf4d/models) |
| VPE: 2-layer camera MLP added to the time embedding | [`psf4d/camera.py`](psf4d/camera.py), `camera_embedding` in [`psf4d/models/unet.py`](psf4d/models/unet.py) |
| Scene-specific adaptation, Eq. (5) | [`scripts/finetune_t2v.py`](scripts/finetune_t2v.py) |
| Initialisation step and view-consistent refinement, Eqs. (1) and (4) | [`scripts/edit_4d.py`](scripts/edit_4d.py) |
| 4D Gaussian model: reconstruction, rendering, update on edited views | [`third_party/4DGaussians`](https://github.com/hustvl/4DGaussians) (submodule), [`psf4d/gs4d.py`](psf4d/gs4d.py) |
| FVD / FID / CLIP-S / PSNR / SSIM / LPIPS | [`psf4d/metrics.py`](psf4d/metrics.py), [`scripts/evaluate.py`](scripts/evaluate.py) |

## Results (from the paper)

The tables below are the results reported in the paper (arXiv v3, 2503.11044v3).

**Table 1. Quantitative comparison across 100 dynamic scene edits.**

| Method | FVD ↓ | FID ↓ | CLIP-S ↑ | PSNR ↑ | SSIM ↑ |
|---|---|---|---|---|---|
| IN2N + HexPlane | 382.6 | 68.75 | 0.2985 | 17.28 | 0.652 |
| I4D-to-4D | 294.1 | 37.58 | 0.3045 | 19.74 | 0.697 |
| **PSF-4D (Ours)** | **215.3** | **25.39** | **0.3292** | **21.85** | **0.728** |

**Table 2. Ablation of the PSF-4D components on DyNeRF with 8 prompts.**

| Method | FVD ↓ | FID ↓ | CLIP-S ↑ | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|---|---|
| IN2N + HexPlane | 379.2 | 64.27 | 0.2971 | 16.71 | 0.649 | 0.374 |
| I4D-to-4D | 281.5 | 34.52 | 0.3068 | 19.92 | 0.706 | 0.419 |
| PSF-4D w/o VCR | 290.4 | 39.84 | 0.2941 | 17.36 | 0.673 | 0.397 |
| PSF-4D w/o CNM | 262.8 | 33.06 | 0.2994 | 19.84 | 0.692 | 0.418 |
| PSF-4D w/o ANM | 243.7 | 28.17 | 0.3078 | 20.96 | 0.714 | 0.427 |
| PSF-4D w/o VPE | 229.1 | 26.12 | 0.3104 | 21.15 | 0.718 | 0.430 |
| **PSF-4D** | **210.4** | **22.58** | **0.3241** | **22.17** | **0.726** | 0.436 |

Hyper-parameters reported in the paper (Sec. 4.3): γ = 0.65, λ = 0.7, and ω decays from 0.9 to 0.6 during refinement. The T2V model is tuned for about 3000 iterations per scene. 4DGS uses 10k coarse and 2k fine iterations, plus 10k iterations for editing.

## Installation

Tested on Ubuntu with an RTX A6000, the CUDA 12.8 toolkit (`nvcc`) and COLMAP 3.7 (a CPU build is enough).

```bash
git clone --recursive -b docs/refresh-2026 https://github.com/nazmul-karim170/SPF-4D.git
cd SPF-4D
# if cloned without --recursive:
git submodule update --init --recursive third_party/4DGaussians

conda create -y -n psf4d python=3.10
conda activate psf4d
pip install torch==2.1.2 torchvision==0.16.2 xformers==0.0.23.post1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# CUDA extensions of 4DGaussians (sm_86 = RTX A6000 / RTX 30xx)
export TORCH_CUDA_ARCH_LIST="8.6"
export NVCC_PREPEND_FLAGS="-include cfloat"   # simple-knn needs <cfloat> with recent nvcc
pip install --no-build-isolation third_party/4DGaussians/submodules/depth-diff-gaussian-rasterization
pip install --no-build-isolation third_party/4DGaussians/submodules/simple-knn
```

The editor starts from the [InstructPix2Pix](https://huggingface.co/timbrooks/instruct-pix2pix) weights, downloaded from the Hugging Face Hub on first use. Any diffusers-format instruction-guided Stable Diffusion editor (8-channel UNet) can be passed as `base_model`. The networks for FVD (I3D), FID (Inception) and CLIP-S (CLIP ViT-L/14) are also downloaded on first use.

## Data

DyNeRF / N3DV scenes come from [Neural 3D Video](https://github.com/facebookresearch/Neural_3D_Video) (`camXX.mp4` and `poses_bounds.npy` per scene). `scripts/prepare_dynerf.py` extracts the first `--num_frames` frames of every camera at 1352x1014 (`cam00` is the held-out view) and triangulates the initial point cloud with COLMAP from the known poses:

```bash
cd third_party/4DGaussians      # the script uses 4DGaussians' COLMAP helpers
python ../../scripts/prepare_dynerf.py --src /path/to/N3DV/cook_spinach --out ../../data/dynerf/cook_spinach --num_frames 60
cd ../..
```

```
data/dynerf/<scene>/
├── cam00.mp4 ... camXX.mp4
├── cam00/images/0000.png ...
├── poses_bounds.npy
└── points3D_downsample2.ply
```

## Usage

```bash
SCENE=cook_spinach
# 1) initial (unedited) 4D Gaussian model: 10k coarse + 2k fine iterations
bash scripts/reconstruct.sh data/dynerf/$SCENE runs/recon/$SCENE

# 2) scene-specific adaptation of the T2V editor (Eq. 5): ANM + CNM noise, camera encoder; once per scene
python scripts/finetune_t2v.py --scene_dir data/dynerf/$SCENE \
    --caption "a man cooking spinach in a kitchen" --out runs/t2v/$SCENE

# 3) progressive-sampling 4D editing: initialisation step + L view-consistent refinement steps
python scripts/edit_4d.py --scene_dir data/dynerf/$SCENE --recon runs/recon/$SCENE \
    --t2v runs/t2v/$SCENE --prompt "Turn him into silver statue" --out runs/edits/spinach_silver_full

# 4) metrics: edited views vs. renderings of the edited 4D model; CLIP-S against the edit description
python scripts/evaluate.py --run_dir runs/edits/spinach_silver_full \
    --target_text "a silver statue of a man cooking in a kitchen"
```

`scripts/edit_4d.py` writes preview videos of every stage (`renders_orig.mp4`, `targets_l*.mp4`, `renders_l*.mp4`, and the held-out camera `renders_test.mp4`) and the edited 4D Gaussian model (`model/point_cloud/iteration_*`, in 4DGaussians format). Hyper-parameters live in [`configs/edit.yaml`](configs/edit.yaml) and [`configs/finetune.yaml`](configs/finetune.yaml); any of them can be overridden with `key=value` arguments.

**Ablations.** `--variant {full, wo_anm, wo_cnm, wo_vcr, wo_vpe}` switches off one component. `wo_vpe` needs a T2V model adapted with `use_camera=false`.

**Benchmark.** [`configs/prompts/dynerf_eval.yaml`](configs/prompts/dynerf_eval.yaml) lists 8 DyNeRF edits. The whole suite (reconstruction, adaptation, editing, metrics, ablations) runs with:

```bash
python scripts/run_eval_suite.py --data data/dynerf --runs runs --variants full wo_anm wo_cnm wo_vpe
python scripts/collect_results.py --runs runs
```

Every step is skipped when its output already exists, so the suite can be resumed or split across GPUs (`--edits <id> ...`).

## Repository structure

```
psf4d/                    noise models, camera encoding, T2V editor, 4DGS wrapper, metrics
psf4d/models/             Tune-A-Video style 3D UNet with a camera-embedding input
psf4d/compat/             mmcv.Config shim (mmengine) for the 4DGaussians scripts
scripts/                  data preparation, reconstruction, adaptation, editing, evaluation
configs/                  editing / adaptation / 4DGS configs and evaluation prompts
third_party/4DGaussians/  4D Gaussian Splatting backbone (git submodule, hustvl/4DGaussians@843d5ac)
docs/assets/              method diagram
```

## Citation

```bibtex
@article{iqbal2026psf4d,
  title   = {PSF-4D: A Progressive Sampling Framework for View-Consistent 4D Editing},
  author  = {Iqbal, Hasan and Karim, Nazmul and Khalid, Umar and Farooq, Azib and Zhong, Zichun and Chen, Chen and Hua, Jing},
  journal = {Computers \& Graphics},
  year    = {2026},
  doi     = {10.1016/j.cag.2026.104645}
}
```

Please also cite the 4D Gaussian Splatting backbone:

```bibtex
@InProceedings{Wu_2024_CVPR,
  author    = {Wu, Guanjun and Yi, Taoran and Fang, Jiemin and Xie, Lingxi and Zhang, Xiaopeng and Wei, Wei and Liu, Wenyu and Tian, Qi and Wang, Xinggang},
  title     = {4D Gaussian Splatting for Real-Time Dynamic Scene Rendering},
  booktitle = {CVPR},
  year      = {2024},
  pages     = {20310-20320}
}
```

## Acknowledgements

The 4D backbone is [4DGaussians](https://github.com/hustvl/4DGaussians), which builds on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), [K-Planes](https://github.com/Giodiro/kplanes_nerfstudio), [HexPlane](https://github.com/Caoang327/HexPlane), [TiNeuVox](https://github.com/hustvl/TiNeuVox) and [depth-diff-gaussian-rasterization](https://github.com/ingra14m/depth-diff-gaussian-rasterization). The video model in `psf4d/models` is adapted from [Tune-A-Video](https://github.com/showlab/Tune-A-Video) (Apache-2.0). The editor uses [InstructPix2Pix](https://github.com/timothybrooks/instruct-pix2pix) / [Stable Diffusion](https://github.com/Stability-AI/stablediffusion) weights through [diffusers](https://github.com/huggingface/diffusers). FVD uses the I3D TorchScript model released with [StyleGAN-V](https://github.com/universome/stylegan-v). We thank the authors of these projects.

## License

This repository is released under the Apache License 2.0 ([`LICENSE.md`](LICENSE.md)), inherited from 4DGaussians. The 4DGaussians submodule and its submodules (`depth-diff-gaussian-rasterization`, `simple-knn`) keep their own licences. Model weights downloaded at run time are under their respective licences.
