# PSF-4D

**Edit a moving scene with Qwen-Image 2.1, then render the edited scene from different cameras.**

[Watch the interactive comparisons](https://nazmul-karim170.github.io/PSF-4D/) · [Industry applications](#industry-applications) · [Run PSF-4D locally](#run-psf-4d) · [Computers & Graphics article](https://www.sciencedirect.com/science/article/abs/pii/S0097849326001160)

[![Initial and final Qwen edit targets at Coffee Martini frame 20, shown from cameras 01 and 13](docs/assets/martini-edit-stages.webp)](https://nazmul-karim170.github.io/PSF-4D/)

*“Turn the man into a polished bronze statue.” The two columns show the initial and final Qwen targets at source frame 20. These images supervise the Gaussian fits. [See the refinement audit](#refinement-audit). [Watch the synchronized camera views](https://nazmul-karim170.github.io/PSF-4D/) or [play the held-out camera render](https://nazmul-karim170.github.io/PSF-4D/media/martini-held-out.mp4?rev=qwen21).*

## Try an example

The [browser showcase](https://nazmul-karim170.github.io/PSF-4D/) plays pre-rendered Qwen-Image 2.1 comparisons from four cameras per scene. [Watch the roast beef comparison video](https://nazmul-karim170.github.io/PSF-4D/media/comparison.mp4?rev=qwen21). Generate a new edit with the CLI or the [local GPU playground](#local-gpu-playground).

| Scene | Edit |
| --- | --- |
| Coffee Martini | Polished bronze statue |
| Cut Roasted Beef | Royal-blue shirt |
| Flame Steak | Van Gogh-style oil painting |
| Cook Spinach | Shiny silver statue |

## Refinement audit

Each cell shows the **first Gaussian fit → refined Gaussian fit** on the four Qwen showcase scenes. PSNR, SSIM, and AlexNet LPIPS use the same initial Qwen targets as the reference for both fits, with four cameras and four sampled times per scene. Held-out CLIP is the mean ViT-L/14 cosine similarity to an edit caption over 12 frames from camera 00.

| Scene | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | Held-out CLIP ↑ |
| --- | ---: | ---: | ---: | ---: |
| Coffee Martini | 26.90 → 25.38 | 0.914 → 0.872 | 0.064 → 0.111 | 0.2665 → 0.2754 |
| Cut Roasted Beef | 28.50 → 27.25 | 0.924 → 0.897 | 0.045 → 0.074 | 0.2584 → 0.2657 |
| Flame Steak | 28.18 → 24.20 | 0.859 → 0.686 | 0.098 → 0.214 | 0.2748 → 0.2478 |
| Cook Spinach | 27.71 → 25.39 | 0.912 → 0.859 | 0.067 → 0.116 | 0.2780 → 0.2850 |
| **Mean** | **27.82 → 25.56** | **0.902 → 0.829** | **0.069 → 0.129** | **0.2694 → 0.2685** |

Refinement reduced fidelity to the initial targets in all four scenes. The final targets themselves had 13–37% weaker average luminance gradients, consistent with the softer details in the comparison figure. Held-out text alignment improved on the three localized edits and dropped on Flame Steak, the stylization example.

Against the **updated** Qwen targets, mean PSNR rose from 27.90 to 31.09 dB. That measures how closely the refined scene matches its new supervision. For a repeat comparison, run the Qwen preset with `save_stage0=true` to retain the uncompressed first-fit renders and initial targets.

## Industry applications

PSF-4D gives a team one edited moving scene it can render from multiple cameras. The demos below illustrate workflows that start with a synchronized multiview capture.

| Workflow | What a team could try | Demo |
| --- | --- | --- |
| VFX and virtual production | Review a wardrobe color change across camera angles during look development. | [Blue-shirt comparison](https://nazmul-karim170.github.io/PSF-4D/media/comparison.mp4?rev=qwen21) |
| Immersive exhibits and XR | Restyle a captured performance and render the new look from viewpoints chosen for the experience. | [Painterly kitchen render](https://nazmul-karim170.github.io/PSF-4D/media/flame-1-after.mp4?rev=qwen21) |
| Digital human look development | Preview a surface treatment on a moving performer and inspect it from a camera held out of the edit fit. | [Bronze treatment from the held-out camera](https://nazmul-karim170.github.io/PSF-4D/media/martini-held-out.mp4?rev=qwen21) |
| Computer vision evaluation | Compare model predictions on original and edited renders at matched camera poses and times to test sensitivity to appearance changes. | [Original](https://nazmul-karim170.github.io/PSF-4D/media/spinach-1-before.mp4?rev=qwen21) · [Silver treatment](https://nazmul-karim170.github.io/PSF-4D/media/spinach-1-after.mp4?rev=qwen21) |

The showcase uses Qwen-Image 2.1, which requires a separate license for commercial use. The sample footage is available under CC BY-NC 4.0. [Qwen license](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) · [N3DV dataset terms](https://github.com/facebookresearch/Neural_3D_Video/blob/main/LICENSE)

## Run PSF-4D

The following commands reconstruct and edit the Coffee Martini scene from scratch. Run them from the repository root in the same shell. A scene reconstruction can be reused across prompts.

| Requirement | Used for |
| --- | --- |
| Linux, Python 3.10, NVIDIA CUDA GPU | Scene preparation, Gaussian fitting and the main PSF-4D runner |
| PyTorch 2.1.2 + CUDA 12.1, matching CUDA toolkit with `nvcc`, C++ compiler | Building and running the 4DGaussians CUDA extensions |
| COLMAP, `curl`, `unzip`, Git | Downloading and preparing the camera data |
| Separate Python 3.11 or 3.12 environment, PyTorch 2.8 and Qwen-Image 2.1 weights | Frozen editor. The weights take about 33 GB of disk space. |
| N3DV Coffee Martini scene | Synchronized input cameras |
| Disk space for extracted frames and intermediate tensors | Scene preparation stores extracted frames and the editor exports video, tensors and an edited model |

### 1. Install the environment

Install the system packages below on Ubuntu and make your CUDA toolkit available on `PATH`. The CUDA toolkit supplies `nvcc`, which the PyTorch wheel alone does not include.

```bash
sudo apt-get update
sudo apt-get install -y build-essential colmap curl git unzip

git clone --recurse-submodules https://github.com/nazmul-karim170/PSF-4D.git
cd PSF-4D
conda create -y -n psf4d python=3.10 pip
conda activate psf4d

nvcc --version
python -m pip install torch==2.1.2 torchvision==0.16.2 xformers==0.0.23.post1 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt

# The source build below targets the RTX A6000. Change 8.6 for another GPU architecture.
export TORCH_CUDA_ARCH_LIST=8.6
export NVCC_PREPEND_FLAGS="-include cfloat"
python -m pip install --no-build-isolation \
  ./third_party/4DGaussians/submodules/depth-diff-gaussian-rasterization \
  ./third_party/4DGaussians/submodules/simple-knn

python -c "import torch, diff_gaussian_rasterization, simple_knn._C; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
```

For an existing clone, fetch the pinned renderer and its dependencies with `git submodule update --init --recursive`.

### 2. Install the Qwen editor and download its weights

Create the editor environment separately from the Gaussian renderer. The example uses CUDA 12.8 wheels for Qwen. The editor offloads idle components to CPU memory. [Qwen's model license](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) limits use to non-commercial research and evaluation.

```bash
python3.12 -m venv .qwen-env
.qwen-env/bin/python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
.qwen-env/bin/python -m pip install -r requirements-qwen21.txt

.qwen-env/bin/python - <<'PYCODE'
from huggingface_hub import snapshot_download

print(snapshot_download(
    "Qwen/Qwen-Image-2.1",
    revision="d26bb61231c349cf6b7896fa83353113880e1ba3",
    local_dir="weights/qwen-image-2.1",
    allow_patterns=[
        "model_index.json", "LICENSE*", "processor/*", "scheduler/*",
        "text_encoder/*", "transformer/*", "vae/*",
    ],
    max_workers=6,
))
PYCODE
```

### 3. Download the scene

```bash
mkdir -p data/downloads data/raw/n3dv
curl -fL --retry 3 -o data/downloads/coffee_martini.zip \
  https://github.com/facebookresearch/Neural_3D_Video/releases/download/v1.0/coffee_martini.zip
unzip -nq data/downloads/coffee_martini.zip -d data/raw/n3dv
```

The [official N3DV release](https://github.com/facebookresearch/Neural_3D_Video/releases/tag/v1.0) provides the 1.19 GB archive under CC BY-NC 4.0. For an existing copy, use the folder containing `cam00.mp4`, the other camera MP4s, and `poses_bounds.npy` as `RAW_SCENE`.

### 4. Prepare and reconstruct the scene

```bash
ROOT="$(pwd -P)"
RAW_SCENE="$ROOT/data/raw/n3dv/coffee_martini"

(
  cd third_party/4DGaussians
  python "$ROOT/scripts/prepare_dynerf.py" \
    --src "$RAW_SCENE" --out "$ROOT/data/dynerf/coffee_martini" --num_frames 60
)
bash scripts/reconstruct.sh data/dynerf/coffee_martini runs/recon/coffee_martini
```

Preparation extracts the first 60 synchronized frames from each source video and triangulates starting points with COLMAP. Reconstruction fits a dynamic Gaussian model to the original scene. The edit reserves camera 00 for a held-out render.

### 5. Generate a 4D edit with Qwen

Run from the repository root in the `psf4d` environment. The showcase preset uses 16 denoising steps for the initial pass, four synchronized training cameras and four source times. Qwen produces supervision at those cameras and times. PSF-4D fits the original dynamic Gaussians to those targets, renders them again, and repeats the fit after one refinement pass. It renders all source times and saves the edited scene. The Qwen model stays frozen.

```bash
python scripts/edit_4d.py --config configs/edit_qwen21.yaml \
  --scene_dir data/dynerf/coffee_martini \
  --recon runs/recon/coffee_martini --t2v none \
  --prompt "Turn the man into a polished bronze statue. Preserve his pose, clothes shape, the countertop and the kitchen." \
  --out runs/edits/martini-qwen21 \
  backbone_python="$PWD/.qwen-env/bin/python" backbone_model="$PWD/weights/qwen-image-2.1"
```

Repeat the same command and output path after an interrupted run to reuse completed Qwen targets. Set `target_views` and `target_frames` to increase supervision, or use `null` to use every training view or frame. More targets increase runtime. Use `--variant wo_vcr` to skip refinement. The Qwen preset uses the progressive noise sampler in Qwen's flow-matching latent space and blends refinement targets in RGB. Use `backbone_device=cpu` to run Qwen itself in host memory. Gaussian fitting and rendering still require CUDA. Set `backbone_offload=false` to keep Qwen resident on a GPU with enough free memory.

<details>
<summary>Run the original InstructPix2Pix configuration</summary>

Install the original base weights in the `psf4d` environment, fit camera conditioning once for the scene, then run the full original configuration.

```bash
python - <<'PY'
from huggingface_hub import snapshot_download

print(snapshot_download(
    "timbrooks/instruct-pix2pix",
    allow_patterns=[
        "model_index.json", "scheduler/*", "tokenizer/*",
        "text_encoder/config.json", "text_encoder/model.safetensors",
        "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
        "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
    ],
))
PY

python scripts/finetune_t2v.py \
  --scene_dir data/dynerf/coffee_martini \
  --caption "a man making a martini at a bar counter" --out runs/t2v/coffee_martini

python scripts/edit_4d.py --config configs/edit.yaml \
  --scene_dir data/dynerf/coffee_martini \
  --recon runs/recon/coffee_martini --t2v runs/t2v/coffee_martini \
  --prompt "Turn him into bronze statue" --out runs/edits/martini-ip2p
```

This repository configuration fits a camera encoder and runs three rounds of view-consistent refinement. See [edit settings](configs/edit.yaml), [adaptation settings](configs/finetune.yaml), and [evaluation prompts](configs/prompts/dynerf_eval.yaml).

</details>

### Read the outputs

| File in the run directory | What it contains |
| --- | --- |
| `renders_orig.mp4` | Synchronized camera strip rendered from the original scene |
| `targets_l0.mp4`, `targets_l1.mp4`, … | Diffusion proposals used as supervision at each stage. The Qwen preset shows sampled times. |
| `renders_l0.mp4`, `renders_l1.mp4`, … | Camera strips rendered from successive fits of the edited 4D model. Open the highest numbered file for the final fit. |
| `renders_test.mp4` | Final scene rendered from held-out camera 00 for N3DV |
| `model/point_cloud/iteration_*/` | Edited Gaussian points and deformation files. Keep this directory intact for rendering. |
| `edit_config.yaml`, `edit_log.json` | Resolved settings, prompt, sampled training cameras and source times, and elapsed times |

### Local GPU playground

Prepare the scene and Qwen environment using the steps above. Launch the browser interface from an isolated environment and point it at both Python executables.

```bash
PSF_PYTHON="$(command -v python)"
python -m venv .playground-env
.playground-env/bin/python -m pip install -r requirements-playground.txt
.playground-env/bin/python playground.py --backend-python "$PSF_PYTHON" \
  --scene-dir data/dynerf/coffee_martini --recon runs/recon/coffee_martini \
  --qwen-python "$PWD/.qwen-env/bin/python" --qwen-model "$PWD/weights/qwen-image-2.1"
```

Open [localhost:7860](http://127.0.0.1:7860). Choose a prompt or type your own. The browser shows the before-and-after camera strips when the job finishes. The edited model and job log are saved under `runs/playground/`.

## How the edit becomes a 4D scene

| Step | What the implementation does |
| --- | --- |
| Render the source | Render the unedited Gaussians at the same times from the scene's training cameras. [`gs4d.py`](psf4d/gs4d.py) |
| Propose edits that agree | The auto-regressive noise model (ANM) correlates noise across consecutive frame windows. The cross-view noise model (CNM) shares part of the noise across cameras. The InstructPix2Pix configuration can also use a learned camera embedding. These signals help the same appearance edit carry across time and views. [`noise.py`](psf4d/noise.py) · [Qwen adapter](psf4d/backbones/qwen21.py) |
| Write the edit into Gaussians | Fit one dynamic Gaussian model to all the edited targets, then render it to see how the edit looks from each camera. [`gs4d.py`](psf4d/gs4d.py) |
| Refine from the new renders | Use renders from the latest fit as the starting point for the next set of diffusion targets. Fit again, then save the final model and render the held-out camera. [`edit_4d.py`](scripts/edit_4d.py) |

## Citation

Hasan Iqbal, Nazmul Karim, Azib Farooq, Umar Khalid, Chen Chen, Zichun Zhang, and Jing Hua. [PSF-4D: A progressive sampling framework for view-consistent 4D editing](https://www.sciencedirect.com/science/article/abs/pii/S0097849326001160). *Computers & Graphics*, 138, 104645, 2026.

```bibtex
@article{iqbal2026psf4d,
  title   = {PSF-4D: A progressive sampling framework for view-consistent 4D editing},
  author  = {Iqbal, Hasan and Karim, Nazmul and Farooq, Azib and Khalid, Umar and Chen, Chen and Zhang, Zichun and Hua, Jing},
  journal = {Computers \& Graphics},
  volume  = {138},
  pages   = {104645},
  year    = {2026},
  doi     = {10.1016/j.cag.2026.104645}
}
```

The repository uses the [Apache-2.0 license](LICENSE.md). Model weights, datasets, and upstream dependencies have their own terms.
