# PSF-4D

**Edit a moving scene with a text prompt, then render the edited scene from different cameras.**

[Watch the interactive comparisons](https://nazmul-karim170.github.io/PSF-4D/) · [Run PSF-4D locally](#run-psf-4d) · [Computers & Graphics article](https://www.sciencedirect.com/science/article/abs/pii/S0097849326001160)

[![Two views of the same Coffee Martini frame, showing the original render, diffusion targets, the first Gaussian fit, and the refined 4D render](docs/assets/martini-edit-stages.webp)](https://nazmul-karim170.github.io/PSF-4D/)

*“Turn him into bronze statue.” Both rows show frame 24 from the same run. The last column comes from rendering one edited 4D Gaussian scene. [Watch the synchronized camera views](https://nazmul-karim170.github.io/PSF-4D/) or [play the held-out camera render](https://nazmul-karim170.github.io/PSF-4D/media/martini-held-out.mp4).*

## Try an example

The [browser showcase](https://nazmul-karim170.github.io/PSF-4D/) plays pre-rendered comparisons from four cameras per scene. To generate a new edit, use the CLI or [local GPU playground](#local-gpu-playground).

| Scene | Instruction | Run preset |
| --- | --- | --- |
| Coffee Martini | Turn him into bronze statue | Full |
| Cut Roasted Beef | Give his clothes blue color | Full |
| Flame Steak | Turn him into Van Gogh's Painting | Full |
| Cook Spinach | Turn him into silver statue | Camera embedding disabled |

## Run PSF-4D

The following commands reconstruct and edit the Coffee Martini scene from scratch. Run them from the repository root in the same shell. A scene reconstruction can be reused across prompts.

| Requirement | Used for |
| --- | --- |
| Linux, Python 3.10, NVIDIA CUDA GPU | Gaussian fitting, image diffusion, and optional scene adaptation |
| PyTorch 2.1.2 + CUDA 12.1, matching CUDA toolkit with `nvcc`, C++ compiler | Building and running the 4DGaussians CUDA extensions |
| COLMAP, `curl`, `unzip`, Git | Downloading and preparing the camera data |
| InstructPix2Pix weights and N3DV Coffee Martini scene | Pretrained editor and synchronized input cameras |
| Disk space for extracted frames and intermediate tensors | The full Coffee Martini edit alone wrote about 3 GB before counting the input data, weights, and reconstruction |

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

### 2. Download the base model and scene

The first command downloads the required files from [InstructPix2Pix](https://huggingface.co/timbrooks/instruct-pix2pix) into the Hugging Face cache. Both the CLI and local playground can reuse that cache.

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

mkdir -p data/downloads data/raw/n3dv
curl -fL --retry 3 -o data/downloads/coffee_martini.zip \
  https://github.com/facebookresearch/Neural_3D_Video/releases/download/v1.0/coffee_martini.zip
unzip -nq data/downloads/coffee_martini.zip -d data/raw/n3dv
```

The [official N3DV release](https://github.com/facebookresearch/Neural_3D_Video/releases/tag/v1.0) provides the 1.19 GB archive under CC BY-NC 4.0. For an existing copy, use the folder containing `cam00.mp4`, the other camera MP4s, and `poses_bounds.npy` as `RAW_SCENE`.

### 3. Prepare and reconstruct the scene

```bash
ROOT="$(pwd -P)"
POSES="$(find "$ROOT/data/raw/n3dv" -name poses_bounds.npy -print -quit)"
RAW_SCENE="$(dirname "$POSES")"

(
  cd third_party/4DGaussians
  python "$ROOT/scripts/prepare_dynerf.py" \
    --src "$RAW_SCENE" --out "$ROOT/data/dynerf/coffee_martini" --num_frames 60
)
bash scripts/reconstruct.sh data/dynerf/coffee_martini runs/recon/coffee_martini
```

Preparation extracts the first 60 synchronized frames from each source video and triangulates starting points with COLMAP. Reconstruction fits a dynamic Gaussian model to the original scene. The edit reserves camera 00 for a held-out render.

### 4. Generate the edit

Start with a single edit-and-fit pass. This updates the 4D scene and skips camera adaptation and iterative refinement.

```bash
python scripts/edit_4d.py \
  --scene_dir data/dynerf/coffee_martini \
  --recon runs/recon/coffee_martini --t2v none --variant wo_vcr \
  --prompt "Turn him into bronze statue" --out runs/edits/martini-first-pass use_camera=false
```

<details>
<summary>Run the full preset used for the Coffee Martini figure</summary>

Fit the camera conditioning once for the scene, then reuse the resulting checkpoint with new instructions.

```bash
python scripts/finetune_t2v.py \
  --scene_dir data/dynerf/coffee_martini \
  --caption "a man making a martini at a bar counter" --out runs/t2v/coffee_martini

python scripts/edit_4d.py \
  --scene_dir data/dynerf/coffee_martini \
  --recon runs/recon/coffee_martini --t2v runs/t2v/coffee_martini --variant full \
  --prompt "Turn him into bronze statue" --out runs/edits/martini-full
```

This release defaults to InstructPix2Pix and fits the camera encoder during scene adaptation. The full preset uses 3,000 adaptation steps, then fits the initial edit and runs three rounds of view-consistent refinement. The recorded Coffee Martini edit took about 32 minutes on one RTX A6000 after reconstruction and adaptation. See [edit settings](configs/edit.yaml), [adaptation settings](configs/finetune.yaml), and [evaluation prompts](configs/prompts/dynerf_eval.yaml).

</details>

### Read the outputs

| File in the run directory | What it contains |
| --- | --- |
| `renders_orig.mp4` | Synchronized camera strip rendered from the original scene |
| `targets_l0.mp4`, `targets_l1.mp4`, … | Diffusion proposals used as supervision at each stage |
| `renders_l0.mp4`, `renders_l1.mp4`, … | Camera strips rendered from successive fits of the edited 4D model. Open the highest numbered file for the final fit. |
| `renders_test.mp4` | Final scene rendered from held-out camera 00 for N3DV |
| `model/point_cloud/iteration_*/` | Edited Gaussian points and deformation files. Keep this directory intact for rendering. |
| `edit_config.yaml`, `edit_log.json` | Resolved settings, prompt, preset, and elapsed times |

### Local GPU playground

Prepare the scene and camera checkpoint using the full-preset steps above. Launch the browser interface from an isolated environment while keeping PSF-4D in its own Python environment.

```bash
PSF_PYTHON="$(command -v python)"
python -m venv .playground-env
.playground-env/bin/python -m pip install -r requirements-playground.txt
.playground-env/bin/python playground.py --backend-python "$PSF_PYTHON" \
  --scene-dir data/dynerf/coffee_martini --recon runs/recon/coffee_martini \
  --t2v runs/t2v/coffee_martini
```

Open [localhost:7860](http://127.0.0.1:7860). Choose a prompt or type your own. The browser shows the before-and-after camera strips when the job finishes. The edited model and job log are saved under `runs/playground/`.

## How the edit becomes a 4D scene

| Step | What the implementation does |
| --- | --- |
| Render the source | Render the unedited Gaussians at the same times from the scene's training cameras. [`gs4d.py`](psf4d/gs4d.py) |
| Propose edits that agree | The auto-regressive noise model (ANM) correlates the noise of consecutive frame windows. The cross-view noise model (CNM) shares part of the noise across cameras. The editor can also use a learned camera embedding. These signals help the same appearance edit carry across time and views. [`noise.py`](psf4d/noise.py) · [`editor.py`](psf4d/editor.py) |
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
