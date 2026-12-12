<h1 align="center">PSF-4D</h1>
<p align="center">A progressive sampling framework for view-consistent 4D editing</p>
<p align="center">
  <a href="https://nazmul-karim170.github.io/PSF-4D/">Open the playground</a> ·
  <a href="https://www.sciencedirect.com/science/article/abs/pii/S0097849326001160">Computers &amp; Graphics</a> ·
  <a href="#generate-an-edit">Generate an edit</a>
</p>

[![Animated comparison of a roast-beef scene before and after changing the subject's clothes to blue](docs/media/comparison.gif)](https://nazmul-karim170.github.io/PSF-4D/)

*Original on the left. PSF-4D edit on the right. [Watch the MP4](https://nazmul-karim170.github.io/PSF-4D/media/comparison.mp4).*

PSF-4D edits a dynamic Gaussian scene from a text instruction. Its noise
sampling correlates frames over time and across cameras. The edited videos
supervise an updated 4D Gaussian scene that can be viewed from different
cameras. Iterative refinement uses renders from the updated scene to improve
cross-view agreement.

## Try the examples

The [browser playground](https://nazmul-karim170.github.io/PSF-4D/) has four
recorded N3DV scenes, four prompt presets, and four synchronized camera
views per example. Select a scene and camera, then play or scrub both versions
together. The clips are compressed previews of local reruns produced by this
repository. Each example identifies its run variant.

| Scene | Edit |
| --- | --- |
| Cutting roast beef | Give his clothes blue color |
| Mixing a martini | Turn him into bronze statue |
| Flaming steak | Turn him into Van Gogh's Painting |
| Cooking spinach | Turn him into silver statue |

## Generate an edit

### Install the method

The CUDA rasterizers require a CUDA compiler and a toolkit compatible with
your PyTorch build. The commands below use Python 3.10 and PyTorch 2.1.2
with CUDA 12.1 wheels on Linux. Install COLMAP if preparing an N3DV scene.

```bash
git clone --recursive https://github.com/nazmul-karim170/PSF-4D.git
cd PSF-4D
conda create -y -n psf4d python=3.10
conda activate psf4d
python -m pip install torch==2.1.2 torchvision==0.16.2 xformers==0.0.23.post1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
# RTX A6000 / RTX 30-series. Use your GPU's compute capability if different.
export TORCH_CUDA_ARCH_LIST="8.6"
export NVCC_PREPEND_FLAGS="-include cfloat"
python -m pip install --no-build-isolation third_party/4DGaussians/submodules/depth-diff-gaussian-rasterization
python -m pip install --no-build-isolation third_party/4DGaussians/submodules/simple-knn
```

### Prepare and adapt a scene once

An N3DV scene directory contains its camera videos and `poses_bounds.npy`.
Obtain the scenes from [Neural 3D Video](https://github.com/facebookresearch/Neural_3D_Video).
This example uses the first 60 frames and reserves camera 00 for inspection.

```bash
(
  cd third_party/4DGaussians
  python ../../scripts/prepare_dynerf.py \
    --src /path/to/N3DV/cook_spinach --out ../../data/dynerf/cook_spinach --num_frames 60
)
bash scripts/reconstruct.sh data/dynerf/cook_spinach runs/recon/cook_spinach
python scripts/finetune_t2v.py --scene_dir data/dynerf/cook_spinach \
  --caption "a man cooking spinach in a kitchen" --out runs/t2v/cook_spinach
```

### Edit using the GPU playground or command line

Record the path to the PSF-4D Python executable, then install the optional
interface in a separate environment so its dependencies stay isolated.

```bash
PSF_PYTHON="$(command -v python)"
python -m venv .playground-env
.playground-env/bin/python -m pip install -r requirements-playground.txt
.playground-env/bin/python playground.py --backend-python "$PSF_PYTHON" \
  --scene-dir data/dynerf/cook_spinach --recon runs/recon/cook_spinach --t2v runs/t2v/cook_spinach
```

Open `http://127.0.0.1:7860`. Choose a preset or type a fresh prompt.
The GPU playground runs the configured method and shows before-and-after
view strips when it finishes. A full edit updates the Gaussian model and can
take hours.

```bash
python scripts/edit_4d.py --scene_dir data/dynerf/cook_spinach \
  --recon runs/recon/cook_spinach --t2v runs/t2v/cook_spinach \
  --prompt "Turn him into silver statue" --out runs/edits/spinach-silver
```

Look for `renders_orig.mp4`, `renders_l*.mp4`, `renders_test.mp4` and the
updated Gaussians under `model/point_cloud/`. Settings live in
[`configs/edit.yaml`](configs/edit.yaml) and
[`configs/finetune.yaml`](configs/finetune.yaml). See
[`configs/prompts/dynerf_eval.yaml`](configs/prompts/dynerf_eval.yaml)
for the evaluation prompts packaged with this code.

## How the implementation works

![PSF-4D method diagram showing scene renders, correlated noise, editing and iterative Gaussian refinement](docs/assets/psf4d_method.svg)

| Component | Implementation |
| --- | --- |
| Temporal and cross-view noise | [`psf4d/noise.py`](psf4d/noise.py) |
| Video editor and camera embedding | [`psf4d/editor.py`](psf4d/editor.py), [`psf4d/camera.py`](psf4d/camera.py) |
| Initial edit and view-consistent refinement | [`scripts/edit_4d.py`](scripts/edit_4d.py) |

This release uses InstructPix2Pix as the default diffusion backbone and a
camera-only adaptation preset. Publication-specific settings and quantitative
results are described in the journal article.

## Citation

Hasan Iqbal, Nazmul Karim, Azib Farooq, Umar Khalid, Chen Chen, Zichun Zhang,
and Jing Hua. [PSF-4D: A progressive sampling framework for view-consistent
4D editing](https://www.sciencedirect.com/science/article/abs/pii/S0097849326001160).
*Computers & Graphics*, 138, 104645, 2026.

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

Code license: [Apache-2.0](LICENSE.md). Dependencies, datasets and model
weights have their own terms.
