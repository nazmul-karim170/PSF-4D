"""Optional editing backbones for PSF-4D (run in a separate Python environment).

The default (paper) editor is the Tune-A-Video-inflated InstructPix2Pix model in psf4d/editor.py.
The backbones here keep the PSF-4D sampling scheme -- progressive noise (ANM + CNM) as the initial
noise of the sampler and the view-consistent latent blending of Eq. (4) -- but swap the denoiser:

* ``flux2-klein``: FLUX.2 [klein] 4B, a reference-image editor applied per frame with a
  flow-matching sampler (each frame is conditioned on its rendered view).
* ``wan-vace``: Wan2.1 VACE 1.3B, a video diffusion model; each pseudo-view is edited as one video
  conditioned on the rendered video.

They need recent diffusers / torch (see requirements-backbones.txt); scripts/edit_4d.py calls
``python -m psf4d.backbones.worker`` with the interpreter given by ``backbone_python``.
"""
