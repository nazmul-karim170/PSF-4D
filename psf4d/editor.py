"""Text-to-video (T2V) editing model of PSF-4D.

An instruction-guided Stable Diffusion image-editing model (InstructPix2Pix weights by default)
is inflated to a video model following Tune-A-Video: 2D convs become frame-wise 3D convs,
self-attention becomes sparse-causal attention, and a temporal attention layer is added to
every transformer block. The noise predictor is eps_theta(z_t, t, kappa, I, C_T): z_t is
concatenated with the latent of the conditioning video I, C_T enters through cross-attention,
and the camera kappa through the camera encoder (added to the time embedding).
"""
import json
import os
from typing import Optional

import torch
from diffusers import AutoencoderKL, DDIMScheduler
from einops import rearrange
from transformers import CLIPTextModel, CLIPTokenizer

from .camera import CameraEncoder
from .models.unet import UNet3DConditionModel

VAE_SCALE = 0.18215
TRAINABLE_MODULES = ("attn1.to_q", "attn2.to_q", "attn_temp")


def resolve_model_path(name_or_path: str) -> str:
    if os.path.isdir(name_or_path):
        return name_or_path
    from huggingface_hub import snapshot_download
    kw = dict(allow_patterns=["*.json", "*.txt", "*.safetensors"],
              ignore_patterns=["safety_checker/*", "*.fp16.safetensors"])
    try:  # use the local cache when the model is already downloaded
        return snapshot_download(name_or_path, local_files_only=True, **kw)
    except Exception:
        return snapshot_download(name_or_path, **kw)


class T2VEditor:
    def __init__(self, base_model: str = "timbrooks/instruct-pix2pix", finetuned: Optional[str] = None,
                 device: str = "cuda", dtype: torch.dtype = torch.float16, use_camera: bool = True,
                 xformers: bool = True):
        self.device, self.dtype = device, dtype
        self.batch_cfg = True  # run the three guidance branches as one batch
        path = resolve_model_path(base_model)
        self.base_path = path
        self.tokenizer = CLIPTokenizer.from_pretrained(path, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(path, subfolder="text_encoder").to(device, dtype)
        self.vae = AutoencoderKL.from_pretrained(path, subfolder="vae").to(device, dtype)
        self.unet = UNet3DConditionModel.from_pretrained_2d(path, subfolder="unet")
        self.scheduler = DDIMScheduler.from_pretrained(path, subfolder="scheduler")
        self.cam_encoder = CameraEncoder(16, self.unet.config.block_out_channels[0] * 4) if use_camera else None
        if finetuned is not None:
            self.load_finetuned(finetuned)
        self.unet.to(device, dtype)
        if self.cam_encoder is not None:
            self.cam_encoder.to(device, dtype)
        if xformers:
            self.unet.enable_xformers_memory_efficient_attention()
        for m in (self.text_encoder, self.vae, self.unet):
            m.requires_grad_(False)
            m.eval()

    # ---------------------------------------------------------------- weights
    def trainable_parameters(self, modules=TRAINABLE_MODULES):
        params = []
        for name, module in self.unet.named_modules():
            if name.endswith(tuple(modules)):
                params += list(module.parameters())
        return params

    def save_finetuned(self, out_dir: str, extra: Optional[dict] = None):
        os.makedirs(out_dir, exist_ok=True)
        sd = {k: v.detach().cpu() for k, v in self.unet.state_dict().items()
              if any(m in k for m in TRAINABLE_MODULES)}
        torch.save(sd, os.path.join(out_dir, "unet_trainable.pt"))
        if self.cam_encoder is not None:
            torch.save(self.cam_encoder.state_dict(), os.path.join(out_dir, "camera_encoder.pt"))
        with open(os.path.join(out_dir, "psf4d_t2v.json"), "w") as f:
            json.dump({"base_model": self.base_path, "use_camera": self.cam_encoder is not None, **(extra or {})}, f,
                      indent=2)

    def load_finetuned(self, ckpt_dir: str):
        sd = torch.load(os.path.join(ckpt_dir, "unet_trainable.pt"), map_location="cpu")
        missing, unexpected = self.unet.load_state_dict(sd, strict=False)
        assert not unexpected, unexpected
        cam = os.path.join(ckpt_dir, "camera_encoder.pt")
        if self.cam_encoder is not None:
            assert os.path.exists(cam), f"{cam} missing (model was fine-tuned without camera encoding)"
            self.cam_encoder.load_state_dict(torch.load(cam, map_location="cpu"))

    # ---------------------------------------------------------------- encoders
    @torch.no_grad()
    def encode_text(self, prompts):
        ids = self.tokenizer(prompts, padding="max_length", max_length=self.tokenizer.model_max_length,
                             truncation=True, return_tensors="pt").input_ids.to(self.device)
        return self.text_encoder(ids)[0]

    @torch.no_grad()
    def encode_video(self, video: torch.Tensor, chunk: int = 16):
        """video [F, 3, H, W] in [0, 1] -> (z0 [1,4,F,h,w] scaled, image-cond latent [1,4,F,h,w])."""
        zs, cs = [], []
        for i in range(0, video.shape[0], chunk):
            x = (video[i:i + chunk].to(self.device, self.dtype) * 2 - 1)
            dist = self.vae.encode(x).latent_dist
            zs.append(dist.mean * VAE_SCALE)
            cs.append(dist.mode())
        z = rearrange(torch.cat(zs), "f c h w -> 1 c f h w")
        c = rearrange(torch.cat(cs), "f c h w -> 1 c f h w")
        return z, c

    @torch.no_grad()
    def decode_video(self, z: torch.Tensor, chunk: int = 8) -> torch.Tensor:
        """z [1,4,F,h,w] scaled -> [F,3,H,W] float in [0,1] (cpu)."""
        z = rearrange(z, "1 c f h w -> f c h w") / VAE_SCALE
        out = []
        for i in range(0, z.shape[0], chunk):
            x = self.vae.decode(z[i:i + chunk].to(self.dtype)).sample
            out.append(((x.float() + 1) / 2).clamp(0, 1).cpu())
        return torch.cat(out)

    def camera_embedding(self, kappa: Optional[torch.Tensor], batch: int):
        if self.cam_encoder is None or kappa is None:
            return None
        e = self.cam_encoder(kappa.to(self.device, self.cam_encoder.net[0].weight.dtype))
        return e.expand(batch, -1) if e.shape[0] == 1 else e

    def predict_noise(self, z_t, t, image_cond, text_emb, kappa=None):
        cam = self.camera_embedding(kappa, z_t.shape[0])
        return self.unet(torch.cat([z_t, image_cond], dim=1), t, text_emb, camera_embedding=cam).sample

    # ---------------------------------------------------------------- sampling
    @torch.no_grad()
    def edit(self, z0: torch.Tensor, image_cond: torch.Tensor, noise: torch.Tensor, prompt_emb: torch.Tensor,
             null_emb: torch.Tensor, kappa: Optional[torch.Tensor] = None, strength: float = 1.0,
             num_steps: int = 20, text_scale: float = 7.5, image_scale: float = 1.5) -> torch.Tensor:
        """Noise z0 with the given (progressive) noise up to `strength`, then DDIM-denoise (Eq. 1).

        Classifier-free guidance follows InstructPix2Pix:
            e = e(0,0) + s_I [e(I,0) - e(0,0)] + s_T [e(I,T) - e(I,0)].
        All tensors are [1, 4, F, h, w]; returns the denoised latent.
        """
        self.scheduler.set_timesteps(num_steps, device=self.device)
        timesteps = self.scheduler.timesteps
        n_keep = min(num_steps, max(1, int(round(num_steps * strength))))
        timesteps = timesteps[num_steps - n_keep:]
        z = self.scheduler.add_noise(z0.to(self.device, self.dtype), noise.to(self.device, self.dtype),
                                     timesteps[:1].repeat(z0.shape[0]))
        image_cond = image_cond.to(self.device, self.dtype)
        zero_img = torch.zeros_like(image_cond)
        B = z.shape[0]
        conds = torch.cat([image_cond, image_cond, zero_img])
        texts = torch.cat([prompt_emb.expand(B, -1, -1), null_emb.expand(B, -1, -1), null_emb.expand(B, -1, -1)])
        kap = None if kappa is None else kappa.repeat(3, 1)
        two_branch = abs(image_scale - 1.0) < 1e-6  # e(0,0) cancels when s_I = 1
        if two_branch:
            conds, texts = conds[:2 * B], texts[:2 * B]
            kap = None if kappa is None else kappa.repeat(2, 1)
        for t in timesteps:
            if two_branch:
                e_full, e_img = self.predict_noise(torch.cat([z] * 2), t, conds, texts, kap).chunk(2)
                e_none = e_img
            elif self.batch_cfg:
                e_full, e_img, e_none = self.predict_noise(torch.cat([z] * 3), t, conds, texts, kap).chunk(3)
            else:
                e_full = self.predict_noise(z, t, image_cond, prompt_emb, kappa)
                e_img = self.predict_noise(z, t, image_cond, null_emb, kappa)
                e_none = self.predict_noise(z, t, zero_img, null_emb, kappa)
            e = e_none + image_scale * (e_img - e_none) + text_scale * (e_full - e_img)
            z = self.scheduler.step(e, t, z, eta=0.0).prev_sample
        return z
