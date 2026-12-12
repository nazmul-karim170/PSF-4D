"""Wan2.1 VACE 1.3B backbone: each pseudo-view is edited as one video.

The rendered (or original) view video is the VACE context video with an all-ones mask (everything is
regenerated, guided by the context and the prompt). Progressive noise lives in the Wan latent space
[K, 16, F', H/8, W/8] with F' = (F - 1) / 4 + 1 latent frames, so one ANM window of one latent frame
covers four video frames. Flow-matching start: x_sigma = (1 - sigma) x_0 + sigma eps with x_0 the
rendered video's latent; Eq. (4) blending is done on these latents.
"""
import numpy as np
import torch
from PIL import Image

from ..noise import progressive_noise

DEFAULT_MODEL = "Wan-AI/Wan2.1-VACE-1.3B-diffusers"
NEGATIVE = ("blurry, low quality, distorted, flickering, overexposed, static, worst quality, jpeg artifacts, "
            "deformed, disfigured")


class WanVaceBackbone:
    def __init__(self, model=None, device="cuda", cache_dir=None):
        from diffusers import AutoencoderKLWan, WanVACEPipeline
        import os
        model = model or DEFAULT_MODEL
        cache_dir = cache_dir or os.environ.get("PSF4D_HF_CACHE")
        vae = AutoencoderKLWan.from_pretrained(model, subfolder="vae", torch_dtype=torch.float32, cache_dir=cache_dir)
        self.pipe = WanVACEPipeline.from_pretrained(model, vae=vae, torch_dtype=torch.bfloat16, cache_dir=cache_dir)
        self.pipe.vae.to(device)
        self.pipe.transformer.to(device)
        self.device = device

    def _norm(self):
        v = self.pipe.vae
        mean = torch.tensor(v.config.latents_mean, device=self.device).view(1, -1, 1, 1, 1)
        std = torch.tensor(v.config.latents_std, device=self.device).view(1, -1, 1, 1, 1)
        return mean, std

    @torch.no_grad()
    def _encode(self, video_u8):  # [F,3,H,W] -> [1,16,F',h,w] normalised
        x = video_u8.to(self.device, torch.float32).permute(1, 0, 2, 3)[None] / 127.5 - 1.0
        mean, std = self._norm()
        z = self.pipe.vae.encode(x).latent_dist.mode()
        return (z - mean) / std

    @torch.no_grad()
    def _decode(self, z):
        mean, std = self._norm()
        x = self.pipe.vae.decode((z.float() * std + mean), return_dict=False)[0]  # [1,3,F,H,W]
        return ((x[0].permute(1, 0, 2, 3).clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu()

    @torch.no_grad()
    def edit_views(self, job):
        p = self.pipe
        renders, cond = job["renders"], job["cond"]
        K, Fn, _, H, W = renders.shape
        Fp = ((Fn - 1) // 4) * 4 + 1 if (Fn - 1) % 4 == 0 else ((Fn - 1) // 4 + 1) * 4 + 1  # 4n+1 frames
        pad = Fp - Fn

        def padv(v):
            return torch.cat([v, v[-1:].repeat(pad, 1, 1, 1)]) if pad > 0 else v

        p.text_encoder.to(self.device)
        pe, ne = p.encode_prompt(prompt=job["prompt"], negative_prompt=NEGATIVE, do_classifier_free_guidance=True,
                                 num_videos_per_prompt=1, device=self.device)
        p.text_encoder.to("cpu")
        torch.cuda.empty_cache()
        pe, ne = pe.to(p.transformer.dtype), ne.to(p.transformer.dtype)
        guidance = job.get("guidance") or 5.0
        N = job.get("num_steps") or 20
        layers = p.transformer.config.vace_layers
        scale = torch.full((len(layers),), float(job.get("context_scale") or 1.0), device=self.device,
                           dtype=p.transformer.dtype)

        lf, h, w = (Fp - 1) // 4 + 1, H // 8, W // 8
        g = torch.Generator(device=self.device).manual_seed(job["seed"])
        noise = progressive_noise((K, 16, lf, h, w), use_anm=job["use_anm"], use_cnm=job["use_cnm"],
                                  gamma=job["gamma"], lam=job["lam"], window=1, generator=g, device=self.device)
        out = torch.zeros_like(renders)
        for k in range(K):
            src = padv(renders[k])
            ctx = padv(cond[k] if cond is not None else renders[k])
            frames = [Image.fromarray(f.permute(1, 2, 0).numpy()) for f in ctx]
            masks = [Image.new("L", (W, H), 255) for _ in frames]
            video, mask, refs = p.preprocess_conditions(frames, masks, None, 1, H, W, Fp, torch.float32, self.device)
            cl = p.prepare_video_latents(video, mask, refs, None, self.device)
            cl = torch.cat([cl, p.prepare_masks(mask, refs, None)], dim=1).to(p.transformer.dtype)

            x0 = self._encode(src)
            p.scheduler.set_timesteps(N, device=self.device)
            ts, sig = p.scheduler.timesteps, p.scheduler.sigmas
            k0 = N - min(N, max(1, int(round(N * job["strength"]))))
            s0 = sig[k0].float()
            lat = (1 - s0) * x0 + s0 * noise[k:k + 1].float()
            if hasattr(p.scheduler, "set_begin_index"):
                p.scheduler.set_begin_index(k0)
            for t in ts[k0:]:
                inp = lat.to(p.transformer.dtype)
                tt = t.expand(1)
                c = p.transformer(hidden_states=inp, timestep=tt, encoder_hidden_states=pe, control_hidden_states=cl,
                                  control_hidden_states_scale=scale, return_dict=False)[0]
                u = p.transformer(hidden_states=inp, timestep=tt, encoder_hidden_states=ne, control_hidden_states=cl,
                                  control_hidden_states_scale=scale, return_dict=False)[0]
                lat = p.scheduler.step(u + guidance * (c - u), t, lat, return_dict=False)[0]
            if job.get("omega") is not None:  # Eq. (4)
                lat = job["omega"] * lat + (1 - job["omega"]) * x0
            out[k] = self._decode(lat)[:Fn]
            print(f"    [wan-vace] view {k + 1}/{K}", flush=True)
        return out
