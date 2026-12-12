"""FLUX.2 [klein] 4B backbone: per-frame reference-image editing with a flow-matching sampler.

Progressive noise is drawn in the packed latent space [K, 128, F, H/16, W/16]; a frame at noise level
sigma is x_sigma = (1 - sigma) x_0 + sigma eps (rectified flow), x_0 being the rendered frame's latent.
The rendered (or original) frame is the reference image; Eq. (4) blending is done on x_0 latents.
"""
import numpy as np
import torch

from ..noise import progressive_noise

DEFAULT_MODEL = "black-forest-labs/FLUX.2-klein-4B"


class Flux2KleinBackbone:
    def __init__(self, model=None, device="cuda", chunk=6):
        from diffusers import Flux2KleinPipeline
        self.pipe = Flux2KleinPipeline.from_pretrained(model or DEFAULT_MODEL, torch_dtype=torch.bfloat16)
        self.pipe.vae.to(device)
        self.pipe.transformer.to(device)
        self.device, self.chunk = device, chunk

    @torch.no_grad()
    def _encode(self, frames_u8):
        x = frames_u8.to(self.device, torch.bfloat16) / 127.5 - 1.0
        return self.pipe._encode_vae_image(x, generator=None)  # [B,128,h,w], bn-normalised

    @torch.no_grad()
    def _decode(self, z):
        p = self.pipe
        mean = p.vae.bn.running_mean.view(1, -1, 1, 1).to(z)
        std = torch.sqrt(p.vae.bn.running_var.view(1, -1, 1, 1) + p.vae.config.batch_norm_eps).to(z)
        x = p.vae.decode(p._unpatchify_latents(z * std + mean), return_dict=False)[0]
        return ((x.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu()

    @torch.no_grad()
    def edit_views(self, job):
        from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
        p = self.pipe
        renders, cond = job["renders"], job["cond"]
        K, Fn, _, H, W = renders.shape
        # text: encode once, then free the text encoder
        p.text_encoder.to(self.device)
        emb, txt_ids = p.encode_prompt(prompt=job["prompt"], device=self.device)
        p.text_encoder.to("cpu")
        torch.cuda.empty_cache()

        h, w = H // 16, W // 16
        g = torch.Generator(device=self.device).manual_seed(job["seed"])
        noise = progressive_noise((K, 128, Fn, h, w), use_anm=job["use_anm"], use_cnm=job["use_cnm"],
                                  gamma=job["gamma"], lam=job["lam"], window=job["window"], generator=g,
                                  device=self.device)
        N = job.get("num_steps") or 4
        sched = p.scheduler
        mu = compute_empirical_mu(image_seq_len=h * w, num_steps=N)
        sched.set_timesteps(sigmas=np.linspace(1.0, 1.0 / N, N), device=self.device, mu=mu)
        timesteps, sigmas = sched.timesteps.clone(), sched.sigmas.clone()
        k0 = N - min(N, max(1, int(round(N * job["strength"]))))
        out = torch.zeros_like(renders)
        for k in range(K):
            for f0 in range(0, Fn, self.chunk):
                f1 = min(Fn, f0 + self.chunk)
                B = f1 - f0
                x0 = self._encode(renders[k, f0:f1])
                ref = x0 if cond is None else self._encode(cond[k, f0:f1])
                ref_tok = p._pack_latents(ref)
                ref_ids = p._prepare_image_ids([ref[:1]]).to(self.device).repeat(B, 1, 1)
                eps = noise[k, :, f0:f1].permute(1, 0, 2, 3).to(x0.dtype)
                s0 = sigmas[k0].to(x0.dtype)
                x = (1 - s0) * x0 + s0 * eps
                lat_ids = p._prepare_latent_ids(x).to(self.device)
                lat = p._pack_latents(x)
                e, ti = emb.repeat(B, 1, 1), txt_ids.repeat(B, 1, 1)
                sched.set_timesteps(sigmas=np.linspace(1.0, 1.0 / N, N), device=self.device, mu=mu)
                sched.set_begin_index(k0)
                for t in timesteps[k0:]:
                    inp = torch.cat([lat, ref_tok], dim=1).to(p.transformer.dtype)
                    ids = torch.cat([lat_ids, ref_ids], dim=1)
                    v = p.transformer(hidden_states=inp, timestep=t.expand(B).to(lat.dtype) / 1000, guidance=None,
                                      encoder_hidden_states=e, txt_ids=ti, img_ids=ids, return_dict=False)[0]
                    lat = sched.step(v[:, :lat.size(1)], t, lat, return_dict=False)[0]
                z = p._unpack_latents_with_ids(lat, lat_ids)
                if job.get("omega") is not None:  # Eq. (4)
                    z = job["omega"] * z + (1 - job["omega"]) * x0
                out[k, f0:f1] = self._decode(z.to(torch.bfloat16))
            print(f"    [flux2-klein] view {k + 1}/{K}", flush=True)
        return out
