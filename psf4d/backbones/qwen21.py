"""Qwen-Image 2.1 targets for the PSF-4D render, edit, and refit loop."""

import hashlib
import json
from math import isqrt
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image
import torch

from ..noise import progressive_noise

MODEL_ID = "Qwen/Qwen-Image-2.1"
MODEL_REVISION = "d26bb61231c349cf6b7896fa83353113880e1ba3"


def target_cache(job):
    cache_dir = job.get("cache_dir")
    if cache_dir is None:
        return None
    parameters = {
        key: value for key, value in job.items()
        if key not in {"renders", "cond", "cache_dir", "offload"}
    }
    signature = hashlib.sha256(json.dumps((MODEL_REVISION, parameters), sort_keys=True).encode())
    for frames in (job["renders"], job["cond"]):
        if frames is not None:
            signature.update(str(tuple(frames.shape)).encode())
            signature.update(frames.contiguous().numpy().data)
    folder = Path(cache_dir) / signature.hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    return folder


class Qwen21Backbone:
    def __init__(self, model=None, device="cuda", offload=True):
        from diffusers import QwenImage21Pipeline

        if device not in {"cuda", "cpu"}:
            raise ValueError("Qwen backbone_device must be cuda or cpu")
        if device == "cpu":
            torch.set_num_threads(min(8, torch.get_num_threads()))
        options = {"dtype": torch.bfloat16}
        if model is None:
            options["revision"] = MODEL_REVISION
        self.pipe = QwenImage21Pipeline.from_pretrained(model or MODEL_ID, **options)
        self.pipe.processor.image_processor.do_resize = False
        if device == "cuda" and offload:
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)

    @torch.inference_mode()
    def edit_views(self, job):
        from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift

        pipe = self.pipe
        renders, conditions = job["renders"], job["cond"]
        views, frames, _, height, width = renders.shape
        scale = pipe.vae_scale_factor
        if height % (scale * 2) or width % (scale * 2):
            raise ValueError(f"Qwen dimensions must be multiples of {scale * 2}")
        channels = pipe.transformer.config.in_channels
        device = pipe._execution_device
        noise = progressive_noise(
            (views, channels, frames, height // scale, width // scale),
            use_anm=job["use_anm"], use_cnm=job["use_cnm"],
            gamma=job["gamma"], lam=job["lam"], window=job["window"],
            generator=torch.Generator().manual_seed(job["seed"]),
        )
        steps = job.get("num_steps") or 16
        strength = job["strength"]
        if steps < 2 or not 0 < strength <= 1:
            raise ValueError("Qwen requires at least two denoising steps and noise strength in (0, 1]")
        keep = max(1, round(steps * strength))
        sigmas = np.linspace(1.0, 1.0 / steps, steps)[-keep:].tolist()
        schedule = pipe.scheduler
        config = schedule.config
        shift = calculate_shift(
            (height // scale) * (width // scale),
            config.get("base_image_seq_len", 256), config.get("max_image_seq_len", 4096),
            config.get("base_shift", 0.5), config.get("max_shift", 1.15),
        )
        schedule.set_timesteps(sigmas=sigmas, device=device, mu=shift)
        sigma = schedule.sigmas[0].item()
        omega = job.get("omega")
        output = torch.empty_like(renders)
        cache = target_cache(job)
        for view in range(views):
            for frame in range(frames):
                filename = cache / f"{view}-{frame}.npy" if cache is not None else None
                if filename is not None and filename.is_file():
                    output[view, frame] = torch.from_numpy(np.load(filename, allow_pickle=False))
                    continue
                render = renders[view, frame]
                condition = render if conditions is None else conditions[view, frame]
                image = Image.fromarray(condition.permute(1, 2, 0).numpy())
                latents = noise[view, :, frame].flatten(1).transpose(0, 1).unsqueeze(0)
                if keep < steps:
                    source_image = Image.fromarray(render.permute(1, 2, 0).numpy()).convert("RGBA")
                    video = pipe.image_processor.preprocess(source_image, height=height, width=width)
                    video = video.unsqueeze(2).to(device, pipe.vae.dtype)
                    source = pipe._encode_vae_image(video, generator=None)
                    source = source.squeeze(2).flatten(2).transpose(1, 2)
                    latents = torch.lerp(source, latents.to(device, source.dtype), sigma)
                edited = pipe(
                    image=image, prompt=job["prompt"], width=width, height=height,
                    output_resolution=isqrt(width * height), num_inference_steps=keep,
                    sigmas=sigmas, latents=latents,
                ).images[0]
                result = torch.from_numpy(np.array(edited.convert("RGB"))).permute(2, 0, 1)
                if omega is not None:
                    result = torch.lerp(render.float(), result.float(), omega).round().to(torch.uint8)
                if filename is not None:
                    with NamedTemporaryFile(dir=cache, suffix=".npy", delete=False) as temp:
                        np.save(temp, result.numpy(), allow_pickle=False)
                    Path(temp.name).replace(filename)
                output[view, frame] = result
                print(f"    [qwen21] view {view + 1}/{views}, frame {frame + 1}/{frames}", flush=True)
        return output
