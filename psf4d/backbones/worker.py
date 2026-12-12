"""Edit all pseudo-views of one PSF-4D round with an optional backbone.

usage: python -m psf4d.backbones.worker --job job.pt --out out.pt

job.pt: dict(backbone, renders uint8 [K,F,3,H,W], cond uint8 [K,F,3,H,W], prompt, strength, omega (or None),
             seed, use_anm, use_cnm, gamma, lam, window, num_steps, guidance, model)
out.pt: dict(targets uint8 [K,F,3,H,W], seconds, peak_vram_gb)
"""
import argparse
import time

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    job = torch.load(args.job)
    t0 = time.time()
    device = job.get("device", "cuda")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if job["backbone"] == "flux2-klein":
        from .flux2 import Flux2KleinBackbone as B
    elif job["backbone"] == "qwen21":
        from .qwen21 import Qwen21Backbone as B
    elif job["backbone"] == "wan-vace":
        from .wan_vace import WanVaceBackbone as B
    else:
        raise ValueError(job["backbone"])
    kwargs = {"model": job.get("model")}
    if job["backbone"] == "qwen21":
        kwargs.update(device=device, offload=job.get("offload", True))
    bb = B(**kwargs)
    targets = bb.edit_views(job)
    torch.save({"targets": targets, "seconds": time.time() - t0,
                "peak_vram_gb": torch.cuda.max_memory_allocated() / 2 ** 30 if device == "cuda" else 0.0}, args.out)


if __name__ == "__main__":
    main()
