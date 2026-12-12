"""PSF-4D: progressive-sampling 4D editing (Fig. 2, Sec. 3).

Initialisation (l = 0): render the unedited 4D model, encode, add progressive noise (ANM + CNM),
denoise with the scene-adapted T2V model conditioned on prompt, rendered views and cameras,
decode, and fit the 4D model to the edited views.
View-consistent refinement (l = 1..L, Eq. 4): render the edited 4D model, re-edit, blend
    z_hat_{l+1} = w_l * z_tilde_{l+1} + (1 - w_l) * z_tilde_l,
decode and update the 4D model; w_l decreases linearly from omega_start to omega_end.
"""
import argparse
import json
import os
import sys
import time

import imageio
import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from psf4d.editor import T2VEditor  # noqa: E402
from psf4d.gs4d import GS4D  # noqa: E402
from psf4d.noise import progressive_noise  # noqa: E402

VARIANTS = {
    "full": {},
    "wo_anm": {"use_anm": False},
    "wo_cnm": {"use_cnm": False},
    "wo_vcr": {"refine_steps": 0},
    "wo_vpe": {"use_camera": False},
}


def to_u8(x):
    return (x.clamp(0, 1) * 255).round().to(torch.uint8)


def save_preview(path, frames_u8, views=(0, 5, 10, 15), fps=15):
    """frames_u8 [K,F,3,H,W] -> mp4 with a row of views."""
    views = [v for v in views if v < frames_u8.shape[0]]
    row = torch.cat([frames_u8[v] for v in views], dim=-1)  # [F,3,H,W*n]
    imageio.mimwrite(path, row.permute(0, 2, 3, 1).numpy(), fps=fps, quality=8)
    imageio.imwrite(path.replace(".mp4", ".png"), row[0].permute(1, 2, 0).numpy())


def edit_round_backbone(renders, cond_renders, prompt, cfg, strength, seed, omega, log, cache_dir):
    """Same round with an optional backbone (psf4d/backbones), run in its own Python environment."""
    import subprocess
    import tempfile
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    job = dict(backbone=cfg.backbone, renders=renders, cond=cond_renders, prompt=prompt, strength=strength,
               omega=omega, seed=seed, use_anm=cfg.use_anm, use_cnm=cfg.use_cnm, gamma=cfg.gamma, lam=cfg.lam,
               window=cfg.window, num_steps=cfg.get("backbone_steps"), guidance=cfg.get("backbone_guidance"),
               model=cfg.get("backbone_model"), device=cfg.get("backbone_device", "cuda"),
               offload=cfg.get("backbone_offload", True), cache_dir=cache_dir)
    with tempfile.TemporaryDirectory(dir=cfg.get("tmp_dir")) as tmp:
        torch.save(job, os.path.join(tmp, "job.pt"))
        env = dict(os.environ, PYTHONPATH=root)
        subprocess.run([cfg.backbone_python, "-m", "psf4d.backbones.worker", "--job", os.path.join(tmp, "job.pt"),
                        "--out", os.path.join(tmp, "out.pt")], check=True, env=env, cwd=root)
        res = torch.load(os.path.join(tmp, "out.pt"))
    log.setdefault("backbone_rounds", []).append(
        {"seconds": res["seconds"], "peak_vram_gb": res["peak_vram_gb"], "device": job["device"]}
    )
    return res["targets"]


def edit_round(ed, renders, cond_renders, kappa, text, null, cfg, strength, seed,
               omega=None, prompt=None, log=None, cache_dir=None):
    """Edit all K views. renders/cond_renders: [K,F,3,H,W] uint8. Returns uint8 targets [K,F,3,H,W]."""
    if cfg.get("backbone", "ip2p") != "ip2p":
        return edit_round_backbone(renders, cond_renders, prompt, cfg, strength, seed, omega, log, cache_dir)
    K, Fn, _, H, W = renders.shape
    g = torch.Generator(device="cuda").manual_seed(seed)
    noise = progressive_noise((K, 4, Fn, H // 8, W // 8), use_anm=cfg.use_anm, use_cnm=cfg.use_cnm,
                              gamma=cfg.gamma, lam=cfg.lam, window=cfg.window, generator=g, device="cuda")
    out = torch.zeros_like(renders)
    for k in range(K):
        z0, c_self = ed.encode_video(renders[k].float() / 255.0)
        c = c_self if cond_renders is None else ed.encode_video(cond_renders[k].float() / 255.0)[1]
        z = ed.edit(z0, c, noise[k:k + 1], text, null, kappa[k:k + 1] if cfg.use_camera else None,
                    strength=strength, num_steps=cfg.num_steps, text_scale=cfg.text_scale,
                    image_scale=cfg.image_scale)
        if omega is not None:  # Eq. (4)
            z = omega * z + (1.0 - omega) * z0
        out[k] = to_u8(ed.decode_video(z))
        if k == 0 or (k + 1) % 5 == 0:
            print(f"    edited view {k + 1}/{K}", flush=True)
    return out


def evenly_spaced_indices(size, count):
    if count is None or count >= size:
        return list(range(size))
    if count < 1:
        raise ValueError("Target sampling counts must be positive")
    return np.linspace(0, size - 1, count).round().astype(int).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/edit.yaml")
    ap.add_argument("--scene_dir", required=True)
    ap.add_argument("--recon", required=True, help="4DGaussians model dir of the unedited scene")
    ap.add_argument("--t2v", required=True, help="scene-specific InstructPix2Pix checkpoint, or none for Qwen")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="full", choices=list(VARIANTS))
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = OmegaConf.merge(OmegaConf.load("configs/edit.yaml"), OmegaConf.load(args.config),
                          OmegaConf.create(VARIANTS[args.variant]),
                          OmegaConf.from_dotlist(args.overrides))
    os.makedirs(args.out, exist_ok=True)
    OmegaConf.save(cfg, os.path.join(args.out, "edit_config.yaml"))
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    t_start = time.time()
    cache_dir = os.path.abspath(os.path.join(args.out, ".qwen-targets"))

    W, H = cfg.width, cfg.height
    gs = GS4D(args.scene_dir, args.recon, cfg.gs_config, segment_len=cfg.segment_len, num_frames=cfg.get("num_frames"))
    log = {"prompt": args.prompt, "variant": args.variant, "backbone": cfg.get("backbone", "ip2p"), "stages": []}
    view_indices = evenly_spaced_indices(gs.num_views, cfg.get("target_views"))
    frame_indices = evenly_spaced_indices(gs.num_frames, cfg.get("target_frames"))
    preview_views = range(min(4, len(view_indices))) if cfg.get("target_views") is not None else (0, 5, 10, 15)
    kappa = gs.kappa[view_indices].cuda()
    log["target_views"] = [gs.views.view_names[view] for view in view_indices]
    log["target_frames"] = frame_indices
    if cfg.get("backbone", "ip2p") == "ip2p":
        ed = T2VEditor(cfg.base_model, finetuned=None if args.t2v == "none" else args.t2v, use_camera=cfg.use_camera)
        text, null = ed.encode_text([args.prompt]), ed.encode_text([""])
    else:
        ed = text = null = None

    # ---------------- initialisation step (l = 0)
    orig = to_u8(gs.render_views(W, H, views=view_indices))
    torch.save(orig, os.path.join(args.out, "renders_orig.pt"))
    save_preview(os.path.join(args.out, "renders_orig.mp4"), orig, views=preview_views)
    orig_selected = orig[:, frame_indices]
    targets = edit_round(ed, orig_selected, None, kappa, text, null, cfg, cfg.init_strength, cfg.seed,
                         prompt=args.prompt, log=log, cache_dir=cache_dir)
    save_preview(os.path.join(args.out, "targets_l0.mp4"), targets, views=preview_views)
    print(f"[l=0] edited views in {time.time() - t_start:.0f}s", flush=True)
    it = cfg.gs_start_iteration
    gs.train_on_targets(targets, cfg.gs_iters_init, cfg.gs_width, cfg.gs_height, start_iteration=it,
                         batch_size=cfg.gs_batch_size, view_indices=view_indices, frame_indices=frame_indices)
    it += cfg.gs_iters_init
    renders = to_u8(gs.render_views(W, H, views=view_indices))
    save_preview(os.path.join(args.out, "renders_l0.mp4"), renders, views=preview_views)
    if cfg.save_stage0:
        torch.save({"targets": targets, "renders": renders}, os.path.join(args.out, "stage_l0.pt"))
    log["stages"].append({"l": 0, "time_s": time.time() - t_start})

    # ---------------- view-consistent refinement (l = 1..L)
    L = cfg.refine_steps
    omegas = np.linspace(cfg.omega_start, cfg.omega_end, L) if L > 0 else []
    for l in range(1, L + 1):
        selected = renders[:, frame_indices]
        cond = selected if cfg.refine_image_cond == "edited" else orig_selected
        targets = edit_round(ed, selected, cond, kappa, text, null, cfg, cfg.refine_strength, cfg.seed + l,
                             omega=float(omegas[l - 1]), prompt=args.prompt, log=log, cache_dir=cache_dir)
        save_preview(os.path.join(args.out, f"targets_l{l}.mp4"), targets, views=preview_views)
        gs.train_on_targets(targets, cfg.gs_iters_refine, cfg.gs_width, cfg.gs_height, start_iteration=it,
                             batch_size=cfg.gs_batch_size, view_indices=view_indices, frame_indices=frame_indices)
        it += cfg.gs_iters_refine
        renders = to_u8(gs.render_views(W, H, views=view_indices))
        save_preview(os.path.join(args.out, f"renders_l{l}.mp4"), renders, views=preview_views)
        log["stages"].append({"l": l, "omega": float(omegas[l - 1]), "time_s": time.time() - t_start})
        print(f"[l={l}] omega={omegas[l - 1]:.3f} done at {time.time() - t_start:.0f}s", flush=True)

    torch.save({"targets": targets, "renders": renders}, os.path.join(args.out, "final.pt"))
    if gs.views.test_views:  # held-out camera, for inspection
        test = to_u8(gs.render_views(W, H, test=True))
        torch.save(test, os.path.join(args.out, "renders_test.pt"))
        imageio.mimwrite(os.path.join(args.out, "renders_test.mp4"), test[0].permute(0, 2, 3, 1).numpy(), fps=15,
                         quality=8)
    gs.save(os.path.join(args.out, "model"), it)
    log["total_time_s"] = time.time() - t_start
    with open(os.path.join(args.out, "edit_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    print(f"done in {log['total_time_s'] / 60:.1f} min -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
