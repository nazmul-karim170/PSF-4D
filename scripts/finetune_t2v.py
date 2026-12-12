"""Scene-specific adaptation of the T2V editing model (Sec. 3.3, Eq. 5).

    L(theta, Phi) = E || eps_hat - eps_theta(z_t, t, kappa, I, C_T) ||^2

eps_hat is the progressive noise (ANM within each view + CNM across the views of a batch).
Trainable: Tune-A-Video query projections + temporal attention (theta) and the camera encoder (Phi).
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from psf4d.editor import T2VEditor  # noqa: E402
from psf4d.noise import progressive_noise  # noqa: E402
from psf4d.views import load_scene_views  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/finetune.yaml")
    ap.add_argument("--scene_dir", required=True)
    ap.add_argument("--caption", required=True, help="scene description C_T used during adaptation")
    ap.add_argument("--out", required=True)
    ap.add_argument("overrides", nargs="*", help="key=value overrides of the config")
    args = ap.parse_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    torch.manual_seed(cfg.seed)
    os.makedirs(args.out, exist_ok=True)
    OmegaConf.save(cfg, os.path.join(args.out, "finetune_config.yaml"))

    ed = T2VEditor(cfg.base_model, device="cuda", dtype=torch.float32, use_camera=cfg.use_camera, xformers=True)
    ed.vae.to(torch.float16)
    ed.text_encoder.to(torch.float16)
    if cfg.gradient_checkpointing:
        ed.unet.enable_gradient_checkpointing()

    frames, kappa, names = load_scene_views(args.scene_dir, cfg.width, cfg.height, num_frames=cfg.num_frames,
                                           segment_len=cfg.segment_len)
    K, Fn = frames.shape[:2]
    print(f"loaded {K} views x {Fn} frames from {args.scene_dir}", flush=True)

    # pre-encode all frames once: diffusion target latents (scaled mean) and image-conditioning latents
    ed.dtype = torch.float16
    z_all, c_all = [], []
    for k in range(K):
        z, c = ed.encode_video(frames[k].float() / 255.0)
        z_all.append(z.float())
        c_all.append(c.float())
    z_all, c_all = torch.cat(z_all), torch.cat(c_all)  # [K,4,F,h,w]
    ed.dtype = torch.float32
    with torch.no_grad():
        # C_T during adaptation: the scene caption, or the empty instruction (= "keep the scene as is"
        # for an instruction-following editor), see configs/finetune.yaml
        text = ed.encode_text([args.caption if cfg.adapt_text == "caption" else ""]).float()
        null = ed.encode_text([""]).float()
    kappa = kappa.cuda()

    ed.unet.train()
    unet_params = ed.trainable_parameters(tuple(cfg.trainable_modules))
    for p in unet_params:
        p.requires_grad_(True)
    groups = [{"params": unet_params, "lr": cfg.lr}]
    if ed.cam_encoder is not None:
        ed.cam_encoder.train()
        groups.append({"params": list(ed.cam_encoder.parameters()), "lr": cfg.camera_lr})
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    scaler = torch.cuda.amp.GradScaler()
    sched = ed.scheduler
    T = sched.config.num_train_timesteps
    alphas = sched.alphas_cumprod.cuda()

    B, L, w = cfg.views_per_batch, cfg.clip_length, cfg.window
    t0 = time.time()
    log = open(os.path.join(args.out, "train_log.txt"), "a")
    for step in range(1, cfg.max_steps + 1):
        views = torch.randperm(K)[:B]
        start = int(torch.randint(0, (Fn - L) // w + 1, (1,))) * w
        z0 = z_all[views, :, start:start + L]
        cond = c_all[views, :, start:start + L].clone()
        noise = progressive_noise(z0.shape, use_anm=cfg.use_anm, use_cnm=cfg.use_cnm, gamma=cfg.gamma,
                                  lam=cfg.lam, window=w, device="cuda")
        t = torch.randint(0, T, (1,), device="cuda").long().repeat(B)
        a = alphas[t].view(B, 1, 1, 1, 1)
        z_t = a.sqrt() * z0 + (1 - a).sqrt() * noise

        # InstructPix2Pix-style conditioning dropout keeps classifier-free guidance usable
        r = torch.rand(B, device="cuda")
        drop_txt = (r < cfg.cond_dropout) | ((r >= 2 * cfg.cond_dropout) & (r < 3 * cfg.cond_dropout))
        drop_img = (r >= cfg.cond_dropout) & (r < 3 * cfg.cond_dropout)
        # extra image-condition dropout: with I equal to the target video the model could simply copy
        # it; dropping I forces the temporal / camera layers to model the scene video itself
        drop_img = drop_img | (torch.rand(B, device="cuda") < cfg.get("image_cond_dropout", 0.0))
        txt = torch.where(drop_txt.view(B, 1, 1), null.expand(B, -1, -1), text.expand(B, -1, -1))
        cond = cond * (~drop_img).float().view(B, 1, 1, 1, 1)

        with torch.autocast("cuda", dtype=torch.float16):
            pred = ed.predict_noise(z_t, t, cond, txt, kappa[views] if ed.cam_encoder is not None else None)
            loss = F.mse_loss(pred.float(), noise.float())
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
        scaler.step(opt)
        scaler.update()
        if step % 50 == 0:
            msg = f"step {step}/{cfg.max_steps} loss {loss.item():.4f} {(time.time() - t0) / step:.2f}s/it"
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
        if step % cfg.save_every == 0 or step == cfg.max_steps:
            ed.save_finetuned(args.out, {"caption": args.caption, "scene_dir": os.path.abspath(args.scene_dir),
                                         "step": step, "views": names})
    print("done", flush=True)


if __name__ == "__main__":
    main()
