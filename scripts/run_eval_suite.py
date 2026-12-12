"""Run the full DyNeRF evaluation: (reconstruct ->) fine-tune T2V per scene -> edit -> evaluate.

Every step is skipped when its output exists, so the script can be re-run / split across GPUs:
    python scripts/run_eval_suite.py --data ../data/dynerf --runs ../runs --variants full wo_anm
"""
import argparse
import json
import os
import subprocess
import sys

from omegaconf import OmegaConf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sh(cmd, log):
    print("+", " ".join(cmd), flush=True)
    with open(log, "a") as f:
        r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        print(f"FAILED ({r.returncode}); see {log}", flush=True)
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="configs/prompts/dynerf_eval.yaml")
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--variants", nargs="+", default=["full", "wo_anm", "wo_cnm", "wo_vpe"])
    ap.add_argument("--edits", nargs="*", default=None, help="subset of edit ids")
    ap.add_argument("--edit_config", default="configs/edit.yaml")
    ap.add_argument("--tag", default="", help="suffix for the edit output dirs (tuning runs)")
    ap.add_argument("--rerun_incomplete", action="store_true", help="redo runs that started but did not finish")
    ap.add_argument("overrides", nargs="*", help="key=value overrides passed to edit_4d.py")
    args = ap.parse_args()
    P = OmegaConf.load(os.path.join(ROOT, args.prompts))
    D = P.get("scene_defaults", {})
    scene_over = list(D.get("overrides", []))
    ft_over = list(D.get("finetune_overrides", []))
    recon_cfg = D.get("recon_config", "configs/4dgs/dynerf.py")
    data, runs = os.path.abspath(args.data), os.path.abspath(args.runs)
    os.makedirs(os.path.join(runs, "logs"), exist_ok=True)
    py = sys.executable
    for e in P.edits:
        if args.edits and e.id not in args.edits:
            continue
        scene_dir = os.path.join(data, e.scene)
        recon = os.path.join(runs, "recon", e.scene)
        if not os.path.isdir(os.path.join(recon, "point_cloud", "iteration_2000")):
            if not sh(["bash", "scripts/reconstruct.sh", scene_dir, recon, recon_cfg],
                      os.path.join(runs, "logs", f"recon_{e.scene}.log")):
                continue
        ft_cfg = OmegaConf.load(os.path.join(ROOT, "configs/finetune.yaml"))
        for variant in args.variants:
            cam = variant != "wo_vpe"
            t2v = os.path.join(runs, "t2v", e.scene + ("" if cam else "_nocam"))
            if not cam and not ft_cfg.trainable_modules:
                t2v = "none"  # nothing but the camera encoder is adapted: w/o VPE = un-adapted editor
            elif not os.path.exists(os.path.join(t2v, "unet_trainable.pt")) or \
                    json.load(open(os.path.join(t2v, "psf4d_t2v.json"))).get("step", 0) < ft_cfg.max_steps:
                ok = sh([py, "scripts/finetune_t2v.py", "--scene_dir", scene_dir, "--caption", P.scenes[e.scene].caption,
                         "--out", t2v, f"use_camera={str(cam).lower()}"] + ft_over,
                        os.path.join(runs, "logs", f"t2v_{os.path.basename(t2v)}.log"))
                if not ok:
                    continue
            out = os.path.join(runs, "edits", f"{e.id}_{variant}{args.tag}")
            if os.path.exists(os.path.join(out, "edit_config.yaml")) and not os.path.exists(os.path.join(out, "final.pt")) \
                    and not args.rerun_incomplete:
                print(f"skip {out}: in progress in another worker (use --rerun_incomplete to redo)", flush=True)
                continue
            if not os.path.exists(os.path.join(out, "final.pt")):
                ok = sh([py, "scripts/edit_4d.py", "--config", args.edit_config, "--scene_dir", scene_dir,
                         "--recon", recon, "--t2v", t2v, "--prompt", e.instruction, "--out", out,
                         "--variant", variant] + scene_over + args.overrides,
                        os.path.join(runs, "logs", f"edit_{e.id}_{variant}{args.tag}.log"))
                if not ok:
                    continue
            if not os.path.exists(os.path.join(out, "metrics_final.json")):
                sh([py, "scripts/evaluate.py", "--run_dir", out, "--target_text", e.target_text],
                   os.path.join(runs, "logs", f"eval_{e.id}_{variant}{args.tag}.log"))
            if variant == "full" and os.path.exists(os.path.join(out, "stage_l0.pt")) and \
                    not os.path.exists(os.path.join(out, "metrics_l0.json")):
                # w/o VCR (L = 0) is the l = 0 stage of the full run
                sh([py, "scripts/evaluate.py", "--run_dir", out, "--target_text", e.target_text, "--stage", "l0"],
                   os.path.join(runs, "logs", f"eval_{e.id}_{variant}{args.tag}_l0.log"))


if __name__ == "__main__":
    main()
