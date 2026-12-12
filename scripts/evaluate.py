"""Compute FVD / FID / CLIP-S / PSNR / SSIM / LPIPS for one edited scene (output of edit_4d.py)."""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from psf4d import metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--target_text", required=True, help="text description of the edited scene (CLIP-S)")
    ap.add_argument("--stage", default="final", choices=["final", "l0"])
    ap.add_argument("--i3d", default=None, help="path to i3d_torchscript.pt (downloaded if missing)")
    args = ap.parse_args()
    d = torch.load(os.path.join(args.run_dir, "final.pt" if args.stage == "final" else "stage_l0.pt"))
    renders, targets = d["renders"], d["targets"]
    p, s, l = metrics.psnr_ssim_lpips(renders, targets)
    res = {
        "FVD": metrics.fvd(renders, targets, i3d_path=args.i3d),
        "FID": metrics.fid(renders, targets),
        "CLIP-S": metrics.clip_score(renders, args.target_text, stride=2),
        "PSNR": p, "SSIM": s, "LPIPS": l,
        "target_text": args.target_text, "stage": args.stage,
    }
    orig = os.path.join(args.run_dir, "renders_orig.pt")
    if os.path.exists(orig):  # auxiliary: how far the edited 4D model moved from the unedited one
        p0, s0, l0 = metrics.psnr_ssim_lpips(renders, torch.load(orig))
        res.update({"PSNR_vs_orig": p0, "SSIM_vs_orig": s0, "LPIPS_vs_orig": l0})
    out = os.path.join(args.run_dir, f"metrics_{args.stage}.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
