"""Average the per-edit metrics of run_eval_suite.py into a Table-2 style summary."""
import argparse
import glob
import json
import os

from omegaconf import OmegaConf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = ["FVD", "FID", "CLIP-S", "PSNR", "SSIM", "LPIPS"]
ROWS = [("PSF-4D w/o VCR", "full", "l0"), ("PSF-4D w/o CNM", "wo_cnm", "final"),
        ("PSF-4D w/o ANM", "wo_anm", "final"), ("PSF-4D w/o VPE", "wo_vpe", "final"),
        ("PSF-4D", "full", "final")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--prompts", default="configs/prompts/dynerf_eval.yaml")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=None, help="write the summary as JSON")
    args = ap.parse_args()
    edits = [e.id for e in OmegaConf.load(os.path.join(ROOT, args.prompts)).edits]
    summary = {}
    print("| Method | n | " + " | ".join(METRICS) + " |")
    print("|---|---|" + "---|" * len(METRICS))
    for name, variant, stage in ROWS:
        vals = {m: [] for m in METRICS}
        n = 0
        for e in edits:
            f = os.path.join(args.runs, "edits", f"{e}_{variant}{args.tag}", f"metrics_{stage}.json")
            if not os.path.exists(f):
                continue
            d = json.load(open(f))
            n += 1
            for m in METRICS:
                vals[m].append(d[m])
        if n == 0:
            continue
        mean = {m: sum(v) / len(v) for m, v in vals.items()}
        summary[name] = {"n": n, **mean}
        fmt = {"FVD": "{:.1f}", "FID": "{:.2f}", "CLIP-S": "{:.4f}", "PSNR": "{:.2f}", "SSIM": "{:.3f}", "LPIPS": "{:.3f}"}
        print(f"| {name} | {n} | " + " | ".join(fmt[m].format(mean[m]) for m in METRICS) + " |")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
