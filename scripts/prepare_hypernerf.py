"""Prepare a HyperNeRF scene (google/hypernerf v0.1 release) for PSF-4D / 4DGaussians.

The release ships `points.npy` (scene points in the camera coordinate frame). This writes them to
`points3D_downsample2.ply`, the initial point cloud read by 4DGaussians' Nerfies/HyperNeRF loader.
"""
import argparse
import os

import numpy as np
from plyfile import PlyData, PlyElement


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_dir", required=True, help="unzipped scene (dataset.json, camera/, rgb/, points.npy)")
    ap.add_argument("--max_points", type=int, default=40000)
    args = ap.parse_args()
    pts = np.load(os.path.join(args.scene_dir, "points.npy")).astype(np.float32)
    if len(pts) > args.max_points:
        pts = pts[np.random.default_rng(0).choice(len(pts), args.max_points, replace=False)]
    dtype = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
             ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    el = np.zeros(len(pts), dtype=dtype)
    el["x"], el["y"], el["z"] = pts.T
    el["red"] = el["green"] = el["blue"] = 128
    out = os.path.join(args.scene_dir, "points3D_downsample2.ply")
    PlyData([PlyElement.describe(el, "vertex")]).write(out)
    print(f"wrote {len(pts)} points to {out}")


if __name__ == "__main__":
    main()
