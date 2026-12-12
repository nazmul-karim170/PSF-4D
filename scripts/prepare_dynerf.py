"""Prepare a DyNeRF / N3DV scene for PSF-4D.

Creates <out>/<scene>/ in the layout expected by the 4DGaussians loader:
    cam00.mp4 ... camXX.mp4        (symlinks to the original videos)
    camXX/images/0000.png ...      (first --num_frames frames, 1352x1014)
    poses_bounds.npy
    points3D_downsample2.ply       (COLMAP points triangulated with the known poses)

COLMAP is run on CPU (feature extraction, exhaustive matching, point triangulation
with fixed poses). If COLMAP has CUDA, pass --dense to also run patch-match stereo.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GS_DIR = os.path.join(ROOT, "third_party", "4DGaussians")


def extract_frames(video, out_dir, num_frames, size=(1352, 1014)):
    os.makedirs(out_dir, exist_ok=True)
    if len(glob.glob(os.path.join(out_dir, "*.png"))) >= num_frames:
        return
    cap = cv2.VideoCapture(video)
    i = 0
    while i < num_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_LANCZOS4)
        cv2.imwrite(os.path.join(out_dir, "%04d.png" % i), frame)
        i += 1
    cap.release()
    if i < num_frames:
        raise RuntimeError(f"{video}: only {i} frames")


def run(cmd, log):
    print("+", " ".join(cmd), flush=True)
    with open(log, "a") as f:
        subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT)


def sparse_to_ply(sparse_dir, ply_path, max_points=40000):
    from plyfile import PlyData, PlyElement
    pts, cols = [], []
    with open(os.path.join(sparse_dir, "points3D.txt")) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            v = line.split()
            pts.append([float(v[1]), float(v[2]), float(v[3])])
            cols.append([int(v[4]), int(v[5]), int(v[6])])
    pts = np.asarray(pts, np.float32)
    cols = np.asarray(cols, np.uint8)
    if len(pts) > max_points:
        idx = np.random.default_rng(0).choice(len(pts), max_points, replace=False)
        pts, cols = pts[idx], cols[idx]
    dtype = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
             ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    el = np.empty(len(pts), dtype=dtype)
    el["x"], el["y"], el["z"] = pts.T
    el["nx"] = el["ny"] = el["nz"] = 0
    el["red"], el["green"], el["blue"] = cols.T
    PlyData([PlyElement.describe(el, "vertex")]).write(ply_path)
    print(f"wrote {len(pts)} points to {ply_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="original scene dir with camXX.mp4 and poses_bounds.npy")
    ap.add_argument("--out", required=True, help="output scene dir")
    ap.add_argument("--num_frames", type=int, default=60)
    ap.add_argument("--dense", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    shutil.copy(os.path.join(args.src, "poses_bounds.npy"), os.path.join(args.out, "poses_bounds.npy"))
    videos = sorted(glob.glob(os.path.join(args.src, "cam[0-9][0-9].mp4")))
    n_poses = np.load(os.path.join(args.src, "poses_bounds.npy")).shape[0]
    assert len(videos) == n_poses, (len(videos), n_poses)
    for v in videos:
        name = os.path.basename(v)
        link = os.path.join(args.out, name)
        if not os.path.exists(link):
            os.symlink(os.path.abspath(v), link)
        extract_frames(v, os.path.join(args.out, name[:-4], "images"), args.num_frames)

    ply = os.path.join(args.out, "points3D_downsample2.ply")
    if os.path.exists(ply):
        return
    log = os.path.join(args.out, "colmap.log")
    # camera / image text files from known poses (4DGaussians helper)
    run([sys.executable, os.path.join(GS_DIR, "scripts", "llff2colmap.py"), args.out], log)
    cdir = os.path.join(args.out, "colmap")
    shutil.rmtree(cdir, ignore_errors=True)
    os.makedirs(os.path.join(cdir, "sparse", "0"))
    shutil.copytree(os.path.join(args.out, "image_colmap"), os.path.join(cdir, "images"))
    shutil.copytree(os.path.join(args.out, "sparse_"), os.path.join(cdir, "sparse_custom"))
    db = os.path.join(cdir, "database.db")
    run(["colmap", "feature_extractor", "--database_path", db, "--image_path", os.path.join(cdir, "images"),
         "--ImageReader.single_camera", "1", "--SiftExtraction.use_gpu", "0",
         "--SiftExtraction.max_image_size", "1352",
         "--SiftExtraction.max_num_features", "16384"], log)
    run([sys.executable, os.path.join(GS_DIR, "database.py"), "--database_path", db,
         "--txt_path", os.path.join(cdir, "sparse_custom", "cameras.txt")], log)
    run(["colmap", "exhaustive_matcher", "--database_path", db, "--SiftMatching.use_gpu", "0"], log)
    run(["colmap", "point_triangulator", "--database_path", db, "--image_path", os.path.join(cdir, "images"),
         "--input_path", os.path.join(cdir, "sparse_custom"), "--output_path", os.path.join(cdir, "sparse", "0"),
         "--clear_points", "1"], log)
    run(["colmap", "model_converter", "--input_path", os.path.join(cdir, "sparse", "0"),
         "--output_path", os.path.join(cdir, "sparse", "0"), "--output_type", "TXT"], log)
    if args.dense:
        ws = os.path.join(cdir, "dense", "workspace")
        os.makedirs(ws, exist_ok=True)
        run(["colmap", "image_undistorter", "--image_path", os.path.join(cdir, "images"),
             "--input_path", os.path.join(cdir, "sparse", "0"), "--output_path", ws], log)
        run(["colmap", "patch_match_stereo", "--workspace_path", ws], log)
        run(["colmap", "stereo_fusion", "--workspace_path", ws, "--output_path", os.path.join(ws, "fused.ply")], log)
        run([sys.executable, os.path.join(GS_DIR, "scripts", "downsample_point.py"),
             os.path.join(ws, "fused.ply"), ply], log)
    else:
        sparse_to_ply(os.path.join(cdir, "sparse", "0"), ply)


if __name__ == "__main__":
    main()
