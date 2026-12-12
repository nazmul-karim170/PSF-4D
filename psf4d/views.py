"""Pseudo-views of a prepared 4D scene (Sec. 3: a 4D scene is K pseudo-views, each an F-frame video).

* DyNeRF / N3DV (multi-camera): every training camera is one view (cam00 is held out, as in
  4DGaussians); its frames form the video.
* HyperNeRF / Nerfies (monocular): the training sequence is cut into K consecutive segments of
  `segment_len` frames; each segment is one pseudo-view (camera of its middle frame for kappa).

Poses, field of view and times are computed exactly as the 4DGaussians loaders do, so renders of a
4DGaussians model line up with the frames.
"""
import glob
import math
import os
import sys

import numpy as np
import torch
from PIL import Image

from .camera import normalized_extrinsics

GS_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "4DGaussians")


def focal2fov(focal, pixels):
    return 2 * math.atan(pixels / (2 * focal))


def dynerf_poses(scene_dir):
    """(R, T) per camera exactly as 4DGaussians' Neural3D_NDC_Dataset computes them."""
    poses_arr = np.load(os.path.join(scene_dir, "poses_bounds.npy"))
    poses = poses_arr[:, :-2].reshape([-1, 3, 5])
    poses = np.concatenate([poses[..., 1:2], -poses[..., :1], poses[..., 2:4]], -1)
    out = []
    for pose in poses:
        R = pose[:3, :3]
        R = -R
        R[:, 0] = -R[:, 0]
        T = -pose[:3, 3].dot(R)
        out.append((R, T))
    return out


class SceneViews:
    def __init__(self, scene_dir, segment_len=24, num_frames=None, eval_index=0):
        self.scene_dir = scene_dir
        if os.path.exists(os.path.join(scene_dir, "poses_bounds.npy")):
            self._init_dynerf(scene_dir, num_frames, eval_index)
        elif os.path.exists(os.path.join(scene_dir, "dataset.json")):
            self._init_nerfies(scene_dir, segment_len, num_frames)
        else:
            raise ValueError(f"unknown scene layout: {scene_dir}")
        self.num_views, self.num_frames = len(self.views), len(self.views[0])
        mid = [v[len(v) // 2] for v in self.views]
        self.kappa = torch.from_numpy(normalized_extrinsics([m["R"] for m in mid], [m["T"] for m in mid]))

    # each frame: dict(path, R, T, fovx, fovy, time)
    def _init_dynerf(self, scene_dir, num_frames, eval_index):
        self.kind = "dynerf"
        cams = sorted(d for d in glob.glob(os.path.join(scene_dir, "cam[0-9][0-9]")) if os.path.isdir(d))
        poses = dynerf_poses(scene_dir)
        assert len(cams) == len(poses)
        pb = np.load(os.path.join(scene_dir, "poses_bounds.npy"))
        focal = pb[0, :15].reshape(3, 5)[2, 4] / 2.0  # 4DGaussians renders DyNeRF at 1352x1014
        fovx, fovy = focal2fov(focal, 1352), focal2fov(focal, 1014)

        def frames_of(i):
            paths = sorted(glob.glob(os.path.join(cams[i], "images", "*.png")))
            paths = paths[:num_frames] if num_frames else paths
            R, T = poses[i]
            return [dict(path=p, R=R, T=T, fovx=fovx, fovy=fovy, time=j / 300.0) for j, p in enumerate(paths)]

        self.views = [frames_of(i) for i in range(len(cams)) if i != eval_index]
        self.view_names = [os.path.basename(cams[i]) for i in range(len(cams)) if i != eval_index]
        self.test_views = [frames_of(eval_index)]

    def _init_nerfies(self, scene_dir, segment_len, num_frames):
        self.kind = "nerfies"
        if GS_ROOT not in sys.path:
            sys.path.insert(0, GS_ROOT)
        from scene.hyper_loader import Load_hyper_data
        ds = Load_hyper_data(scene_dir, 0.5, False, split="train")

        def frame(i):
            cam = ds.all_cam_params[i]
            R = cam.orientation.T
            T = -cam.position @ R
            return dict(path=ds.all_img[i], R=R, T=T, fovx=focal2fov(cam.focal_length, ds.w),
                        fovy=focal2fov(cam.focal_length, ds.h), time=ds.all_time[i])

        ids = list(ds.i_train)[:num_frames] if num_frames else list(ds.i_train)
        K = len(ids) // segment_len
        self.views = [[frame(i) for i in ids[k * segment_len:(k + 1) * segment_len]] for k in range(K)]
        self.view_names = [f"seg{k:02d}" for k in range(K)]
        test_ids = [i for i in ds.i_test if i < len(ds.all_img)][:segment_len]
        self.test_views = [[frame(i) for i in test_ids]] if test_ids else []
        self.image_size = (ds.w, ds.h)

    def load_frames(self, width, height):
        """uint8 [K, F, 3, H, W]"""
        out = torch.zeros(self.num_views, self.num_frames, 3, height, width, dtype=torch.uint8)
        for k, v in enumerate(self.views):
            for f, fr in enumerate(v):
                img = Image.open(fr["path"]).convert("RGB").resize((width, height), Image.BICUBIC)
                out[k, f] = torch.from_numpy(np.asarray(img)).permute(2, 0, 1)
        return out


def load_scene_views(scene_dir, width=512, height=384, num_frames=None, segment_len=24):
    """Returns frames [K, F, 3, H, W] uint8, kappa [K, 16] and the view names."""
    sv = SceneViews(scene_dir, segment_len=segment_len, num_frames=num_frames)
    return sv.load_frames(width, height), sv.kappa, sv.view_names


def scene_kappa(scene_dir, segment_len=24, num_frames=None):
    return SceneViews(scene_dir, segment_len=segment_len, num_frames=num_frames).kappa
