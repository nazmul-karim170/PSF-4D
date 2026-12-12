"""Loading of the multi-view videos of a prepared scene (layout of scripts/prepare_dynerf.py)."""
import glob
import os

import numpy as np
import torch
from PIL import Image

from .camera import normalized_extrinsics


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


def load_scene_views(scene_dir, width=512, height=384, eval_index=0, num_frames=None):
    """Returns frames [K, F, 3, H, W] uint8, kappa [K, 16] and the camera names of the training views."""
    cams = sorted(d for d in glob.glob(os.path.join(scene_dir, "cam[0-9][0-9]")) if os.path.isdir(d))
    poses = dynerf_poses(scene_dir)
    assert len(cams) == len(poses)
    keep = [i for i in range(len(cams)) if i != eval_index]
    videos = []
    for i in keep:
        paths = sorted(glob.glob(os.path.join(cams[i], "images", "*.png")))
        if num_frames:
            paths = paths[:num_frames]
        frames = [np.asarray(Image.open(p).convert("RGB").resize((width, height), Image.BICUBIC)) for p in paths]
        videos.append(torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2))
    kappa = normalized_extrinsics([poses[i][0] for i in keep], [poses[i][1] for i in keep])
    return torch.stack(videos), torch.from_numpy(kappa), [os.path.basename(cams[i]) for i in keep]


def scene_kappa(scene_dir, eval_index=0):
    """Normalised flattened c2w extrinsics [K, 16] of the training views (same order as load_scene_views)."""
    poses = dynerf_poses(scene_dir)
    keep = [i for i in range(len(poses)) if i != eval_index]
    return torch.from_numpy(normalized_extrinsics([poses[i][0] for i in keep], [poses[i][1] for i in keep]))
