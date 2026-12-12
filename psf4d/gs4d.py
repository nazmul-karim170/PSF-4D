"""Thin wrapper around the 4DGaussians backbone (third_party/4DGaussians, Wu et al. CVPR 2024).

Used to (i) render all training views/frames of a 4D Gaussian model and (ii) continue training
the model on edited views (the 4D model update of Fig. 2 / Sec. 3.2).
"""
import math
import os
import sys
from argparse import ArgumentParser
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

GS_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "4DGaussians")
if GS_ROOT not in sys.path:
    sys.path.insert(0, GS_ROOT)

from arguments import ModelHiddenParams, ModelParams, OptimizationParams, PipelineParams  # noqa: E402
from gaussian_renderer import render  # noqa: E402
from scene import GaussianModel, Scene  # noqa: E402
from utils.general_utils import safe_state  # noqa: E402,F401
from utils.graphics_utils import focal2fov, getProjectionMatrix, getWorld2View2  # noqa: E402
from utils.loss_utils import l1_loss, ssim  # noqa: E402
from utils.params_utils import merge_hparams  # noqa: E402


class LightCamera:
    """Image-free camera (same fields as 4DGaussians' Camera) rendered at any resolution."""

    def __init__(self, R, T, focal_full, width, height, time, full_width=1352):
        f = focal_full * width / full_width
        self.R, self.T = R, T
        self.FoVx = focal2fov(f, width)
        self.FoVy = focal2fov(f, height)
        self.image_width, self.image_height = width, height
        self.time = time
        self.znear, self.zfar = 0.01, 100.0
        self.world_view_transform = torch.tensor(getWorld2View2(R, T, np.zeros(3), 1.0)).transpose(0, 1).float()
        proj = getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy).transpose(0, 1)
        self.full_proj_transform = self.world_view_transform.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]


def _load_config(config_path):
    from mmengine import Config
    return Config.fromfile(config_path)


class GS4D:
    def __init__(self, scene_dir: str, model_path: str, config_path: str, load_iteration: int = -1):
        parser = ArgumentParser()
        lp, op, pp, hp = ModelParams(parser), OptimizationParams(parser), PipelineParams(parser), ModelHiddenParams(parser)
        args = parser.parse_args(["-s", scene_dir, "--model_path", model_path])
        args = merge_hparams(args, _load_config(config_path))
        self.dataset, self.opt, self.pipe, self.hyper = lp.extract(args), op.extract(args), pp.extract(args), hp.extract(args)
        self.gaussians = GaussianModel(self.dataset.sh_degree, self.hyper)
        self.scene = Scene(self.dataset, self.gaussians, load_iteration=load_iteration, shuffle=False)
        self.loaded_iter = self.scene.loaded_iter
        bg = [1, 1, 1] if self.dataset.white_background else [0, 0, 0]
        self.background = torch.tensor(bg, dtype=torch.float32, device="cuda")
        self.gaussians.active_sh_degree = self.gaussians.max_sh_degree

        ds = self.scene.getTrainCameras().dataset  # Neural3D_NDC_Dataset
        self.focal_1352 = float(ds.focal[0])
        self.num_views, self.num_frames = ds.cam_number, ds.time_number
        self.poses = [ds.image_poses[v * self.num_frames] for v in range(self.num_views)]
        self.times = [ds.image_times[f] for f in range(self.num_frames)]
        self.image_paths = ds.image_paths
        tds = self.scene.getTestCameras().dataset
        self.test_poses = [tds.image_poses[0]]
        self.test_image_paths = tds.image_paths

    def camera(self, view: int, frame: int, width: int, height: int, test: bool = False) -> LightCamera:
        R, T = (self.test_poses[0] if test else self.poses[view])
        return LightCamera(R, T, self.focal_1352, width, height, self.times[frame])

    @torch.no_grad()
    def render_views(self, width: int, height: int, views: Optional[List[int]] = None, test: bool = False) -> torch.Tensor:
        """Returns [K, F, 3, H, W] in [0, 1]."""
        views = [0] if test else (views if views is not None else list(range(self.num_views)))
        out = torch.zeros(len(views), self.num_frames, 3, height, width)
        for i, v in enumerate(views):
            for f in range(self.num_frames):
                cam = self.camera(v, f, width, height, test)
                img = render(cam, self.gaussians, self.pipe, self.background, stage="fine", cam_type="dynerf")["render"]
                out[i, f] = img.clamp(0, 1).cpu()
        return out

    def train_on_targets(self, targets: torch.Tensor, iterations: int, width: int, height: int,
                         start_iteration: int = 12000, batch_size: Optional[int] = None, lambda_dssim: float = 0.0,
                         log_every: int = 500):
        """Continue fine-stage training on edited views.

        targets: [K, F, 3, h, w] uint8 or float in [0, 1]; resized to (height, width) on the fly.
        """
        g = self.gaussians
        g.spatial_lr_scale = self.scene.cameras_extent
        g.training_setup(self.opt)
        bs = batch_size or self.opt.batch_size
        K, Fn = targets.shape[:2]
        cams = [[self.camera(v, f, width, height) for f in range(Fn)] for v in range(K)]
        # resize all targets once and keep them on the GPU as uint8
        tgt = torch.empty((K, Fn, 3, height, width), dtype=torch.uint8, device="cuda")
        for v in range(K):
            x = targets[v].cuda().float()
            x = x / 255.0 if targets.dtype == torch.uint8 else x
            if x.shape[-2:] != (height, width):
                x = F.interpolate(x, (height, width), mode="bicubic", align_corners=False)
            tgt[v] = (x.clamp(0, 1) * 255).round().to(torch.uint8)
        ema = None
        for it in range(1, iterations + 1):
            g.update_learning_rate(start_iteration + it)
            loss = 0.0
            for _ in range(bs):
                v, f = np.random.randint(K), np.random.randint(Fn)
                img = render(cams[v][f], g, self.pipe, self.background, stage="fine", cam_type="dynerf")["render"]
                gt = tgt[v, f].float() / 255.0
                l = l1_loss(img, gt)
                if lambda_dssim > 0:
                    l = l + lambda_dssim * (1.0 - ssim(img[None], gt[None]))
                loss = loss + l / bs
            if self.hyper.time_smoothness_weight != 0:
                loss = loss + g.compute_regulation(self.hyper.time_smoothness_weight, self.hyper.l1_time_planes,
                                                   self.hyper.plane_tv_weight)
            loss.backward()
            g.optimizer.step()
            g.optimizer.zero_grad(set_to_none=True)
            ema = loss.item() if ema is None else 0.9 * ema + 0.1 * loss.item()
            if log_every and it % log_every == 0:
                print(f"  [4DGS edit] iter {it}/{iterations} loss {ema:.4f}", flush=True)

    def save(self, out_model_path: str, iteration: int):
        path = os.path.join(out_model_path, "point_cloud", f"iteration_{iteration}")
        os.makedirs(path, exist_ok=True)
        self.gaussians.save_ply(os.path.join(path, "point_cloud.ply"))
        self.gaussians.save_deformation(path)
        cfg = os.path.join(self.dataset.model_path, "cfg_args")
        if os.path.exists(cfg) and not os.path.exists(os.path.join(out_model_path, "cfg_args")):
            import shutil
            shutil.copy(cfg, os.path.join(out_model_path, "cfg_args"))
