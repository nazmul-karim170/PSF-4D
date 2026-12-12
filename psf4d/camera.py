"""View-aware position encoding (Sec. 3.2.3).

The absolute extrinsics kappa in R^{K x 16} (flattened 4x4 camera-to-world matrices) are encoded
by a 2-layer MLP (parameters Phi) and added to the UNet time embedding as a residual. The
output layer is zero-initialised so that fine-tuning starts from the pre-trained model.
"""
import numpy as np
import torch
from torch import nn


class CameraEncoder(nn.Module):
    def __init__(self, in_dim: int = 16, emb_dim: int = 1280):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, kappa: torch.Tensor) -> torch.Tensor:
        return self.net(kappa)


def extrinsics_from_RT(R: np.ndarray, T: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """4DGaussians stores the world-to-camera transform as (R^T, T). Return flattened c2w (16,)."""
    w2c = np.eye(4)
    w2c[:3, :3] = R.T
    w2c[:3, 3] = T
    c2w = np.linalg.inv(w2c)
    c2w[:3, 3] *= scale
    return c2w.reshape(-1).astype(np.float32)


def normalized_extrinsics(Rs, Ts) -> np.ndarray:
    """Flattened c2w matrices for all views, with camera centres scaled to unit max radius."""
    kap = np.stack([extrinsics_from_RT(R, T) for R, T in zip(Rs, Ts)])
    centers = kap.reshape(-1, 4, 4)[:, :3, 3]
    s = 1.0 / max(np.linalg.norm(centers - centers.mean(0), axis=1).max(), 1e-6)
    out = kap.reshape(-1, 4, 4).copy()
    out[:, :3, 3] = (centers - centers.mean(0)) * s
    return out.reshape(-1, 16).astype(np.float32)
