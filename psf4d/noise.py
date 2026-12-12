"""Progressive noise sampling (Sec. 3.1 and 3.2.1).

Latent video tensors use the layout [K, C, F, H, W]: K views, C latent channels, F frames.
A video of F frames is split into n = ceil(F / w) windows of w frames.

* Auto-regressive noise model (ANM, Eq. 2): one Gaussian sample per window, correlated
  over windows by an AR(1) process,
      eps_i = gamma * eps_{i-1} + sqrt(1 - gamma^2) * eta_i,   eta_i ~ N(0, I),
  and shared by all w frames of window i.
* Cross-view noise model (CNM, Eq. 3): for window i of every view k,
      eps_hat_k^i = eps_shared^i + sqrt(1 - lambda) * eps_k^i,   eps_shared^i ~ N(0, lambda I),
  where eps_k^i is the ANM noise of view k and eps_shared^i is common to all views.

Both models keep unit marginal variance, so the result is a valid diffusion noise sample.
"""
from typing import Optional

import torch


def _windows(num_frames: int, window: int):
    n = (num_frames + window - 1) // window
    return n, [min(window, num_frames - i * window) for i in range(n)]


def iid_noise(shape, generator: Optional[torch.Generator] = None, device="cpu", dtype=torch.float32):
    return torch.randn(shape, generator=generator, device=device, dtype=dtype)


def anm_noise(shape, gamma: float = 0.65, window: int = 4, generator: Optional[torch.Generator] = None,
              device="cpu", dtype=torch.float32) -> torch.Tensor:
    """Auto-regressive noise, Eq. (2). shape = [K, C, F, H, W]; each view gets its own AR chain."""
    K, C, F, H, W = shape
    n, sizes = _windows(F, window)
    eps = torch.randn((K, C, H, W), generator=generator, device=device, dtype=dtype)
    chunks = []
    for i in range(n):
        if i > 0:
            eta = torch.randn((K, C, H, W), generator=generator, device=device, dtype=dtype)
            eps = gamma * eps + (1.0 - gamma ** 2) ** 0.5 * eta
        chunks.append(eps.unsqueeze(2).expand(K, C, sizes[i], H, W))
    return torch.cat(chunks, dim=2).contiguous()


def cnm_noise(view_noise: torch.Tensor, lam: float = 0.7, window: int = 4,
              generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Cross-view noise, Eq. (3), applied on top of per-view noise [K, C, F, H, W]."""
    K, C, F, H, W = view_noise.shape
    n, sizes = _windows(F, window)
    shared = []
    for i in range(n):
        s = torch.randn((1, C, H, W), generator=generator, device=view_noise.device, dtype=view_noise.dtype)
        shared.append((lam ** 0.5) * s.unsqueeze(2).expand(1, C, sizes[i], H, W))
    shared = torch.cat(shared, dim=2)
    return shared + (1.0 - lam) ** 0.5 * view_noise


def progressive_noise(shape, use_anm: bool = True, use_cnm: bool = True, gamma: float = 0.65,
                      lam: float = 0.7, window: int = 4, generator: Optional[torch.Generator] = None,
                      device="cpu", dtype=torch.float32) -> torch.Tensor:
    """Noise used for both fine-tuning (Eq. 5) and editing: ANM per view, then CNM across views.

    use_anm=False replaces ANM by i.i.d. per-frame noise (ablation 'w/o ANM');
    use_cnm=False skips the shared component (ablation 'w/o CNM').
    """
    if use_anm:
        eps = anm_noise(shape, gamma, window, generator, device, dtype)
    else:
        eps = iid_noise(shape, generator, device, dtype)
    if use_cnm:
        eps = cnm_noise(eps, lam, window, generator)
    return eps
