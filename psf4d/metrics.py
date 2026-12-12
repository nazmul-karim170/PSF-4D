"""Evaluation metrics of Tables 1-2: FVD, FID, CLIP-S, PSNR, SSIM, LPIPS.

Protocol: the edited dataset (the edited views the final 4D model is trained on) is compared with
the renderings of the edited 4D model at the same cameras/times (FVD, FID, PSNR, SSIM, LPIPS);
CLIP-S is the CLIP cosine similarity between the renderings and the text description of the edit.
"""
import os
import tempfile
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

I3D_URL = "https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt?dl=1"


def _as_float(x):  # uint8 [...,3,H,W] -> float [0,1]
    return x.float() / 255.0 if x.dtype == torch.uint8 else x.float()


@torch.no_grad()
def psnr_ssim_lpips(pred_u8, gt_u8, device="cuda", batch=32):
    from pytorch_msssim import ssim
    import lpips
    net = lpips.LPIPS(net="alex", verbose=False).to(device)
    pred, gt = pred_u8.flatten(0, 1), gt_u8.flatten(0, 1)
    ps, ss, ls = [], [], []
    for i in range(0, pred.shape[0], batch):
        p = _as_float(pred[i:i + batch]).to(device)
        g = _as_float(gt[i:i + batch]).to(device)
        mse = ((p - g) ** 2).flatten(1).mean(1)
        ps.append(10 * torch.log10(1.0 / mse.clamp_min(1e-10)))
        ss.append(ssim(p, g, data_range=1.0, size_average=False))
        ls.append(net(p * 2 - 1, g * 2 - 1).flatten())
    return torch.cat(ps).mean().item(), torch.cat(ss).mean().item(), torch.cat(ls).mean().item()


def _dump(frames_u8, d):
    os.makedirs(d, exist_ok=True)
    for i, f in enumerate(frames_u8.flatten(0, 1)):
        Image.fromarray(f.permute(1, 2, 0).numpy()).save(os.path.join(d, f"{i:05d}.png"))


def fid(pred_u8, gt_u8, device="cuda"):
    """Clean-FID Inception features; Frechet distance with the real part of sqrtm (the covariances
    of ~1k frames are rank deficient in 2048-D, which clean-fid's strict check rejects)."""
    from cleanfid import fid as cfid
    from cleanfid.features import build_feature_extractor
    model = build_feature_extractor("clean", torch.device(device))
    feats = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, x in (("a", pred_u8), ("b", gt_u8)):
            _dump(x, os.path.join(tmp, name))
            feats.append(cfid.get_folder_features(os.path.join(tmp, name), model, num_workers=4, mode="clean",
                                                  device=torch.device(device), verbose=False))
    return frechet(feats[0].astype(np.float64), feats[1].astype(np.float64))


_I3D = None


def _i3d(device, path: Optional[str] = None):
    global _I3D
    if _I3D is None:
        path = path or os.path.join(os.path.expanduser("~"), ".cache", "psf4d", "i3d_torchscript.pt")
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.hub.download_url_to_file(I3D_URL, path)
        _I3D = torch.jit.load(path).eval().to(device)
    return _I3D


@torch.no_grad()
def i3d_features(videos_u8, device="cuda", clip_len=16, i3d_path=None):
    """videos [K,F,3,H,W] uint8 -> features of all non-overlapping clip_len-frame clips."""
    model = _i3d(device, i3d_path)
    feats = []
    for v in videos_u8:
        for s in range(0, v.shape[0] - clip_len + 1, clip_len):
            clip = _as_float(v[s:s + clip_len]).to(device)
            clip = F.interpolate(clip, size=(224, 224), mode="bilinear", align_corners=False)
            clip = clip.permute(1, 0, 2, 3).unsqueeze(0) * 2 - 1  # [1,3,T,224,224] in [-1,1]
            feats.append(model(clip, rescale=False, resize=False, return_features=True).cpu())
    return torch.cat(feats).double().numpy()


def _sqrtm_psd(m):
    w, v = np.linalg.eigh((m + m.T) / 2)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.T


def frechet(f1, f2):
    """Frechet distance between Gaussians fitted to two feature sets.

    tr(sqrt(S1 S2)) is computed as tr(sqrt(A S2 A)) with A = S1^(1/2), which stays real and stable
    when the covariances are rank deficient (fewer samples than feature dimensions)."""
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    a = _sqrtm_psd(s1)
    w = np.linalg.eigvalsh(a @ s2 @ a)
    tr_covmean = np.sqrt(np.clip(w, 0, None)).sum()
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * tr_covmean)


def fvd(pred_u8, gt_u8, device="cuda", i3d_path=None):
    return frechet(i3d_features(pred_u8, device, i3d_path=i3d_path), i3d_features(gt_u8, device, i3d_path=i3d_path))


@torch.no_grad()
def clip_score(frames_u8, text, device="cuda", model_name="openai/clip-vit-large-patch14", batch=64, stride=1):
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(model_name).to(device).eval()
    proc = CLIPProcessor.from_pretrained(model_name)
    t = proc(text=[text], return_tensors="pt", padding=True).to(device)
    tf = F.normalize(model.get_text_features(**t), dim=-1)
    frames = frames_u8.flatten(0, 1)[::stride]
    sims = []
    for i in range(0, frames.shape[0], batch):
        imgs = [Image.fromarray(f.permute(1, 2, 0).numpy()) for f in frames[i:i + batch]]
        px = proc(images=imgs, return_tensors="pt").to(device)
        imf = F.normalize(model.get_image_features(**px), dim=-1)
        sims.append((imf @ tf.T).squeeze(-1).cpu())
    return torch.cat(sims).mean().item()
