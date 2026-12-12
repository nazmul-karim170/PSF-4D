"""Minimal stand-in for the `mmcv.Config` API used by 4DGaussians' train.py/render.py.

mmcv 1.x no longer builds on recent toolchains; mmengine provides the same Config class.
Put `psf4d/compat` on PYTHONPATH when calling 4DGaussians scripts.
"""
from mmengine import Config  # noqa: F401
