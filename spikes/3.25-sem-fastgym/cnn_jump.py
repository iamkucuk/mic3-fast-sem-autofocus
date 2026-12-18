"""Shared (numpy-only) definition of the coarse-jump CNN's input frames and preprocessing.

The CNN sees frames acquired at fixed episode-relative focus offsets around the
current setpoint p and regresses the lattice offset (dz, dx, dy) from p to the
optimum. Two variants:

- ``pm2``: 3 frames at p - 2z, p, p + 2z (2 extra acquisitions, same frames as the
  phase-diversity initializer, so the two are compared at equal cost).
- ``p2``: 2 frames at p, p + 2z (1 extra acquisition; DeepFocus-style pair).

Training (``colab_train_cnn.py``) and local inference (``experiments.py``) both
call ``preprocess`` so the two cannot drift apart.
"""

from __future__ import annotations

import numpy as np

CROP = 320
VARIANTS: dict[str, tuple[int, ...]] = {"pm2": (-2, 0, 2), "p2": (0, 2)}


def preprocess(frames: list[np.ndarray], crop: int = CROP, top: int | None = None, left: int | None = None) -> np.ndarray:
    """Stack uint8 frames -> float32 (C, crop, crop), jointly standardised (one mean/std for all frames).

    A joint (not per-frame) standardisation keeps the contrast loss between frames,
    which is the defocus signal.
    """
    x = np.stack([np.asarray(f, dtype=np.float32) for f in frames])
    h, w = x.shape[1:]
    if top is None:
        top = (h - crop) // 2
    if left is None:
        left = (w - crop) // 2
    x = x[:, top:top + crop, left:left + crop]
    return ((x - x.mean()) / (x.std() + 1.0)).astype(np.float32)
