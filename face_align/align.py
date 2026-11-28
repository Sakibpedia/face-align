"""Similarity alignment from facial landmarks using pure NumPy."""

from __future__ import annotations

import numpy as np

CANONICAL = np.array(
    [[0.0, -0.12], [-0.28, -0.05], [0.28, -0.05], [0.0, 0.28]],
    dtype=np.float64,
)

def fit_similarity(src: np.ndarray, dst: np.ndarray = CANONICAL) -> np.ndarray:
    """Fit a 3x3 similarity matrix mapping ``src`` landmarks onto ``dst``."""
    a = np.asarray(src, dtype=np.float64)
    b = np.asarray(dst, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or len(a) < 2:
        raise ValueError("src and dst must match and contain at least two points")
    x, y = a[:, 0], a[:, 1]
    u, v = b[:, 0], b[:, 1]
    m = np.zeros((2 * len(a), 4))
    m[0::2] = np.column_stack([x, -y, np.ones(len(a)), np.zeros(len(a))])
    m[1::2] = np.column_stack([y, x, np.zeros(len(a)), np.ones(len(a))])
    target = np.empty(2 * len(a))
    target[0::2], target[1::2] = u, v
    scale, rotation, tx, ty = np.linalg.lstsq(m, target, rcond=None)[0]
    return np.array([[scale, -rotation, tx], [rotation, scale, ty], [0, 0, 1]])

def warp_affine(image: np.ndarray, matrix: np.ndarray, size=(112, 112)) -> np.ndarray:
    """Sample ``image`` into a square canvas using an inverse affine map."""
    src = np.asarray(image)
    h, w = size
    matrix = np.asarray(matrix, dtype=np.float64)
    inv = np.linalg.inv(matrix)
    yy, xx = np.mgrid[0:h, 0:w]
    coords = np.stack([xx.ravel(), yy.ravel(), np.ones(h * w)])
    mapped = inv @ coords
    sx, sy = mapped[0], mapped[1]
    inside = (sx >= 0) & (sx < src.shape[1]) & (sy >= 0) & (sy < src.shape[0])
    out = np.zeros((h, w) + src.shape[2:], dtype=src.dtype)
    ix, iy = sx[inside].astype(int), sy[inside].astype(int)
    out.reshape(-1, *src.shape[2:])[inside] = src[iy, ix]
    return out

def normalize_face(image, landmarks, size=112):
    """Align ``image`` using four eye/nose/chin landmarks."""
    dst = CANONICAL * (size / 0.4) + size / 2
    matrix = fit_similarity(landmarks, dst)
    return warp_affine(image, matrix, size=(size, size))
