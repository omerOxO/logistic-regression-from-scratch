"""Numerical inputs to the plotting layer, independent of the renderer."""

import numpy as np


def pca_axes(X: np.ndarray) -> np.ndarray:
    """First two right singular vectors (d,2) of centered training rows."""
    return np.linalg.svd(X - X.mean(0), full_matrices=False)[2][:2].T


def mesh(points: np.ndarray) -> tuple:
    """Padded plotting domain for points (n,2), plus flattened scoring rows."""
    lo, hi = points.min(0), points.max(0)
    pad = np.maximum((hi - lo) * 0.08, 0.1)
    x, y = np.meshgrid(*[np.linspace(a, b, 200) for a, b in zip(lo - pad, hi + pad)])
    return x, y, np.column_stack((x.ravel(), y.ravel()))
