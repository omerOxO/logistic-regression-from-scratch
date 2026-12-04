"""Objectives on an augmented design A (n, d+1), final column one."""

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Stable probabilities with the same shape as z."""
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + e), e / (1 + e))


def loss(A: np.ndarray, y: np.ndarray, t: np.ndarray, q: np.ndarray, l2: float) -> float:
    """Weighted logistic loss. q (n,) sums to one and t[-1] is the intercept."""
    return float(q @ np.logaddexp(0, (1 - 2 * y) * (A @ t)) + l2 / 2 * (t[:-1] @ t[:-1]))


def gradient(A: np.ndarray, y: np.ndarray, t: np.ndarray, q: np.ndarray, l2: float) -> np.ndarray:
    """Full slope and intercept derivatives (d+1,)."""
    g = A.T @ (q * (sigmoid(A @ t) - y))
    g[:-1] += l2 * t[:-1]
    return g


def hessian(A: np.ndarray, t: np.ndarray, q: np.ndarray, l2: float) -> np.ndarray:
    """Joint curvature (d+1,d+1), including slope-intercept cross terms."""
    z = A @ t
    H = A.T @ ((q * sigmoid(z) * sigmoid(-z))[:, None] * A)
    H[:-1, :-1] += l2 * np.eye(t.size - 1)
    return H
