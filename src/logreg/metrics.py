"""Binary metrics; y, predictions and scores each have shape (n,)."""

import numpy as np


def confusion_matrix(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Rows are true labels, columns are predictions, both ordered [0,1]."""
    return np.bincount((2 * np.asarray(y) + pred).astype(int), minlength=4).reshape(2, 2)


def accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.asarray(y) == pred))


def precision(y: np.ndarray, pred: np.ndarray) -> float:
    _, fp, _, tp = confusion_matrix(y, pred).ravel()
    return float(tp / max(tp + fp, 1))


def recall(y: np.ndarray, pred: np.ndarray) -> float:
    _, _, fn, tp = confusion_matrix(y, pred).ravel()
    return float(tp / max(tp + fn, 1))


def specificity(y: np.ndarray, pred: np.ndarray) -> float:
    tn, fp, _, _ = confusion_matrix(y, pred).ravel()
    return float(tn / max(tn + fp, 1))


def f1(y: np.ndarray, pred: np.ndarray) -> float:
    _, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Mann-Whitney AUC using average one-based ranks for tied scores."""
    _, groups, counts = np.unique(p, return_inverse=True, return_counts=True)
    ranks = np.cumsum(counts) - (counts - 1) / 2
    pos = np.asarray(y) == 1
    n = int(pos.sum())
    if n == 0 or n == len(y):
        raise ValueError("ROC AUC requires both classes")
    return float((ranks[groups[pos]].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))


def curves(y: np.ndarray, p: np.ndarray) -> tuple:
    """Descending tied thresholds, FPR, TPR, precision; start at all-negative."""
    order = np.argsort(-p, kind="stable")
    labels = y[order]
    ends = np.r_[np.flatnonzero(np.diff(p[order])), len(p) - 1]
    tp = np.cumsum(labels)[ends]
    fp = ends + 1 - tp
    return (
        np.r_[np.inf, p[order][ends]],
        np.r_[0.0, fp / (len(y) - labels.sum())],
        np.r_[0.0, tp / labels.sum()],
        np.r_[1.0, tp / (ends + 1)],
    )


def pr_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Trapezoidal area of the empirical precision-recall curve."""
    _, _, r, pr = curves(y, p)
    return float(np.trapezoid(pr, r))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    eps = np.finfo(float).eps
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(np.where(y == 1, np.log(p), np.log1p(-p))))


def calibration_curve(y: np.ndarray, p: np.ndarray, bins: int = 10) -> tuple:
    """Observed frequency and mean forecast for each nonempty equal-width bin."""
    groups = np.searchsorted(np.linspace(0, 1, bins + 1)[1:-1], p)
    counts = np.bincount(groups, minlength=bins)
    keep = counts > 0
    return tuple(
        np.bincount(groups, weights=v, minlength=bins)[keep] / counts[keep] for v in (y, p)
    )
