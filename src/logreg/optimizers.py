"""Iterative solvers for the same weighted mean objective."""

import numpy as np

from .losses import gradient, hessian, loss, sigmoid


def minimize(
    A: np.ndarray,
    y: np.ndarray,
    q: np.ndarray,
    l2: float,
    solver: str,
    lr: float,
    epochs: int,
    tol: float,
    batch: int,
    seed: int,
) -> tuple:
    """Return parameters (d+1,), full objective history, and convergence flag."""
    t = np.zeros(A.shape[1])
    velocity = np.zeros_like(t)
    rng = np.random.default_rng(seed)
    history = [loss(A, y, t, q, l2)]
    for _ in range(epochs):
        g = gradient(A, y, t, q, l2)
        if np.linalg.norm(g, np.inf) <= tol:
            return t, history, True
        if solver == "newton":
            direction = np.linalg.lstsq(hessian(A, t, q, l2), g, rcond=None)[0]
            step = 1.0
            while step > 1e-12 and loss(A, y, t - step * direction, q, l2) > history[-1] + 1e-15:
                step *= 0.5
            t -= step * direction
        elif solver == "sgd":
            # SVRG mini-batch updates: the anchor gradient cancels sampling noise
            # near the minimizer, allowing deterministic parity at finite time.
            anchor = t.copy()
            base = sigmoid(A @ anchor)
            order = rng.permutation(len(y))
            for start in range(0, len(y), batch):
                ix = order[start : start + batch]
                rows = A[ix]
                correction = rows.T @ (q[ix] * (sigmoid(rows @ t) - base[ix])) * (len(y) / len(ix))
                correction[:-1] += l2 * (t[:-1] - anchor[:-1])
                t -= lr * (g + correction)
        elif solver == "momentum":
            velocity = 0.9 * velocity + g
            t -= lr * velocity
        else:
            t -= lr * g
        history.append(loss(A, y, t, q, l2))
    return t, history, bool(np.linalg.norm(gradient(A, y, t, q, l2), np.inf) <= tol)
