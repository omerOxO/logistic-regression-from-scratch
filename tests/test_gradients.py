"""Centered finite differences on every parameter, including the intercept."""

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer

from logreg.losses import gradient, hessian, loss


def errors(case: str, mutate: bool = False) -> tuple[float, float]:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(90, 6))
    y = rng.integers(2, size=len(X)).astype(float)
    if case == "real":
        from logreg.data import stratified_split

        X, y = load_breast_cancer(return_X_y=True)
        train, _, _ = stratified_split(y)
        X, y = X[train], 1.0 - y[train]
        X = (X - X.mean(0)) / X.std(0)
    A = np.column_stack((X, np.ones(len(y))))
    t = rng.normal(0, 0.1, A.shape[1])
    q = rng.uniform(0.2, 2, len(y)) if case == "weighted" else np.ones(len(y))
    q /= q.sum()
    l2 = 0.13 if case in {"regularized", "weighted"} else 0.0
    h = 1e-5
    steps = h * np.eye(len(t))
    g = gradient(A, y, t, q, l2)
    if mutate:
        g[-1] *= -1
    ng = np.array([(loss(A, y, t + s, q, l2) - loss(A, y, t - s, q, l2)) / (2 * h) for s in steps])
    nh = np.column_stack(
        [(gradient(A, y, t + s, q, l2) - gradient(A, y, t - s, q, l2)) / (2 * h) for s in steps]
    )

    def maximum(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.max(abs(a - b) / np.maximum(np.maximum(abs(a), abs(b)), 1e-12)))

    return maximum(g, ng), maximum(hessian(A, t, q, l2), nh)


@pytest.mark.parametrize("case", ["random", "regularized", "weighted", "real"])
def test_derivatives(case):
    assert max(errors(case)) < 1e-6


def test_mutant_is_rejected():
    with pytest.raises(AssertionError):
        assert errors("weighted", mutate=True)[0] < 1e-6
