"""Binary classifier with an unpenalized intercept."""

from typing import Self

import numpy as np

from .losses import sigmoid
from .optimizers import minimize


class LogisticRegression:
    """Fit binary labels (n,) to a dense float64 design (n,d)."""

    def __init__(
        self,
        solver: str = "newton",
        l2: float = 0.0,
        learning_rate: float = 0.1,
        max_iter: int = 1000,
        tol: float = 1e-9,
        batch_size: int = 32,
        seed: int = 42,
        class_weight: dict | str | None = None,
    ):
        if solver not in {"gd", "sgd", "momentum", "newton"}:
            raise ValueError("Unknown solver")
        if (
            not np.isfinite([l2, learning_rate, tol]).all()
            or l2 < 0
            or learning_rate <= 0
            or tol < 0
        ):
            raise ValueError("Invalid optimization parameters")
        if max_iter < 1 or batch_size < 1:
            raise ValueError("Iteration and batch sizes must be positive")
        self.solver, self.l2, self.learning_rate = solver, l2, learning_rate
        self.max_iter, self.tol, self.batch_size = max_iter, tol, batch_size
        self.seed, self.class_weight = seed, class_weight

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> Self:
        """Fit on X (n,d). Sample and class weights multiply before normalization."""
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        if X.ndim != 2 or y.shape != (len(X),) or not np.isfinite(X).all():
            raise ValueError("Expected finite X (n,d) and y (n,)")
        if not np.array_equal(np.unique(y), [0.0, 1.0]):
            raise ValueError("Both binary classes required")
        q = np.ones(len(y)) if sample_weight is None else np.array(sample_weight, dtype=float)
        if q.shape != y.shape or not np.isfinite(q).all() or (q < 0).any():
            raise ValueError("Invalid sample weights")
        cw = self.class_weight
        if cw == "balanced":
            cw = {k: len(y) / (2 * np.sum(y == k)) for k in (0, 1)}
        if cw is not None:
            q *= np.where(y == 1, cw.get(1, 1.0), cw.get(0, 1.0))
        if not np.isfinite(q).all() or (q < 0).any() or min(q[y == 0].sum(), q[y == 1].sum()) <= 0:
            raise ValueError("Each class needs positive weight")
        A = np.column_stack((X, np.ones(len(y))))
        t, self.loss_history_, self.converged_ = minimize(
            A,
            y,
            q / q.sum(),
            self.l2,
            self.solver,
            self.learning_rate,
            self.max_iter,
            self.tol,
            self.batch_size,
            self.seed,
        )
        self.coef_, self.intercept_ = t[:-1], float(t[-1])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probabilities (n,2), ordered 0 then 1."""
        z = np.asarray(X, dtype=float) @ self.coef_ + self.intercept_
        return np.column_stack((sigmoid(-z), sigmoid(z)))

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Threshold positive probabilities to binary labels (n,)."""
        return (self.predict_proba(X)[:, 1] >= threshold).astype(float)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Fraction correctly classified at threshold 0.5."""
        return float(np.mean(self.predict(X) == y))
