"""Fit four optimizers on identical training rows; compare on validation."""

if __package__:
    from .common import C, save_table, wdbc
else:
    from common import C, save_table, wdbc

import numpy as np
from sklearn.linear_model import LogisticRegression as Reference
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

from logreg.model import LogisticRegression


def reference(X: np.ndarray, y: np.ndarray) -> Reference:
    return Reference(C=C, solver="lbfgs", tol=1e-10, max_iter=10000).fit(X, y)


def compare(parts: tuple, save: bool = True) -> tuple:
    (X, y), (V, v), _ = parts
    ref = reference(X, y)
    rp = ref.predict_proba(V)[:, 1]
    rows = []
    models = {}
    for name in ("sklearn", "newton", "gd", "sgd", "momentum"):
        if name == "sklearn":
            m = ref
        else:
            m = LogisticRegression(solver=name, l2=1 / (C * len(y)), max_iter=6000, tol=1e-10).fit(
                X, y
            )
            models[name] = m
        p = m.predict_proba(V)[:, 1]
        rows.append(
            dict(
                solver=name,
                max_coef_delta=float(np.max(abs(m.coef_ - ref.coef_))),
                intercept=float(np.asarray(m.intercept_).item()),
                intercept_delta=float(abs(np.asarray(m.intercept_) - ref.intercept_).item()),
                max_prob_delta=float(np.max(abs(p - rp))),
                log_loss=log_loss(v, p),
                accuracy=accuracy_score(v, p >= 0.5),
                auc=roc_auc_score(v, p),
            )
        )
    if save:
        save_table("parity.csv", rows)
    return models, rows


if __name__ == "__main__":
    compare(wdbc()[0])
