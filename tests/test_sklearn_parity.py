import numpy as np
from sklearn.linear_model import LogisticRegression as Reference

from logreg.model import LogisticRegression
from scripts.common import wdbc
from scripts.compare_sklearn import compare


def test_parity():
    models, rows = compare(wdbc()[0], save=False)
    for row in rows[1:]:
        limit = 1e-6 if row["solver"] == "newton" else 1e-3
        assert models[row["solver"]].converged_
        assert max(row[k] for k in ("max_coef_delta", "intercept_delta", "max_prob_delta")) < limit


def test_combined_weights():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(100, 4))
    y = rng.integers(2, size=100)
    weights = rng.uniform(0.2, 2, 100)
    cw = {0: 1.0, 1: 2.0}
    total = weights @ np.where(y, 2.0, 1.0)
    model = LogisticRegression(l2=1 / total, class_weight=cw).fit(X, y, weights)
    ref = Reference(C=1.0, tol=1e-10, class_weight=cw, max_iter=10000).fit(
        X, y, sample_weight=weights
    )
    np.testing.assert_allclose(model.predict_proba(X), ref.predict_proba(X), atol=1e-7, rtol=0)
