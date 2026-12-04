import numpy as np
import pytest
from sklearn import metrics as ref
from sklearn.calibration import calibration_curve

from logreg import metrics as m


@pytest.mark.parametrize("constant", [False, True])
def test_metrics(constant):
    rng = np.random.default_rng(42)
    y = rng.integers(2, size=80).astype(float)
    p = np.full(len(y), 0.3) if constant else np.round(rng.random(len(y)), 1)
    pred = p >= 0.5
    np.testing.assert_equal(m.confusion_matrix(y, pred), ref.confusion_matrix(y, pred))
    pr, r, _ = ref.precision_recall_curve(y, p)
    for actual, expected in [
        (m.accuracy(y, pred), ref.accuracy_score(y, pred)),
        (m.precision(y, pred), ref.precision_score(y, pred, zero_division=0)),
        (m.recall(y, pred), ref.recall_score(y, pred)),
        (m.specificity(y, pred), ref.recall_score(y, pred, pos_label=0)),
        (m.f1(y, pred), ref.f1_score(y, pred)),
        (m.roc_auc(y, p), ref.roc_auc_score(y, p)),
        (m.pr_auc(y, p), ref.auc(r, pr)),
        (m.brier(y, p), ref.brier_score_loss(y, p)),
        (m.log_loss(y, p), ref.log_loss(y, p)),
    ]:
        assert actual == pytest.approx(expected, abs=1e-14, rel=0)
    np.testing.assert_allclose(m.calibration_curve(y, p), calibration_curve(y, p, n_bins=10))
