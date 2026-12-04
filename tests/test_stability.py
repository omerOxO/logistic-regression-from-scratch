import numpy as np
import pytest

from logreg.losses import gradient, hessian, loss, sigmoid
from logreg.model import LogisticRegression


def test_extreme_logits():
    A = np.column_stack(([-10000.0, 10000.0], [1.0, 1.0]))
    t, q, y = np.array([1.0, 0.0]), np.full(2, 0.5), np.array([1.0, 0.0])
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        np.testing.assert_equal(sigmoid(A @ t), [0.0, 1.0])
        assert loss(A, y, t, q, 0) == 10000
        assert np.isfinite(gradient(A, y, t, q, 0)).all()
        assert np.isfinite(hessian(A, t, q, 0)).all()


@pytest.mark.parametrize("solver", ["gd", "sgd", "momentum", "newton"])
def test_solvers(solver):
    X = np.array([[-2], [-1], [1], [2]])
    y = np.array([0, 0, 1, 1])
    m = LogisticRegression(solver=solver, l2=0.2, batch_size=2).fit(X, y)
    assert m.converged_ and m.score(X, y) == 1
    assert m.loss_history_[-1] < m.loss_history_[0]
