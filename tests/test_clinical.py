import numpy as np

from scripts.clinical_analysis import performance, policies


def test_policy_ties_and_cost():
    y = np.array([1.0, 1.0, 0.0, 0.0])
    p = np.array([0.9, 0.2, 0.2, 0.6])
    t, c, _, _ = policies(y, p, 5.0)
    assert t == c == 0.2
    assert performance(y, p, t, 5.0)["sensitivity"] == 1
    assert policies(y, p, 0.1)[1] == 0.9
