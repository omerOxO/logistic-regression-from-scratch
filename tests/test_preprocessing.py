import numpy as np

from logreg.data import stratified_split
from logreg.preprocessing import Preprocessor


def test_split_and_missing():
    y = np.repeat([0, 1], 50)
    splits = stratified_split(y)
    np.testing.assert_equal(np.sort(np.concatenate(splits)), np.arange(100))
    assert [len(y[ix]) for ix in splits] == [60, 20, 20]
    assert all(y[ix].mean() == 0.5 for ix in splits)
    prep = Preprocessor(np.array([[0], [2], [4]]), (0,))
    np.testing.assert_equal(prep.medians, [3])
    result = prep.transform(np.array([[0], [100]])) * prep.scale + prep.mean
    np.testing.assert_allclose(result, [[3, 1], [100, 0]])
