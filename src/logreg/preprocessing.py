"""Training-fitted transforms for dense clinical features."""

import numpy as np


class Preprocessor:
    """Standardize (n,d) data after median filling and optional missing flags."""

    def __init__(self, X: np.ndarray, missing: tuple[int, ...] = ()):
        self.missing = missing
        raw = self._raw(X)
        self.medians = np.nanmedian(raw, axis=0)
        if not np.isfinite(self.medians).all():
            raise ValueError("Training column lacks a finite median")
        filled = self._fill(raw)
        self.mean = filled.mean(0)
        self.scale = filled.std(0)
        self.scale[self.scale == 0] = 1.0

    def _raw(self, X: np.ndarray) -> np.ndarray:
        raw = np.array(X, dtype=float)
        cols = raw[:, self.missing]
        raw[:, self.missing] = np.where(cols == 0, np.nan, cols)
        return raw

    def _fill(self, raw: np.ndarray) -> np.ndarray:
        flags = np.isnan(raw[:, self.missing])
        return np.column_stack((np.where(np.isnan(raw), self.medians, raw), flags))

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Return standardized values (n,d+number of flagged columns)."""
        return (self._fill(self._raw(X)) - self.mean) / self.scale
