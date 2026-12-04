"""Seeded partitions shared by every experiment."""

import numpy as np


def stratified_split(y: np.ndarray, seed: int = 42) -> tuple[np.ndarray, ...]:
    """Shuffle within classes and allocate 60/20/20, returning disjoint indices."""
    rng = np.random.default_rng(seed)
    parts = [[], [], []]
    for label in np.unique(y):
        ids = rng.permutation(np.flatnonzero(y == label))
        for group, indices in zip(
            parts, np.split(ids, np.rint(len(ids) * np.array([0.6, 0.8])).astype(int))
        ):
            group.extend(indices)
    return tuple(rng.permutation(group) for group in parts)
