"""A reproducible, balanced holdout drawn only from unused training images."""
import hashlib

import numpy as np


PROTOCOL = "fixed_balanced_validation_bound_subset_v1"
CHECKPOINT_VERSION = 6


def select_validation_indices(labels, training_indices, per_class=50, seed=0):
    labels = np.asarray(labels)
    excluded = np.asarray(training_indices, dtype=np.int64)
    if per_class < 1:
        raise ValueError("validation_per_class must be positive")
    if (excluded.ndim != 1 or len(np.unique(excluded)) != len(excluded)
            or np.any(excluded < 0) or np.any(excluded >= len(labels))):
        raise ValueError("Training source indices must be distinct and in range")
    available = np.ones(len(labels), dtype=bool)
    available[excluded] = False
    rng = np.random.default_rng(seed)
    selected = []
    for label in np.unique(labels):
        pool = np.flatnonzero(available & (labels == label))
        if len(pool) < per_class:
            raise ValueError(f"Class {label}: insufficient unused training images for validation")
        selected.extend(rng.choice(pool, size=per_class, replace=False))
    return np.asarray(selected, dtype=np.int64)


def array_fingerprint(*arrays):
    digest = hashlib.sha256()
    for value in arrays:
        array = np.ascontiguousarray(value)
        digest.update(str((array.shape, array.dtype.str)).encode("ascii"))
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def validation_settings(per_class=50, seed=0):
    return {"protocol": PROTOCOL, "per_class": per_class, "seed": seed}
