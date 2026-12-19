"""Bind an archived GP candidate to the exact data and seed it was scored with."""
import numpy as np


def bind_training_subset(individual, indices, classifier_seed, generation):
    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim != 1 or len(indices) == 0 or len(np.unique(indices)) != len(indices):
        raise ValueError("A candidate needs a nonempty, distinct training subset")
    individual.training_indices = indices.copy()
    individual.classifier_seed = int(classifier_seed)
    individual.evaluated_generation = int(generation)


def same_candidate(left, right):
    return (left == right
            and getattr(left, "classifier_seed", None) == getattr(right, "classifier_seed", None)
            and np.array_equal(getattr(left, "training_indices", None),
                               getattr(right, "training_indices", None)))


def bound_ensemble_tasks(individuals, labels, ensemble_size):
    tasks = []
    for slot, individual in enumerate(list(individuals)[:ensemble_size]):
        if not all(hasattr(individual, name) for name in
                   ("training_indices", "classifier_seed", "evaluated_generation")):
            raise ValueError("Archive lacks bound training subsets; rerun evolution with the new protocol")
        indices = np.asarray(individual.training_indices, dtype=np.int64)
        if (indices.ndim != 1 or not len(indices) or len(np.unique(indices)) != len(indices)
                or np.any(indices < 0) or np.any(indices >= len(labels))):
            raise ValueError("Archived training indices are invalid for this training pool")
        if not np.array_equal(np.unique(np.asarray(labels)[indices]), np.unique(labels)):
            raise ValueError("Archived training subset must contain every class")
        classifier_idx = int(individual[-1].value)
        tasks.append((slot, individual, indices.copy(), classifier_idx, individual.classifier_seed))
    return tasks
