import numpy as np


NUM_CLASSES = 10
SAMPLES_PER_CLASS = 20
TOURNAMENT_SIZE = 5
RANDOM_SAMPLING_GENERATIONS = 10


def _normalise_with_class_mean(values, labels):
    """Fill unseen samples conservatively, then min-max normalise to [0, 1]."""
    values = np.asarray(values, dtype=float).copy()
    labels = np.asarray(labels)
    finite = np.isfinite(values)

    for class_label in np.unique(labels):
        class_mask = labels == class_label
        observed = values[class_mask & finite]
        fill_value = float(np.mean(observed)) if observed.size else 0.0
        values[class_mask & ~finite] = fill_value

    minimum = float(np.min(values))
    maximum = float(np.max(values))
    if maximum == minimum:
        return np.zeros_like(values)
    return (values - minimum) / (maximum - minimum)


def build_generation_difficulty(evaluation_results, labels, source="error_rate"):
    """Aggregate only the current generation's out-of-fold observations."""
    labels = np.asarray(labels)
    sample_count = len(labels)
    evaluated_count = np.zeros(sample_count, dtype=np.int64)
    error_count = np.zeros(sample_count, dtype=np.int64)
    confusion_sum = np.zeros(sample_count, dtype=float)

    for result in evaluation_results:
        indices = np.asarray(result.get("sample_indices", []), dtype=np.int64)
        errors = np.asarray(result.get("errors", []), dtype=np.int64)
        confusion = np.asarray(result.get("confusion", []), dtype=float)
        if not (len(indices) == len(errors) == len(confusion)):
            raise ValueError("Evaluation statistics have inconsistent lengths")
        if len(indices) == 0:
            continue
        np.add.at(evaluated_count, indices, 1)
        np.add.at(error_count, indices, errors)
        np.add.at(confusion_sum, indices, confusion)

    error_rate = np.full(sample_count, np.nan, dtype=float)
    mean_confusion = np.full(sample_count, np.nan, dtype=float)
    observed = evaluated_count > 0
    error_rate[observed] = error_count[observed] / evaluated_count[observed]
    mean_confusion[observed] = confusion_sum[observed] / evaluated_count[observed]

    normalised_error_rate = _normalise_with_class_mean(error_rate, labels)
    normalised_mean_confusion = _normalise_with_class_mean(mean_confusion, labels)
    if source == "error_rate":
        # Preserve the meaning of an error rate: do not min-max stretch each generation.
        difficulty = error_rate.copy()
        for label in np.unique(labels):
            mask = labels == label
            known = difficulty[mask & observed]
            difficulty[mask & ~observed] = float(known.mean()) if len(known) else 0.0
    elif source == "legacy_combined":
        difficulty = 0.5 * normalised_error_rate + 0.5 * normalised_mean_confusion
    else:
        raise ValueError("Unknown difficulty source")

    return {
        "evaluated_count": evaluated_count,
        "error_count": error_count,
        "error_rate": error_rate,
        "mean_confusion": mean_confusion,
        "normalised_error_rate": normalised_error_rate,
        "normalised_mean_confusion": normalised_mean_confusion,
        "difficulty": difficulty,
    }


def _weighted_tournament_pick(remaining, difficulty, rng, tournament_size):
    remaining = np.asarray(remaining, dtype=np.int64)
    candidate_count = min(tournament_size, len(remaining))
    weights = np.clip(difficulty[remaining], 0.0, None) + 1e-12
    probabilities = weights / np.sum(weights)
    candidates = rng.choice(
        remaining,
        size=candidate_count,
        replace=False,
        p=probabilities,
    )
    candidate_difficulty = difficulty[candidates]
    best = np.flatnonzero(candidate_difficulty == np.max(candidate_difficulty))
    return int(candidates[rng.choice(best)])


def sample_balanced_indices(
    labels,
    rng,
    difficulty_table=None,
    samples_per_class=SAMPLES_PER_CLASS,
    tournament_size=TOURNAMENT_SIZE,
):
    """Select an independent, class-balanced subset without replacement."""
    labels = np.asarray(labels)
    classes = np.unique(labels)
    if len(classes) != NUM_CLASSES:
        raise ValueError(f"Expected {NUM_CLASSES} classes, found {len(classes)}")

    difficulty = None
    if difficulty_table is not None:
        difficulty = np.asarray(difficulty_table["difficulty"], dtype=float)
        if len(difficulty) != len(labels):
            raise ValueError("Difficulty table does not match the training dataset")

    selected = []
    for class_label in classes:
        class_indices = np.flatnonzero(labels == class_label)
        if len(class_indices) < samples_per_class:
            raise ValueError(
                f"Class {class_label} has {len(class_indices)} samples; "
                f"at least {samples_per_class} are required"
            )

        if difficulty is None:
            class_selected = rng.choice(
                class_indices, size=samples_per_class, replace=False
            )
        else:
            remaining = class_indices.tolist()
            class_selected = []
            while len(class_selected) < samples_per_class:
                winner = _weighted_tournament_pick(
                    remaining, difficulty, rng, tournament_size
                )
                class_selected.append(winner)
                remaining.remove(winner)

        selected.extend(class_selected)

    selected = np.asarray(selected, dtype=np.int64)
    rng.shuffle(selected)
    return selected
