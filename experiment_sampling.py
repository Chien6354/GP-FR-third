"""Controlled A-H sampling experiments and class-quota follow-ups."""
from dataclasses import asdict, dataclass

import numpy as np

from difficulty_sampling import _weighted_tournament_pick, sample_balanced_indices


@dataclass(frozen=True)
class SamplingConfig:
    group: str = "A"
    warmup: int = 10
    generations: int = 50
    exploration: int = 4
    bins: int = 5
    spl_start_fraction: float = 0.4
    spl_full_generation: int = 40
    quota_strength: float = 0.3
    quota_ema: float = 0.2
    tail_floor: int = 20

    def __post_init__(self):
        if self.group not in "ABCDEFGH" or len(self.group) != 1:
            raise ValueError("Sampling group must be A through H")
        if not 0 <= self.quota_strength <= 1 or not 0 < self.quota_ema <= 1 or self.tail_floor < 5:
            raise ValueError("Invalid quota strength, EMA or tail floor")
        if self.warmup < 0 or self.generations < 1:
            raise ValueError("Invalid generation counts")
        if not 0 <= self.exploration <= 20 or self.bins < 1:
            raise ValueError("Invalid exploration count or bin count")
        if not 0 < self.spl_start_fraction <= 1:
            raise ValueError("SPL starting fraction must be in (0, 1]")
        if self.spl_full_generation <= self.warmup + 1:
            raise ValueError("SPL full generation must follow its first active generation")

    @property
    def random_initial_generations(self):
        # F/G need a first validation error estimate; H also needs a starting subset.
        return max(1, self.warmup) if self.group in "FGH" else self.warmup

    def signature(self):
        result = asdict(self)
        if self.group in "ABCDFGH":
            for key in ("quota_strength", "quota_ema", "tail_floor"):
                result.pop(key)  # Preserve existing checkpoints/result signatures.
        if self.group == "F":
            result["quota_rule"] = "max_class_count_times_cumulative_error_v3"
        if self.group == "G":
            result["quota_rule"] = "max_class_count_times_half_error_v2"
        if self.group == "H":
            result["quota_rule"] = "random_slot_subset_growth_v1"
            result["query_ratio"] = 0.1
            result["class_error_source"] = "previous_generation_fixed_validation"
        if self.group in "FGH" and self.warmup == 0:
            result["initial_random_generations"] = 1
            result["strategy_start_generation"] = 2
        return result


def class_quotas(labels, generation, config, class_difficulty=None):
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) != 10 or np.any(counts < 20):
        raise ValueError("Expected ten classes with at least 20 images each")
    if config.group == "H" and generation > config.random_initial_generations:
        raise ValueError("H counts require the saved slot subsets after expansion")
    if config.group not in "EFG" or generation <= config.random_initial_generations:
        return np.full(10, 20, dtype=int)
    weights = np.sqrt(counts.astype(float)) if config.group == "E" else (
        np.zeros(10) if class_difficulty is None else np.asarray(class_difficulty, dtype=float))
    if weights.shape != (10,) or not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Class difficulty must contain ten finite nonnegative values")
    if config.group in "FG":
        if np.any(weights > 1):
            raise ValueError("F/G class error rates must lie in [0, 1]")
        # Independent class targets: no sum normalization or fixed total budget.
        return np.clip(np.ceil(counts.max() * weights), 5, counts).astype(int)
    if weights.sum() == 0:
        weights = np.ones(10)
    probabilities = weights / weights.sum()
    if config.group == "E":
        probabilities = (1 - config.quota_strength) / 10 + config.quota_strength * probabilities
    # Reserve a CV-compatible minimum per class and protect original tail classes.
    lower = np.full(10, 5, dtype=int)
    tail_positions = np.argsort(counts, kind="stable")[:3]
    if config.group == "E":
        lower[tail_positions] = config.tail_floor
    if np.any(lower > counts) or lower.sum() > 200:
        raise ValueError("Tail floor cannot be satisfied within the data/budget")
    # If all positive-error classes hit capacity, distribute the remaining budget
    # uniformly among zero-error classes. Avoid an unbounded scale search.
    positive = probabilities > 0
    if np.where(positive, counts, lower).sum() < 200:
        lower[positive] = counts[positive]
        probabilities = (~positive).astype(float)
        probabilities /= probabilities.sum()
    # Project probabilities to a bounded 200-image allocation, then round exactly.
    lo, hi = 0.0, 1.0
    while np.clip(hi * probabilities, lower, counts).sum() < 200:
        hi *= 2
    for _ in range(80):
        mid = (lo + hi) / 2
        if np.clip(mid * probabilities, lower, counts).sum() < 200:
            lo = mid
        else:
            hi = mid
    desired = np.clip(hi * probabilities, lower, counts)
    quotas = np.floor(desired + 1e-10).astype(int)
    remaining = 200 - quotas.sum()
    order = np.argsort(-(desired - quotas), kind="stable")
    for index in order:
        if remaining and quotas[index] < counts[index]:
            quotas[index] += 1
            remaining -= 1
    if remaining or quotas.sum() != 200:
        raise RuntimeError("Cannot allocate exactly 200 images")
    return quotas


def accumulate_class_errors(labels, evaluation_results, errors, seen):
    """Accumulate fixed-holdout prediction counts, not changing subset sizes.

    The OOF fallback supports standalone legacy diagnostic callers; the production
    holdout evaluator always supplies class_error_counts and class_seen_counts.
    """
    labels = np.asarray(labels)
    classes = np.unique(labels)
    for result in evaluation_results:
        if not result.get("valid", False):
            continue
        if "class_error_counts" in result:
            wrong = np.asarray(result["class_error_counts"], dtype=np.int64)
            total = np.asarray(result["class_seen_counts"], dtype=np.int64)
            if (wrong.shape != errors.shape or total.shape != seen.shape
                    or np.any(wrong < 0) or np.any(total <= 0) or np.any(wrong > total)):
                raise ValueError("Invalid fixed-validation class prediction counts")
            errors += wrong
            seen += total
            continue
        indices = np.asarray(result["sample_indices"], dtype=int)
        wrong = np.asarray(result["errors"], dtype=int)
        if indices.shape != wrong.shape or np.any((wrong != 0) & (wrong != 1)):
            raise ValueError("Expected one binary OOF error per selected image")
        positions = np.searchsorted(classes, labels[indices])
        np.add.at(seen, positions, 1)
        np.add.at(errors, positions, wrong)


def half_class_error(previous, current):
    """G uses a fixed half/half update, initialized from the first valid generation."""
    current = np.asarray(current, dtype=float)
    return current.copy() if previous is None else (np.asarray(previous) + current) / 2


def expand_random_subset(labels, active_indices, class_errors, rng):
    """H: keep old images; randomly add floor(remaining * 0.1 * difficulty weight).

    Fixed 0.1 follows the selected FlexSampling setting. No global sample budget.
    A missing error signal (no valid individuals) skips this expansion round.
    """
    labels = np.asarray(labels)
    active = np.asarray(active_indices, dtype=np.int64).copy()
    if len(np.unique(active)) != len(active) or np.any(active < 0) or np.any(active >= len(labels)):
        raise ValueError("H active subset must contain distinct valid image indices")
    if class_errors is None:
        return active
    classes = np.unique(labels)
    errors = np.asarray(class_errors, dtype=float)
    if errors.shape != (len(classes),) or not np.all(np.isfinite(errors)) or np.any((errors < 0) | (errors > 1)):
        raise ValueError("Expected one finite error rate in [0, 1] per class")
    weights = np.ones(len(classes)) if errors.sum() == 0 else len(classes) * errors / errors.sum()
    remaining = np.ones(len(labels), dtype=bool)
    remaining[active] = False
    additions = []
    for label, weight in zip(classes, weights):
        pool = np.flatnonzero((labels == label) & remaining)
        if len(pool):
            count = min(len(pool), max(1, int(np.floor(len(pool) * 0.1 * weight))))
            additions.extend(rng.choice(pool, size=count, replace=False))
    selected = np.concatenate([active, np.asarray(additions, dtype=np.int64)])
    rng.shuffle(selected)
    return selected


def spl_fraction(generation, config):
    progress = np.clip(
        (generation - config.warmup - 1)
        / (config.spl_full_generation - config.warmup - 1), 0.0, 1.0
    )
    return float(config.spl_start_fraction + (1 - config.spl_start_fraction) * progress)


def spe_alpha(generation, config):
    if generation >= config.generations:
        return float("inf")
    progress = (generation - config.warmup) / max(1, config.generations - config.warmup)
    return float(np.tan(np.pi * np.clip(progress, 0, 1) / 2))


def allocate_bin_quotas(capacities, weights, count):
    """Capacity-constrained largest-remainder allocation; never loses a sample."""
    capacities = np.asarray(capacities, dtype=int)
    weights = np.asarray(weights, dtype=float)
    if count < 0 or count > capacities.sum():
        raise ValueError("Requested bin count exceeds available capacity")
    quotas = np.zeros_like(capacities)
    while quotas.sum() < count:
        available = capacities - quotas
        active = available > 0
        active_weights = np.where(active, weights, 0.0)
        if active_weights.sum() <= 0:
            active_weights = active.astype(float)
        ideal = (count - quotas.sum()) * active_weights / active_weights.sum()
        additions = np.minimum(np.floor(ideal).astype(int), available)
        quotas += additions
        available = capacities - quotas
        if quotas.sum() == count:
            break
        # At most one per active bin in each remainder pass; stable tie ordering.
        remainders = np.where(available > 0, ideal - np.floor(ideal), -1.0)
        order = np.argsort(-remainders, kind="stable")
        for position in order:
            if available[position] and quotas.sum() < count:
                quotas[position] += 1
    return quotas


def spe_pick(remaining, difficulty, rng, count, alpha, bins):
    if count == 0:
        return np.array([], dtype=np.int64)
    bin_ids = np.minimum((difficulty[remaining] * bins).astype(int), bins - 1)
    pools = [remaining[bin_ids == index] for index in range(bins)]
    capacities = np.asarray([len(pool) for pool in pools])
    means = np.asarray([difficulty[pool].mean() if len(pool) else 0.0 for pool in pools])
    weights = np.ones(bins) if np.isinf(alpha) else 1.0 / (means + max(alpha, 1e-12))
    quotas = allocate_bin_quotas(capacities, weights, count)
    return np.concatenate([
        rng.choice(pool, size=int(quota), replace=False)
        for pool, quota in zip(pools, quotas) if quota
    ]).astype(np.int64)


def sample_experiment_indices(labels, rng, difficulty_table, generation, config,
                              exploration_rng=None, class_difficulty=None):
    """A-D: 20/class; E: 200 total; F/G: error-scaled counts; H: stateful expansion."""
    if config.group == "H" and generation > config.random_initial_generations:
        raise ValueError("H expansion requires the saved slot subset; use expand_random_subset")
    if config.group in "EFG" and generation > config.random_initial_generations:
        labels = np.asarray(labels)
        quotas = class_quotas(labels, generation, config, class_difficulty)
        selected = np.concatenate([
            rng.choice(np.flatnonzero(labels == label), size=int(count), replace=False)
            for label, count in zip(np.unique(labels), quotas)
        ])
        rng.shuffle(selected)
        return selected
    if generation <= config.random_initial_generations or difficulty_table is None:
        return sample_balanced_indices(labels, rng, difficulty_table=None)
    labels = np.asarray(labels)
    classes = np.unique(labels)
    if len(classes) != 10:
        raise ValueError("The experiment requires exactly 10 classes")
    difficulty = np.asarray(difficulty_table["difficulty"], dtype=float)
    if difficulty.shape != labels.shape or not np.all(np.isfinite(difficulty)):
        raise ValueError("Difficulty must be a finite value for each training sample")
    if np.any((difficulty < 0) | (difficulty > 1)):
        raise ValueError("Difficulty must lie in [0, 1]")
    if exploration_rng is None:
        exploration_rng = rng
    selected = []
    strategy_count = 20 - config.exploration
    for class_label in classes:
        pool = np.flatnonzero(labels == class_label)
        if len(pool) < 20:
            raise ValueError(f"Class {class_label} requires at least 20 samples")
        exploration = exploration_rng.choice(pool, size=config.exploration, replace=False)
        remaining = pool[~np.isin(pool, exploration)]
        if config.group == "A":
            chosen = rng.choice(remaining, size=strategy_count, replace=False)
        elif config.group == "B":
            chosen = []
            for _ in range(strategy_count):
                winner = _weighted_tournament_pick(remaining, difficulty, rng, 5)
                chosen.append(winner)
                remaining = remaining[remaining != winner]
            chosen = np.asarray(chosen, dtype=np.int64)
        elif config.group == "C":
            chosen = spe_pick(remaining, difficulty, rng, strategy_count,
                              spe_alpha(generation, config), config.bins)
        else:
            eligible_count = min(len(pool), max(20, int(np.ceil(spl_fraction(generation, config) * len(pool)))))
            # Randomly break difficulty ties, without favoring original sample indices.
            ranked = rng.permutation(pool)
            ranked = ranked[np.argsort(difficulty[ranked], kind="stable")]
            eligible = ranked[:eligible_count]
            eligible = eligible[~np.isin(eligible, exploration)]
            chosen = rng.choice(eligible, size=strategy_count, replace=False)
        selected.extend(exploration)
        selected.extend(chosen)
    selected = np.asarray(selected, dtype=np.int64)
    rng.shuffle(selected)
    return selected


def uniform_ensemble_assignment(labels, random_seed, slot):
    """Independent per-slot seeds keep assignments identical across groups/failures."""
    rng = np.random.default_rng(np.random.SeedSequence([random_seed, 1_000_003, slot]))
    indices = sample_balanced_indices(labels, rng, difficulty_table=None)
    classifier_seed = int(rng.integers(0, 2**31 - 1))
    return indices, classifier_seed


def sampling_diagnostics(labels, counts, difficulty, previous_counts, cumulative_counts):
    labels = np.asarray(labels)
    rows = []
    for label in np.unique(labels):
        mask = labels == label
        exposure = counts[mask]
        total = int(exposure.sum())
        row = {
            "class": int(label), "selected_count": total,
            "unique_selected": int(np.count_nonzero(exposure)),
            "cumulative_coverage": float(np.mean(cumulative_counts[mask] > 0)),
            "exposure_min": int(cumulative_counts[mask].min()),
            "exposure_max": int(cumulative_counts[mask].max()),
            "exposure_mean": float(cumulative_counts[mask].mean()),
            "exposure_std": float(cumulative_counts[mask].std()),
            "overlap_previous": None if previous_counts is None else
                float(np.minimum(exposure, previous_counts[mask]).sum() / max(total, 1)),
            "selected_mean_difficulty": None,
            "easy_fraction": None, "medium_fraction": None, "hard_fraction": None,
        }
        if difficulty is not None and total:
            values = difficulty[mask]
            row["selected_mean_difficulty"] = float(np.dot(values, exposure) / total)
            for name, selected_mask in [
                ("easy_fraction", values < 1 / 3),
                ("medium_fraction", (values >= 1 / 3) & (values < 2 / 3)),
                ("hard_fraction", values >= 2 / 3),
            ]:
                row[name] = float(exposure[selected_mask].sum() / total)
        rows.append(row)
    return rows
