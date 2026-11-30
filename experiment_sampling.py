"""Controlled A/B/C/D sampling experiments (multiclass adaptations of SPE/SPL)."""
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

    def __post_init__(self):
        if self.group not in "ABCD" or len(self.group) != 1:
            raise ValueError("Sampling group must be A, B, C or D")
        if self.warmup < 0 or self.generations < 1:
            raise ValueError("Invalid generation counts")
        if not 0 <= self.exploration <= 20 or self.bins < 1:
            raise ValueError("Invalid exploration count or bin count")
        if not 0 < self.spl_start_fraction <= 1:
            raise ValueError("SPL starting fraction must be in (0, 1]")
        if self.spl_full_generation <= self.warmup + 1:
            raise ValueError("SPL full generation must follow its first active generation")

    def signature(self):
        return asdict(self)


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
                              exploration_rng=None):
    """20/class; four uniform exploration samples and 16 strategy samples by default."""
    if generation <= config.warmup or difficulty_table is None:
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
