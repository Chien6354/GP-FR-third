import pickle
import os
from pathlib import Path
import random
from deap import tools
from collections import defaultdict
import saveFile
import math
import numpy
from difficulty_sampling import build_generation_difficulty
from gp_fitness import adaptive_weighted_fitness
from evolution_metrics import save_metrics_artifacts
from experiment_sampling import SamplingConfig, sample_experiment_indices, sampling_diagnostics, class_quotas, accumulate_class_errors, half_class_error, expand_random_subset
from candidate_archive import bind_training_subset, same_candidate
from fixed_validation import CHECKPOINT_VERSION


def save_checkpoint(payload, path):
    """Never overwrite the last complete generation with a partially written pickle."""
    target = Path(path)
    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)

def pop_compare(ind1, ind2):
    # List all available primitive types in each individual
    types1 = defaultdict(list)
    types2 = defaultdict(list)
    for idx, node in enumerate(ind1[1:],1):
        types1[node.ret].append(idx)
    for idx, node in enumerate(ind2[1:],1):
        types2[node.ret].append(idx)
    return types1==types2


def varAnd(population, toolbox, cxpb, mutpb):
    offspring = [toolbox.clone(ind) for ind in population]
    new_cxpb=cxpb/(cxpb+mutpb)
    i = 1
    while i < len(offspring):
        if random.random() < new_cxpb:
            if (offspring[i - 1] == offspring[i]) or pop_compare(offspring[i - 1], offspring[i]):
                offspring[i - 1], = toolbox.mutate(offspring[i - 1])
                offspring[i], = toolbox.mutate(offspring[i])
            else:
                offspring[i - 1], offspring[i] = toolbox.mate(offspring[i - 1], offspring[i])
            del offspring[i - 1].fitness.values, offspring[i].fitness.values
            i = i + 2
        else:
            offspring[i], = toolbox.mutate(offspring[i])
            del offspring[i].fitness.values
            i = i + 1
    return offspring



def _next_generation(population, toolbox, cxpb, mutpb, elitpb):
    elitism_num = int(elitpb * len(population))
    population_for_elitism = [toolbox.clone(ind) for ind in population]
    elite = toolbox.selectElitism(population_for_elitism, k=elitism_num)
    offspring = toolbox.select(population, len(population) - elitism_num)
    offspring = varAnd(offspring, toolbox, cxpb, mutpb)
    offspring[0:0] = elite
    return offspring


def eaSimple(
    population,
    toolbox,
    cxpb,
    mutpb,
    elitpb,
    ngen,
    start_gen,
    pkl_file,
    halloffame=None,
    verbose=__debug__,
    sample_labels=None,
    random_seed=0,
    difficulty_table=None,
    sampling_rng_state=None,
    previous_class_weights=None,
    previous_mean_class_recalls=None,
    metrics_history=None,
    metrics_csv_path=None,
    metrics_plot_path=None,
    sampling_config=None,
    sampling_history=None,
    sampling_metrics_path=None,
    class_difficulty_ema=None,
    class_error_totals=None,
    class_seen_totals=None,
    h_active_subsets=None,
    h_class_errors=None,
):
    if halloffame is None:
        halloffame = tools.HallOfFame(100, similar=same_candidate)
    if sample_labels is None:
        raise ValueError("sample_labels are required for balanced GP evaluation")
    if metrics_history is None:
        metrics_history = []
    if sampling_config is None:
        sampling_config = SamplingConfig(generations=ngen)
    if sampling_history is None:
        sampling_history = []
    class_count = len(numpy.unique(sample_labels))
    if sampling_config.group == "H":
        if start_gen > 1 and h_active_subsets is None:
            raise ValueError("H resume requires saved per-slot subsets")
        h_active_subsets = [None] * len(population) if h_active_subsets is None else [numpy.asarray(x, dtype=numpy.int64).copy() for x in h_active_subsets]
        if len(h_active_subsets) != len(population):
            raise ValueError("H checkpoint population/subset counts differ")
    if sampling_config.group == "F" and start_gen > 1 and (class_error_totals is None or class_seen_totals is None):
        raise ValueError("F requires cumulative validation counts; start in a new output directory")
    class_error_totals = numpy.zeros(class_count, dtype=numpy.int64) if class_error_totals is None else numpy.asarray(class_error_totals, dtype=numpy.int64).copy()
    class_seen_totals = numpy.zeros(class_count, dtype=numpy.int64) if class_seen_totals is None else numpy.asarray(class_seen_totals, dtype=numpy.int64).copy()
    if sampling_config.group not in "FH" and class_difficulty_ema is None:
        for item in metrics_history:
            if item.get("valid_individuals", 1) == 0:
                continue
            error = 1 - numpy.asarray(item["mean_class_recalls"])
            if sampling_config.group == "G":
                class_difficulty_ema = half_class_error(class_difficulty_ema, error)
            else:
                class_difficulty_ema = error if class_difficulty_ema is None else (
                    (1 - sampling_config.quota_ema) * class_difficulty_ema + sampling_config.quota_ema * error)
    cumulative_counts = numpy.zeros(len(sample_labels), dtype=numpy.int64)
    for item in sampling_history:
        cumulative_counts += item["selected_counts"]
    previous_counts = sampling_history[-1]["selected_counts"] if sampling_history else None

    sampling_rng = numpy.random.default_rng(random_seed)
    if sampling_rng_state is not None:
        sampling_rng.bit_generator.state = sampling_rng_state

    # Checkpoints contain the evaluated previous generation. Reproduce once
    # before evaluating the requested resume generation.
    if 1 < start_gen <= ngen:
        population[:] = _next_generation(
            population, toolbox, cxpb, mutpb, elitpb
        )

    best_ind_gen = []
    for gen in range(start_gen, ngen + 1):
        active_difficulty = (
            difficulty_table
            if gen > sampling_config.random_initial_generations
            else None
        )
        sampling_mode = sampling_config.group if active_difficulty is not None else "uniform"
        if sampling_config.group == "A":
            sampling_mode = "uniform"
        description = "class-quota sampling" if sampling_config.group in "EFGH" and gen > sampling_config.random_initial_generations else "balanced sampling"
        print(f"Generation {gen}: {sampling_mode} {description}")

        evaluation_tasks = []
        cumulative_error_rate = numpy.divide(class_error_totals, class_seen_totals,
            out=numpy.zeros(class_count, dtype=float), where=class_seen_totals > 0)
        allocation_signal = cumulative_error_rate if sampling_config.group == "F" else class_difficulty_ema
        if sampling_config.group == "H":
            allocation_signal = h_class_errors
        quotas = None if sampling_config.group == "H" else class_quotas(sample_labels, gen, sampling_config, allocation_signal)
        selected_counts = numpy.zeros(len(sample_labels), dtype=numpy.int64)
        slot_quotas = []
        slot_additions = []
        for slot, individual in enumerate(population):
            # Consume a fixed number of parent RNG draws irrespective of group.
            local_seeds = sampling_rng.integers(0, 2**31 - 1, size=3)
            if sampling_config.group == "H" and gen > sampling_config.random_initial_generations:
                before = numpy.asarray(h_active_subsets[slot], dtype=numpy.int64)
                sample_indices = expand_random_subset(sample_labels, before, h_class_errors,
                    numpy.random.default_rng(int(local_seeds[0])))
                old_quotas = numpy.asarray([numpy.sum(sample_labels[before] == c) for c in numpy.unique(sample_labels)])
            else:
                sample_indices = sample_experiment_indices(
                    sample_labels, numpy.random.default_rng(int(local_seeds[0])),
                    active_difficulty, gen, sampling_config,
                    exploration_rng=numpy.random.default_rng(int(local_seeds[1])),
                    class_difficulty=allocation_signal)
                old_quotas = None
            if sampling_config.group == "H":
                h_active_subsets[slot] = sample_indices.copy()
                current_quotas = numpy.asarray([numpy.sum(sample_labels[sample_indices] == c) for c in numpy.unique(sample_labels)])
                slot_quotas.append(current_quotas)
                slot_additions.append(numpy.zeros(class_count, dtype=int) if old_quotas is None else current_quotas - old_quotas)
            numpy.add.at(selected_counts, sample_indices, 1)
            classifier_seed = int(local_seeds[2])
            evaluation_tasks.append((individual, sample_indices, classifier_seed))

        if sampling_config.group == "H":
            quotas = slot_quotas[0]
            if any(not numpy.array_equal(q, quotas) for q in slot_quotas):
                raise ValueError("H slot class counts must agree; checkpoint subsets are inconsistent")

        source_difficulty = None if difficulty_table is None else difficulty_table["difficulty"].copy()
        cumulative_counts += selected_counts
        sampling_history.append({
            "generation": gen, "group": sampling_config.group,
            "sampling_mode": sampling_mode,
            "difficulty_source_generation": gen - 1 if source_difficulty is not None else None,
            "selected_counts": selected_counts,
            "difficulty": source_difficulty,
            "classes": sampling_diagnostics(sample_labels, selected_counts, source_difficulty,
                                            previous_counts, cumulative_counts),
            "class_quotas": quotas.copy(),
        })
        for index, row in enumerate(sampling_history[-1]["classes"]):
            row["quota_per_individual"] = int(quotas[index])
            row["total_samples_per_individual"] = int(quotas.sum())
            if sampling_config.group == "H":
                row["allocation_error_previous_generation"] = None if h_class_errors is None else float(h_class_errors[index])
                row["added_per_individual"] = int(slot_additions[0][index])
            elif sampling_config.group == "F":
                row["allocation_cumulative_error_rate"] = float(cumulative_error_rate[index]) if class_seen_totals[index] else None
                row["allocation_error_total"] = int(class_error_totals[index])
                row["allocation_seen_total"] = int(class_seen_totals[index])
            elif sampling_config.group == "G":
                row["allocation_error_half"] = None if class_difficulty_ema is None else float(class_difficulty_ema[index])
            else:
                row["allocation_error_ema"] = None if class_difficulty_ema is None else float(class_difficulty_ema[index])
        previous_counts = selected_counts

        evaluation_results = list(toolbox.map(toolbox.evaluate, evaluation_tasks))
        accumulate_class_errors(sample_labels, evaluation_results, class_error_totals, class_seen_totals)
        class_count = len(numpy.unique(sample_labels))
        valid_class_recalls = [
            result["class_recalls"]
            for result in evaluation_results
            if result["valid"]
        ]
        if valid_class_recalls:
            mean_class_recalls = numpy.mean(valid_class_recalls, axis=0)
            error = 1 - mean_class_recalls
            if sampling_config.group == "H":
                h_class_errors = error.copy()
            elif sampling_config.group == "G":
                class_difficulty_ema = half_class_error(class_difficulty_ema, error)
            elif sampling_config.group != "F":
                class_difficulty_ema = error if class_difficulty_ema is None else (
                    (1 - sampling_config.quota_ema) * class_difficulty_ema + sampling_config.quota_ema * error)
        else:
            mean_class_recalls = numpy.zeros(class_count, dtype=float)
            if sampling_config.group == "H":
                h_class_errors = None
        # Fixed macro recall in every group; sampling is the only treatment.
        class_weights = numpy.full(class_count, 1.0 / class_count)
        for individual, result, task in zip(population, evaluation_results, evaluation_tasks):
            if result["valid"]:
                fitness = adaptive_weighted_fitness(
                    result["class_recalls"], class_weights
                )
            else:
                fitness = 0.0
            result["fitness"] = (fitness,)
            individual.fitness.values = result["fitness"]
            if result["valid"]:
                bind_training_subset(individual, task[1], task[2], gen)

        current_fitnesses = numpy.asarray(
            [individual.fitness.values[0] for individual in population],
            dtype=float,
        )
        valid_indices = [
            index
            for index, result in enumerate(evaluation_results)
            if result["valid"]
        ]
        if valid_indices:
            current_best_index = max(
                valid_indices, key=lambda index: current_fitnesses[index]
            )
            current_best_recalls = evaluation_results[current_best_index]["class_recalls"]
        else:
            raise RuntimeError(f"Generation {gen}: no valid candidates; inspect evaluation errors")

        # This table contains this generation only. It replaces, rather than
        # accumulates with, the table used to sample the current generation.
        difficulty_table = build_generation_difficulty(
            evaluation_results, sample_labels
        )
        if sampling_config.group in "FGH":
            # Class-quota samplers have no per-training-image OOF observations.
            # Expose their actual class-level validation signal in diagnostics.
            positions = numpy.searchsorted(numpy.unique(sample_labels), sample_labels)
            difficulty_table["difficulty"] = (1 - mean_class_recalls)[positions]
            difficulty_table["source"] = "fixed_validation_class_error"
        halloffame.update([population[index] for index in valid_indices])
        best_ind_gen.append(toolbox.clone(halloffame[0]))

        observed = difficulty_table["evaluated_count"] > 0
        print(
            f"Generation {gen}: historical best fitness={halloffame[0].fitness.values[0]:.6f}, "
            f"observed samples={int(numpy.sum(observed))}/{len(sample_labels)}, "
            f"mean difficulty={numpy.mean(difficulty_table['difficulty']):.6f}"
        )
        print(
            f"Generation {gen}: fixed class weights="
            f"{numpy.round(class_weights, 6).tolist()}, "
            f"valid individuals={len(valid_class_recalls)}/{len(population)}"
        )
        print(
            f"Generation {gen}: mean class validation recalls="
            f"{numpy.round(mean_class_recalls, 6).tolist()}"
        )
        print(
            f"Generation {gen}: mean class validation errors="
            f"{numpy.round(1.0 - mean_class_recalls, 6).tolist()}"
        )
        print(
            f"Generation {gen}: current best class validation recalls="
            f"{numpy.round(current_best_recalls, 6).tolist()}"
        )
        print(
            f"Generation {gen}: current fitness mean="
            f"{numpy.mean(current_fitnesses):.6f}, "
            f"max={numpy.max(current_fitnesses):.6f}"
        )
        if previous_mean_class_recalls is None:
            recall_delta = None
            previous_weighted_recall_delta = None
            print(f"Generation {gen}: recall delta after previous weights=N/A")
        else:
            recall_delta = mean_class_recalls - previous_mean_class_recalls
            previous_weighted_recall_delta = float(
                numpy.dot(previous_class_weights, recall_delta)
            )
            print(
                f"Generation {gen}: previous adaptive class weights="
                f"{numpy.round(previous_class_weights, 6).tolist()}"
            )
            print(
                f"Generation {gen}: recall delta after previous weights="
                f"{numpy.round(recall_delta, 6).tolist()}"
            )
            print(
                f"Generation {gen}: previous-weighted recall delta="
                f"{previous_weighted_recall_delta:.6f}"
            )

        metrics_history.append({
            "generation": gen,
            "sampling_mode": sampling_mode,
            "valid_individuals": len(valid_class_recalls),
            "population_size": len(population),
            "historical_best_fitness": float(halloffame[0].fitness.values[0]),
            "current_fitness_mean": float(numpy.mean(current_fitnesses)),
            "current_fitness_max": float(numpy.max(current_fitnesses)),
            "previous_weighted_recall_delta": previous_weighted_recall_delta,
            "class_weights": class_weights.copy(),
            "mean_class_recalls": mean_class_recalls.copy(),
            "recall_delta": None if recall_delta is None else recall_delta.copy(),
        })

        checkpoint_data = {
            "checkpoint_version": CHECKPOINT_VERSION,
            "experiment_signature": getattr(toolbox, "experiment_signature", None),
            "sampling_history": sampling_history,
            "class_difficulty_ema": class_difficulty_ema,
            "class_error_totals": class_error_totals.copy(),
            "class_seen_totals": class_seen_totals.copy(),
            "h_active_subsets": h_active_subsets,
            "h_class_errors": h_class_errors,
            "population": population,
            "generation": gen,
            "best_ind_gen": best_ind_gen,
            "difficulty_table": difficulty_table,
            "class_weights": class_weights,
            "mean_class_recalls": mean_class_recalls,
            "metrics_history": metrics_history,
            "sampling_rng_state": sampling_rng.bit_generator.state,
            "random_state": random.getstate(),
            "halloffame": halloffame,
        }
        save_checkpoint(checkpoint_data, pkl_file)

        if metrics_csv_path is not None and metrics_plot_path is not None:
            try:
                save_metrics_artifacts(
                    metrics_history, metrics_csv_path, metrics_plot_path
                )
            except Exception as exc:
                print(f"Generation {gen}: adaptive metrics export failed: {exc}")
        if sampling_metrics_path is not None:
            from evolution_metrics import save_sampling_artifacts
            save_sampling_artifacts(sampling_history, sample_labels, sampling_metrics_path)

        previous_class_weights = class_weights.copy()
        previous_mean_class_recalls = mean_class_recalls.copy()

        if gen < ngen:
            population[:] = _next_generation(
                population, toolbox, cxpb, mutpb, elitpb
            )

    return population, best_ind_gen, difficulty_table
