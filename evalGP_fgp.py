import pickle
import random
from deap import tools
from collections import defaultdict
import saveFile
import math
import numpy
from difficulty_sampling import (
    RANDOM_SAMPLING_GENERATIONS,
    build_generation_difficulty,
    sample_balanced_indices,
)
from gp_fitness import adaptive_class_weights, adaptive_weighted_fitness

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
):
    if halloffame is None:
        halloffame = tools.HallOfFame(100)
    if sample_labels is None:
        raise ValueError("sample_labels are required for balanced GP evaluation")

    sampling_rng = numpy.random.default_rng(random_seed)
    if sampling_rng_state is not None:
        sampling_rng.bit_generator.state = sampling_rng_state

    # Checkpoints contain the evaluated previous generation. Reproduce once
    # before evaluating the requested resume generation.
    if start_gen > 1:
        population[:] = _next_generation(
            population, toolbox, cxpb, mutpb, elitpb
        )

    best_ind_gen = []
    for gen in range(start_gen, ngen + 1):
        active_difficulty = (
            difficulty_table
            if gen > RANDOM_SAMPLING_GENERATIONS
            else None
        )
        sampling_mode = "difficulty tournament" if active_difficulty is not None else "uniform"
        print(f"Generation {gen}: {sampling_mode} balanced sampling")

        evaluation_tasks = []
        for individual in population:
            sample_indices = sample_balanced_indices(
                sample_labels,
                sampling_rng,
                difficulty_table=active_difficulty,
            )
            cv_seed = int(sampling_rng.integers(0, 2**31 - 1))
            evaluation_tasks.append((individual, sample_indices, cv_seed))

        evaluation_results = list(toolbox.map(toolbox.evaluate, evaluation_tasks))
        class_count = len(numpy.unique(sample_labels))
        valid_class_recalls = [
            result["class_recalls"]
            for result in evaluation_results
            if result["valid"]
        ]
        class_weights = adaptive_class_weights(
            valid_class_recalls, class_count
        )
        for individual, result in zip(population, evaluation_results):
            if result["valid"]:
                fitness = adaptive_weighted_fitness(
                    result["class_recalls"], class_weights
                )
            else:
                fitness = 0.0
            result["fitness"] = (fitness,)
            individual.fitness.values = result["fitness"]

        # This table contains this generation only. It replaces, rather than
        # accumulates with, the table used to sample the current generation.
        difficulty_table = build_generation_difficulty(
            evaluation_results, sample_labels
        )
        halloffame.update(population)
        best_ind_gen.append(toolbox.clone(halloffame[0]))

        observed = difficulty_table["evaluated_count"] > 0
        print(
            f"Generation {gen}: historical best fitness={halloffame[0].fitness.values[0]:.6f}, "
            f"observed samples={int(numpy.sum(observed))}/{len(sample_labels)}, "
            f"mean difficulty={numpy.mean(difficulty_table['difficulty']):.6f}"
        )
        print(
            f"Generation {gen}: adaptive class weights="
            f"{numpy.round(class_weights, 6).tolist()}, "
            f"valid individuals={len(valid_class_recalls)}/{len(population)}"
        )

        checkpoint_data = {
            "checkpoint_version": 4,
            "population": population,
            "generation": gen,
            "best_ind_gen": best_ind_gen,
            "difficulty_table": difficulty_table,
            "class_weights": class_weights,
            "sampling_rng_state": sampling_rng.bit_generator.state,
            "random_state": random.getstate(),
            "halloffame": halloffame,
        }
        with open(pkl_file, "wb") as cp_file:
            pickle.dump(checkpoint_data, cp_file)

        if gen < ngen:
            population[:] = _next_generation(
                population, toolbox, cxpb, mutpb, elitpb
            )

    return population, best_ind_gen, difficulty_table
