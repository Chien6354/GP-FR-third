import io
import os
import pickle
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

import numpy as np
from deap import base, creator, tools

import evalGP_fgp
from experiment_sampling import SamplingConfig


class EvolutionDifficultyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not hasattr(creator, "DifficultyTestFitness"):
            creator.create("DifficultyTestFitness", base.Fitness, weights=(1.0,))
        if not hasattr(creator, "DifficultyTestIndividual"):
            creator.create(
                "DifficultyTestIndividual",
                list,
                fitness=creator.DifficultyTestFitness,
            )

    def test_generation_eleven_uses_only_generation_ten_table(self):
        labels = np.repeat(
            np.arange(10), [200, 158, 126, 100, 79, 63, 50, 40, 32, 20]
        )
        fixed_indices = np.concatenate(
            [np.flatnonzero(labels == class_label)[:20] for class_label in range(10)]
        )
        difficulty_arguments = []

        def sample_side_effect(sample_labels, rng, difficulty_table, generation, config, **kwargs):
            difficulty_arguments.append(difficulty_table)
            return fixed_indices.copy()

        def evaluate(task):
            _, sample_indices, _ = task
            return {
                "valid": True,
                "class_recalls": np.full(10, 0.5),
                "sample_indices": sample_indices,
                "errors": np.zeros(len(sample_indices), dtype=np.int8),
                "confusion": np.zeros(len(sample_indices), dtype=float),
            }

        toolbox = base.Toolbox()
        toolbox.register("evaluate", evaluate)
        toolbox.register("map", map)
        toolbox.register("select", tools.selTournament, tournsize=2)
        toolbox.register("selectElitism", tools.selBest)
        toolbox.register("mate", lambda left, right: (left, right))
        toolbox.register("mutate", lambda individual: (individual,))

        population = [
            creator.DifficultyTestIndividual([value]) for value in range(2)
        ]
        halloffame = tools.HallOfFame(2)
        random.seed(3)

        checkpoint = tempfile.NamedTemporaryFile(
            suffix=".pkl", dir=".", delete=False
        )
        checkpoint.close()
        try:
            output = io.StringIO()
            with redirect_stdout(output):
                with mock.patch.object(
                    evalGP_fgp,
                    "sample_experiment_indices",
                    side_effect=sample_side_effect,
                ):
                    _, _, final_difficulty = evalGP_fgp.eaSimple(
                        population,
                        toolbox,
                        cxpb=0.8,
                        mutpb=0.19,
                        elitpb=0.0,
                        ngen=11,
                        start_gen=1,
                        pkl_file=checkpoint.name,
                        halloffame=halloffame,
                        sample_labels=labels,
                        random_seed=3,
                        sampling_config=SamplingConfig(group="B", generations=11),
                    )
            with open(checkpoint.name, "rb") as checkpoint_file:
                checkpoint_data = pickle.load(checkpoint_file)
        finally:
            os.unlink(checkpoint.name)

        self.assertEqual(len(difficulty_arguments), 22)
        self.assertTrue(all(item is None for item in difficulty_arguments[:20]))
        self.assertTrue(all(item is not None for item in difficulty_arguments[20:]))
        self.assertIsNotNone(final_difficulty)
        self.assertEqual(len(final_difficulty["difficulty"]), len(labels))
        self.assertIn("Generation 1: recall delta after previous weights=N/A", output.getvalue())
        self.assertIn("Generation 2: previous adaptive class weights=", output.getvalue())
        self.assertIn("Generation 2: recall delta after previous weights=", output.getvalue())
        self.assertIn("Generation 2: previous-weighted recall delta=", output.getvalue())
        self.assertIn("Generation 2: mean class validation errors=", output.getvalue())
        np.testing.assert_allclose(checkpoint_data["mean_class_recalls"], np.full(10, 0.5))

    def test_fixed_macro_recall_and_invalid_individual(self):
        labels = np.repeat(
            np.arange(10), [200, 158, 126, 100, 79, 63, 50, 40, 32, 20]
        )
        fixed_indices = np.concatenate(
            [np.flatnonzero(labels == class_label)[:20] for class_label in range(10)]
        )

        def evaluate(task):
            individual, sample_indices, _ = task
            if individual[0] == 2:
                return {
                    "valid": False,
                    "class_recalls": np.array([]),
                    "sample_indices": np.array([], dtype=np.int64),
                    "errors": np.array([], dtype=np.int8),
                    "confusion": np.array([]),
                }
            recalls = np.ones(10)
            recalls[individual[0]] = 0.0
            return {
                "valid": True,
                "class_recalls": recalls,
                "sample_indices": sample_indices,
                "errors": np.zeros(len(sample_indices), dtype=np.int8),
                "confusion": np.zeros(len(sample_indices)),
            }

        toolbox = base.Toolbox()
        toolbox.register("evaluate", evaluate)
        toolbox.register("map", map)
        toolbox.register("select", tools.selTournament, tournsize=2)
        toolbox.register("selectElitism", tools.selBest)
        toolbox.register("mate", lambda left, right: (left, right))
        toolbox.register("mutate", lambda individual: (individual,))
        population = [
            creator.DifficultyTestIndividual([value]) for value in range(3)
        ]
        halloffame = tools.HallOfFame(3)
        checkpoint = tempfile.NamedTemporaryFile(
            suffix=".pkl", dir=".", delete=False
        )
        checkpoint.close()
        try:
            with mock.patch.object(
                evalGP_fgp,
                "sample_experiment_indices",
                return_value=fixed_indices,
            ):
                evalGP_fgp.eaSimple(
                    population,
                    toolbox,
                    cxpb=0.8,
                    mutpb=0.19,
                    elitpb=0.0,
                    ngen=1,
                    start_gen=1,
                    pkl_file=checkpoint.name,
                    halloffame=halloffame,
                    sample_labels=labels,
                    random_seed=5,
                )
        finally:
            os.unlink(checkpoint.name)

        self.assertAlmostEqual(population[0].fitness.values[0], 0.9)
        self.assertAlmostEqual(population[1].fitness.values[0], 0.9)
        self.assertAlmostEqual(population[2].fitness.values[0], 0.0)


if __name__ == "__main__":
    unittest.main()
