import os
import random
import tempfile
import unittest
from unittest import mock

import numpy as np
from deap import base, creator, tools

import evalGP_fgp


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

        def sample_side_effect(sample_labels, rng, difficulty_table=None):
            difficulty_arguments.append(difficulty_table)
            return fixed_indices.copy()

        def evaluate(task):
            _, sample_indices, _ = task
            return {
                "fitness": (0.5,),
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
            with mock.patch.object(
                evalGP_fgp,
                "sample_balanced_indices",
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
                )
        finally:
            os.unlink(checkpoint.name)

        self.assertEqual(len(difficulty_arguments), 22)
        self.assertTrue(all(item is None for item in difficulty_arguments[:20]))
        self.assertTrue(all(item is not None for item in difficulty_arguments[20:]))
        self.assertIsNotNone(final_difficulty)
        self.assertEqual(len(final_difficulty["difficulty"]), len(labels))


if __name__ == "__main__":
    unittest.main()
