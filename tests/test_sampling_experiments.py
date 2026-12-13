import csv
import io
import json
import pickle
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from deap import base, creator, tools

from difficulty_sampling import build_generation_difficulty
from experiment_sampling import (
    SamplingConfig, allocate_bin_quotas, sample_experiment_indices,
    sampling_diagnostics, spe_alpha, spe_pick, spl_fraction, uniform_ensemble_assignment,
)
from evolution_metrics import save_sampling_artifacts
from run_sampling_experiments import summarize
import evalGP_fgp


class SamplingExperimentTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.repeat(np.arange(10), [200, 158, 126, 100, 79, 63, 50, 40, 32, 20])
        self.difficulty = np.concatenate([
            np.linspace(0, 1, np.count_nonzero(self.labels == c)) for c in range(10)
        ])
        self.table = {"difficulty": self.difficulty}

    def sample(self, group, generation=11, **kwargs):
        return sample_experiment_indices(
            self.labels, np.random.default_rng(11), self.table, generation,
            SamplingConfig(group=group, **kwargs), np.random.default_rng(17))

    def test_all_groups_balanced_unique_and_tail_retained(self):
        for group in "ABCD":
            for generation in (1, 10, 11, 25, 40, 50):
                with self.subTest(group=group, generation=generation):
                    indices = self.sample(group, generation)
                    self.assertEqual(len(np.unique(indices)), 200)
                    np.testing.assert_array_equal(np.bincount(self.labels[indices]), np.full(10, 20))
                    np.testing.assert_array_equal(np.sort(indices[self.labels[indices] == 9]),
                                                  np.flatnonzero(self.labels == 9))

    def test_paired_warmup_identical_and_A_ignores_difficulty(self):
        for group in "BCD":
            np.testing.assert_array_equal(self.sample("A", 10), self.sample(group, 10))
        alternative = sample_experiment_indices(
            self.labels, np.random.default_rng(11), {"difficulty": 1 - self.difficulty},
            50, SamplingConfig(group="A"), np.random.default_rng(17))
        np.testing.assert_array_equal(self.sample("A", 50), alternative)

    def test_uniform_exploration_is_shared_across_treatments(self):
        rng = np.random.default_rng(17)
        exploration = np.concatenate([
            rng.choice(np.flatnonzero(self.labels == c), 4, replace=False) for c in range(10)
        ])
        for group in "ABCD":
            self.assertTrue(set(exploration).issubset(self.sample(group)))

    def test_spl_eligible_pool_and_full_schedule(self):
        config = SamplingConfig(group="D")
        self.assertAlmostEqual(spl_fraction(11, config), .4)
        self.assertAlmostEqual(spl_fraction(40, config), 1)
        indices = self.sample("D", exploration=0)
        first_class = indices[self.labels[indices] == 0]
        self.assertLessEqual(self.difficulty[first_class].max(), self.difficulty[79])
        self.assertGreater(spl_fraction(25, config), spl_fraction(11, config))

    def test_tournament_harder_than_easy_curriculum(self):
        hard = self.sample("B", exploration=0)
        easy = self.sample("D", exploration=0)
        self.assertGreater(self.difficulty[hard[self.labels[hard] == 0]].mean(), .75)
        self.assertLess(self.difficulty[easy[self.labels[easy] == 0]].mean(), .4)

    def test_capacity_redistribution_and_spe_final_bins_equal(self):
        np.testing.assert_array_equal(allocate_bin_quotas([1, 1, 50], [100, 10, 1], 20), [1, 1, 18])
        np.testing.assert_array_equal(allocate_bin_quotas([10, 10, 10], [.5, .3, .2], 4), [2, 1, 1])
        pool = np.arange(100)
        difficulty = np.repeat(np.arange(5) / 5 + .05, 20)
        picked = spe_pick(pool, difficulty, np.random.default_rng(5), 20, float("inf"), 5)
        np.testing.assert_array_equal(np.bincount((difficulty[picked] * 5).astype(int)), [4] * 5)
        config = SamplingConfig(group="C")
        self.assertGreater(spe_alpha(25, config), spe_alpha(11, config))
        self.assertTrue(np.isinf(spe_alpha(50, config)))

    def test_tied_difficulty_empty_bins_and_zero_strategy_count(self):
        for group in "BCD":
            indices = sample_experiment_indices(
                self.labels, np.random.default_rng(5), {"difficulty": np.zeros(len(self.labels))},
                11, SamplingConfig(group=group))
            self.assertEqual(len(np.unique(indices)), 200)
            self.assertEqual(len(self.sample(group, exploration=20)), 200)

    def test_unobserved_uses_class_mean_without_minmax(self):
        table = build_generation_difficulty([
            {"sample_indices": [0, 0, 1], "errors": [1, 0, 0], "confusion": [1, 0, 0]}
        ], np.array([0, 0, 0, 1]))
        np.testing.assert_allclose(table["difficulty"], [.5, 0, .25, 0])

    def test_uniform_ensemble_reproducible_per_slot(self):
        first, seed = uniform_ensemble_assignment(self.labels, 7, 0)
        uniform_ensemble_assignment(self.labels, 7, 4)  # Other members/failures do not advance a shared RNG.
        repeated, repeated_seed = uniform_ensemble_assignment(self.labels, 7, 0)
        np.testing.assert_array_equal(first, repeated)
        self.assertEqual(seed, repeated_seed)
        self.assertFalse(np.array_equal(first, uniform_ensemble_assignment(self.labels, 7, 1)[0]))

    def test_sampling_csv_npz_and_pair_summary(self):
        counts = np.ones(len(self.labels), dtype=int)
        rows = sampling_diagnostics(self.labels, counts, self.difficulty, None, counts)
        history = [{"generation": 1, "group": "C", "sampling_mode": "uniform",
                    "difficulty_source_generation": None, "selected_counts": counts,
                    "difficulty": None, "classes": rows}]
        with tempfile.TemporaryDirectory(dir=".") as folder:
            path = Path(folder) / "sampling.csv"
            save_sampling_artifacts(history, self.labels, path)
            with path.open(encoding="utf-8-sig") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 10)
            with np.load(path.with_suffix(".npz")) as archive:
                np.testing.assert_array_equal(archive["selected_counts"][0], counts)
            for group, values in [("A", [50, 60]), ("C", [54, 62])]:
                for seed, value in enumerate(values, 1):
                    result_path = Path(folder) / "SVHN" / group / f"seed_{seed}" / "result.json"
                    result_path.parent.mkdir(parents=True)
                    result_path.write_text(json.dumps({"dataset": "SVHN", "group": group,
                        "seed": seed, "ensemble_size": 100, **{key: value for key in
                        ("macro_recall", "top1_accuracy", "macro_f1", "head_accuracy", "middle_accuracy", "tail_accuracy")}}))
            summary = summarize(Path(folder))
            row = next(row for row in summary if row["group"] == "C" and row["metric"] == "macro_recall")
            self.assertEqual(row["paired_mean_delta_vs_A"], 3)


class EvolutionIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not hasattr(creator, "SamplingTestFitness"):
            creator.create("SamplingTestFitness", base.Fitness, weights=(1.0,))
            creator.create("SamplingTestIndividual", list, fitness=creator.SamplingTestFitness)

    def run_evolution(self, path, group, start=1, checkpoint=None, stop_after=None, warmup=1):
        labels = np.repeat(np.arange(10), 25)
        toolbox = base.Toolbox()
        calls = 0
        def evaluate(task):
            nonlocal calls
            calls += 1
            if stop_after is not None and calls > stop_after * 3:
                raise RuntimeError("Simulated interruption")
            individual, indices, cv_seed = task
            rng = np.random.default_rng(cv_seed)
            errors = rng.integers(0, 2, len(indices))
            recalls = np.asarray([1 - errors[labels[indices] == c].mean() for c in range(10)])
            return {"valid": True, "sample_indices": indices, "errors": errors,
                    "confusion": errors.astype(float), "class_recalls": recalls}
        toolbox.register("evaluate", evaluate)
        toolbox.register("map", map)
        toolbox.register("select", tools.selTournament, tournsize=2)
        toolbox.register("selectElitism", tools.selBest)
        toolbox.register("mate", lambda a, b: (a, b))
        toolbox.register("mutate", lambda a: (a,))
        toolbox.experiment_signature = {"group": group}
        population = [creator.SamplingTestIndividual([i]) for i in range(3)]
        kwargs = {}
        if checkpoint:
            population = checkpoint["population"]
            kwargs["class_error_totals"] = checkpoint.get("class_error_totals")
            kwargs["class_seen_totals"] = checkpoint.get("class_seen_totals")
            kwargs["h_active_subsets"] = checkpoint.get("h_active_subsets")
            kwargs["h_class_errors"] = checkpoint.get("h_class_errors")
            random.setstate(checkpoint["random_state"])
            for target, source in [("difficulty_table", "difficulty_table"),
                    ("sampling_rng_state", "sampling_rng_state"),
                    ("metrics_history", "metrics_history"), ("sampling_history", "sampling_history"),
                    ("previous_class_weights", "class_weights"),
                    ("previous_mean_class_recalls", "mean_class_recalls"), ("halloffame", "halloffame")]:
                kwargs[target] = checkpoint[source]
        else:
            random.seed(2)
        with redirect_stdout(io.StringIO()):
            evalGP_fgp.eaSimple(population, toolbox, .8, .19, .01,
                4, start, path, sample_labels=labels, random_seed=2,
                sampling_config=SamplingConfig(group=group, warmup=warmup,
                    generations=4, spl_full_generation=4), **kwargs)
        with open(path, "rb") as handle:
            return pickle.load(handle)

    def test_four_groups_end_to_end_fixed_fitness_and_completed_resume(self):
        with tempfile.TemporaryDirectory(dir=".") as folder:
            for group in "ABCD":
                path = str(Path(folder) / (group + ".pkl"))
                checkpoint = self.run_evolution(path, group)
                self.assertEqual(len(checkpoint["sampling_history"]), 4)
                np.testing.assert_allclose(checkpoint["class_weights"], np.full(10, .1))
                self.assertEqual(checkpoint["checkpoint_version"], 5)
                self.assertEqual(checkpoint["sampling_history"][1]["difficulty_source_generation"], 1)
                resumed = self.run_evolution(path, group, 5, checkpoint)
                self.assertEqual(len(resumed["metrics_history"]), 4)

    def test_interrupted_resume_matches_uninterrupted_all_groups(self):
        with tempfile.TemporaryDirectory(dir=".") as folder:
            for group in "ABCD":
                full_path = str(Path(folder) / (group + "_full.pkl"))
                split_path = str(Path(folder) / (group + "_split.pkl"))
                full = self.run_evolution(full_path, group)
                with self.assertRaisesRegex(RuntimeError, "Simulated interruption"):
                    self.run_evolution(split_path, group, stop_after=2)
                with open(split_path, "rb") as handle:
                    checkpoint = pickle.load(handle)
                resumed = self.run_evolution(split_path, group, start=3, checkpoint=checkpoint)
                for expected, actual in zip(full["sampling_history"], resumed["sampling_history"]):
                    np.testing.assert_array_equal(expected["selected_counts"], actual["selected_counts"])
                np.testing.assert_allclose(full["mean_class_recalls"], resumed["mean_class_recalls"])
                self.assertEqual(full["sampling_rng_state"], resumed["sampling_rng_state"])


if __name__ == "__main__":
    unittest.main()
