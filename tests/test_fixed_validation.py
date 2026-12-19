import copy
import io
import json
import pickle
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from deap import base, creator, tools

import evalGP_fgp
import gp_fitness
from candidate_archive import bind_training_subset, bound_ensemble_tasks, same_candidate
from experiment_sampling import SamplingConfig
from fixed_validation import select_validation_indices
from fixed_validation import validation_settings
import run_sampling_experiments as runner


class FixedValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not hasattr(creator, "BoundTestFitness"):
            creator.create("BoundTestFitness", base.Fitness, weights=(1.0,))
            creator.create("BoundTestIndividual", list, fitness=creator.BoundTestFitness)

    def test_split_is_balanced_disjoint_and_independent_of_run_rng(self):
        labels = np.repeat(np.arange(10), 100)
        pool = np.concatenate([np.flatnonzero(labels == c)[:20] for c in range(10)])
        first = select_validation_indices(labels, pool, 50, 0)
        np.random.seed(99)
        np.random.random(100)
        second = select_validation_indices(labels, pool, 50, 0)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(np.bincount(labels[first]), [50] * 10)
        self.assertFalse(set(first) & set(pool))
        self.assertEqual(len(np.unique(first)), 500)
        with self.assertRaisesRegex(ValueError, "insufficient unused"):
            select_validation_indices(labels, pool, 81)

    def test_holdout_fit_uses_entire_subset_and_final_refit_has_same_predictions(self):
        labels = np.repeat(np.arange(10), 8)
        features = np.eye(10)[labels]
        val_labels = np.tile(np.arange(10), 3)
        validation = np.eye(10)[val_labels]
        # A deliberately wrong label gives a known non-perfect class result.
        validation[0] = np.eye(10)[1]
        actual_classifier = gp_fitness.make_classifier(2, 18)
        with mock.patch.object(gp_fitness, "make_classifier", return_value=actual_classifier):
            with mock.patch.object(actual_classifier, "fit", wraps=actual_classifier.fit) as fit:
                recalls, errors, seen = gp_fitness.evaluate_features_holdout(
                    features, labels, validation, val_labels, 2, 18)
                np.testing.assert_array_equal(fit.call_args.args[1], labels)
                self.assertEqual(len(fit.call_args.args[0]), len(features))
        scores, classes = gp_fitness.fit_ensemble_member_scores(
            features, labels, validation, 2, 18)
        final_predictions = classes[np.argmax(scores, axis=1)]
        expected = np.asarray([np.mean(final_predictions[val_labels == c] == c) for c in range(10)])
        np.testing.assert_allclose(recalls, expected)
        np.testing.assert_array_equal(seen, [3] * 10)
        self.assertEqual(errors[0], 1)

    def test_archive_keeps_same_tree_with_different_training_data(self):
        labels = np.repeat(np.arange(10), 25)
        first = np.concatenate([np.flatnonzero(labels == c)[:20] for c in range(10)])
        second = np.concatenate([np.flatnonzero(labels == c)[5:] for c in range(10)])
        node = SimpleNamespace(value=2)
        a = creator.BoundTestIndividual([node])
        b = copy.deepcopy(a)
        bind_training_subset(a, first, 7, 1)
        bind_training_subset(b, second, 7, 2)
        a.fitness.values = (.6,)
        b.fitness.values = (.7,)
        hof = tools.HallOfFame(10, similar=same_candidate)
        hof.update([a, b])
        self.assertEqual(len(hof), 2)
        # Future changes to a population member must not alter its archive copy.
        bind_training_subset(b, first, 9, 3)
        restored = pickle.loads(pickle.dumps(hof))
        tasks = bound_ensemble_tasks(restored, labels, 10)
        np.testing.assert_array_equal(tasks[0][2], second)
        self.assertEqual(tasks[0][4], 7)
        self.assertEqual(restored[0].evaluated_generation, 2)
        with self.assertRaisesRegex(ValueError, "lacks bound"):
            bound_ensemble_tasks([creator.BoundTestIndividual([node])], labels, 1)

    def test_runner_rejects_old_completed_results_and_skips_matching_new_protocol(self):
        with tempfile.TemporaryDirectory(dir=".") as directory:
            result_path = Path(directory) / "cifar10" / "F" / "seed_1" / "result.json"
            result_path.parent.mkdir(parents=True)
            signature = {"sampling": SamplingConfig(group="F").signature(), "seed": 1,
                         "dataset": "cifar10", "ensemble_size": 100,
                         "fitness": "fixed_macro_recall"}
            result_path.write_text(json.dumps({"experiment_signature": signature}))
            argv = ["runner", "--output_root", directory, "--groups", "F", "--seeds", "1", "--dry_run"]
            with mock.patch("sys.argv", argv):
                with self.assertRaisesRegex(ValueError, "different settings/protocol"):
                    runner._main()
            signature.update(fitness="fixed_validation_macro_top1",
                             final_training="bound_candidate_subset_and_seed",
                             validation={**validation_settings(), "sha256": "fixture"})
            result_path.write_text(json.dumps({"experiment_signature": signature}))
            with mock.patch("sys.argv", argv), redirect_stdout(io.StringIO()) as logs:
                runner._main()
            self.assertIn("Skip completed", logs.getvalue())

    def test_F_G_H_use_validation_errors_and_preserve_archive_bindings_on_resume(self):
        labels = np.repeat(np.arange(10), 100)
        for group in "FGH":
            with self.subTest(group=group), tempfile.TemporaryDirectory(dir=".") as directory:
                def evaluate(task):
                    # Auxiliary training observations are perfect, but validation
                    # says every class has 80% error. Quotas must use validation.
                    _, indices, _ = task
                    return {"valid": True, "class_recalls": np.full(10, .2),
                            "class_error_counts": np.full(10, 40),
                            "class_seen_counts": np.full(10, 50),
                            "sample_indices": indices, "errors": np.zeros(len(indices), dtype=int),
                            "confusion": np.zeros(len(indices))}

                toolbox = base.Toolbox()
                toolbox.register("evaluate", evaluate)
                toolbox.register("map", map)
                toolbox.register("select", tools.selBest)
                toolbox.register("selectElitism", tools.selBest)
                toolbox.register("mate", lambda a, b: (a, b))
                toolbox.register("mutate", lambda a: (a,))
                config = SamplingConfig(group=group, warmup=0, generations=2)
                pop = [creator.BoundTestIndividual([SimpleNamespace(value=1)])]
                path = str(Path(directory) / "checkpoint.pkl")
                random.seed(2)
                with redirect_stdout(io.StringIO()):
                    evalGP_fgp.eaSimple(pop, toolbox, .8, .19, 1., 1, 1, path,
                        sample_labels=labels, sampling_config=config)
                with open(path, "rb") as handle:
                    cp = pickle.load(handle)
                archived = cp["halloffame"][0].training_indices.copy()
                np.testing.assert_array_equal(cp["class_error_totals"], [40] * 10)
                np.testing.assert_array_equal(cp["class_seen_totals"], [50] * 10)
                with redirect_stdout(io.StringIO()):
                    evalGP_fgp.eaSimple(cp["population"], toolbox, .8, .19, 1., 2, 2, path,
                        halloffame=cp["halloffame"], sample_labels=labels, sampling_config=config,
                        sampling_rng_state=cp["sampling_rng_state"],
                        difficulty_table=cp["difficulty_table"],
                        class_error_totals=cp["class_error_totals"],
                        class_seen_totals=cp["class_seen_totals"],
                        class_difficulty_ema=cp["class_difficulty_ema"],
                        h_active_subsets=cp["h_active_subsets"], h_class_errors=cp["h_class_errors"],
                        metrics_history=cp["metrics_history"], sampling_history=cp["sampling_history"])
                with open(path, "rb") as handle:
                    resumed = pickle.load(handle)
                expected = 80 if group in "FG" else 28
                np.testing.assert_array_equal(resumed["sampling_history"][-1]["class_quotas"], [expected] * 10)
                first_archived = [member for member in resumed["halloffame"]
                                  if member.evaluated_generation == 1]
                self.assertEqual(len(first_archived), 1)
                np.testing.assert_array_equal(first_archived[0].training_indices, archived)


if __name__ == "__main__":
    unittest.main()
