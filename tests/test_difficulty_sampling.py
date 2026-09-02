import unittest

import numpy as np

from difficulty_sampling import (
    build_generation_difficulty,
    sample_balanced_indices,
)


class DifficultySamplingTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.repeat(
            np.arange(10), [200, 158, 126, 100, 79, 63, 50, 40, 32, 20]
        )

    def assert_balanced_without_replacement(self, indices):
        self.assertEqual(len(indices), 200)
        self.assertEqual(len(np.unique(indices)), 200)
        np.testing.assert_array_equal(
            np.bincount(self.labels[indices]), np.full(10, 20)
        )

    def test_uniform_sampling_is_balanced_without_replacement(self):
        indices = sample_balanced_indices(
            self.labels, np.random.default_rng(7)
        )
        self.assert_balanced_without_replacement(indices)

    def test_difficulty_sampling_is_balanced_without_replacement(self):
        difficulty = np.linspace(0.0, 1.0, len(self.labels))
        indices = sample_balanced_indices(
            self.labels,
            np.random.default_rng(11),
            {"difficulty": difficulty},
        )
        self.assert_balanced_without_replacement(indices)

    def test_tournament_sampling_prefers_difficult_samples(self):
        difficulty = np.zeros(len(self.labels), dtype=float)
        first_class = np.flatnonzero(self.labels == 0)
        difficulty[first_class] = np.linspace(0.0, 1.0, len(first_class))
        indices = sample_balanced_indices(
            self.labels,
            np.random.default_rng(13),
            {"difficulty": difficulty},
        )
        selected_first_class = indices[self.labels[indices] == 0]
        self.assertGreater(np.mean(difficulty[selected_first_class]), 0.75)

    def test_generation_statistics_use_rates_and_mean_confusion(self):
        labels = np.array([0, 0, 1, 1])
        results = [
            {
                "sample_indices": np.array([0, 1]),
                "errors": np.array([1, 0]),
                "confusion": np.array([0.8, 0.2]),
            },
            {
                "sample_indices": np.array([0, 2]),
                "errors": np.array([0, 1]),
                "confusion": np.array([0.4, 0.6]),
            },
        ]

        table = build_generation_difficulty(results, labels)

        np.testing.assert_array_equal(table["evaluated_count"], [2, 1, 1, 0])
        np.testing.assert_array_equal(table["error_count"], [1, 0, 1, 0])
        np.testing.assert_allclose(table["error_rate"][:3], [0.5, 0.0, 1.0])
        np.testing.assert_allclose(
            table["mean_confusion"][:3], [0.6, 0.2, 0.6]
        )
        np.testing.assert_allclose(table["difficulty"], [0.75, 0.0, 1.0, 1.0])

    def test_new_generation_does_not_accumulate_old_counts(self):
        labels = np.array([0, 0])
        old_result = {
            "sample_indices": np.array([0]),
            "errors": np.array([1]),
            "confusion": np.array([1.0]),
        }
        new_result = {
            "sample_indices": np.array([1]),
            "errors": np.array([0]),
            "confusion": np.array([0.0]),
        }

        build_generation_difficulty([old_result], labels)
        current_table = build_generation_difficulty([new_result], labels)

        np.testing.assert_array_equal(current_table["evaluated_count"], [0, 1])
        np.testing.assert_array_equal(current_table["error_count"], [0, 0])


if __name__ == "__main__":
    unittest.main()
