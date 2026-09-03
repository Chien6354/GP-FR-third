import unittest

import numpy as np

from gp_fitness import (
    adaptive_class_weights,
    adaptive_weighted_fitness,
    confusion_from_scores,
    evaluate_features_5fold,
    fit_ensemble_member_scores,
    normalise_ensemble_scores,
)


class GpFitnessTests(unittest.TestCase):
    def test_five_fold_evaluation_returns_one_oof_result_per_sample(self):
        labels = np.repeat(np.arange(10), 20)
        features = np.eye(10)[labels]

        class_recalls, predictions, confusion = evaluate_features_5fold(
            features, labels, classifier_idx=1, cv_seed=17
        )

        self.assertEqual(len(predictions), 200)
        self.assertEqual(len(confusion), 200)
        np.testing.assert_allclose(class_recalls, np.ones(10))
        np.testing.assert_array_equal(predictions, labels)
        self.assertTrue(np.all((confusion >= 0.0) & (confusion <= 1.0)))

    def test_confusion_increases_when_top_scores_are_close(self):
        scores = np.array(
            [
                [0.0, 0.1, 1.0],
                [0.0, 0.9, 1.0],
            ]
        )

        confusion = confusion_from_scores(scores)

        self.assertLess(confusion[0], confusion[1])

    def test_ensemble_score_normalisation_equalises_model_weight(self):
        scores = np.array(
            [
                [-4.0, 0.0, 8.0],
                [0.2, 0.3, 0.5],
            ]
        )

        normalised = normalise_ensemble_scores(scores)

        np.testing.assert_allclose(np.sum(normalised, axis=1), [1.0, 1.0])
        np.testing.assert_array_equal(
            np.argmax(normalised, axis=1), np.argmax(scores, axis=1)
        )

    def test_ensemble_member_trains_on_balanced_subset_features(self):
        labels = np.repeat(np.arange(10), 20)
        train_features = np.eye(10)[labels]
        test_features = np.eye(10)

        scores, classes = fit_ensemble_member_scores(
            train_features,
            labels,
            test_features,
            classifier_idx=1,
            random_state=23,
        )

        np.testing.assert_array_equal(classes, np.arange(10))
        self.assertEqual(scores.shape, (10, 10))
        np.testing.assert_allclose(np.sum(scores, axis=1), np.ones(10))
        np.testing.assert_array_equal(np.argmax(scores, axis=1), np.arange(10))

    def test_adaptive_weights_follow_generation_mean_class_error(self):
        recalls = np.array(
            [
                [1.0, 0.5, 0.0],
                [1.0, 0.0, 0.0],
            ]
        )

        weights = adaptive_class_weights(recalls, class_count=3)

        np.testing.assert_allclose(weights, [0.0, 3.0 / 7.0, 4.0 / 7.0])
        self.assertAlmostEqual(
            adaptive_weighted_fitness(recalls[0], weights), 3.0 / 14.0
        )

    def test_adaptive_weights_fall_back_to_uniform_when_all_are_correct(self):
        weights = adaptive_class_weights(np.ones((4, 3)), class_count=3)

        np.testing.assert_allclose(weights, np.full(3, 1.0 / 3.0))


if __name__ == "__main__":
    unittest.main()
