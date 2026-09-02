import unittest

import numpy as np

from gp_fitness import confusion_from_scores, evaluate_features_5fold


class GpFitnessTests(unittest.TestCase):
    def test_five_fold_evaluation_returns_one_oof_result_per_sample(self):
        labels = np.repeat(np.arange(10), 20)
        features = np.eye(10)[labels]

        fitness, predictions, confusion = evaluate_features_5fold(
            features, labels, classifier_idx=1, cv_seed=17
        )

        self.assertEqual(len(predictions), 200)
        self.assertEqual(len(confusion), 200)
        self.assertAlmostEqual(fitness, 1.0)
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


if __name__ == "__main__":
    unittest.main()
