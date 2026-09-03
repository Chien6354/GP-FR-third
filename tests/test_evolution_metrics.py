import csv
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evolution_metrics import save_metrics_artifacts


class EvolutionMetricsTests(unittest.TestCase):
    def test_metrics_artifacts_contain_generation_history(self):
        history = []
        for generation in range(1, 4):
            history.append({
                "generation": generation,
                "sampling_mode": "uniform",
                "valid_individuals": 100,
                "population_size": 100,
                "historical_best_fitness": 0.4 + generation * 0.01,
                "current_fitness_mean": 0.3 + generation * 0.01,
                "current_fitness_max": 0.4 + generation * 0.01,
                "previous_weighted_recall_delta": (
                    None if generation == 1 else 0.01
                ),
                "class_weights": np.full(10, 0.1),
                "mean_class_recalls": np.linspace(0.2, 0.8, 10),
                "recall_delta": (
                    None if generation == 1 else np.full(10, 0.01)
                ),
            })

        csv_file = tempfile.NamedTemporaryFile(suffix=".csv", dir=".", delete=False)
        plot_file = tempfile.NamedTemporaryFile(suffix=".png", dir=".", delete=False)
        csv_file.close()
        plot_file.close()
        csv_path = Path(csv_file.name)
        plot_path = Path(plot_file.name)
        try:
            save_metrics_artifacts(history, csv_path, plot_path)

            with csv_path.open(encoding="utf-8-sig") as metrics_file:
                rows = list(csv.DictReader(metrics_file))
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[-1]["generation"], "3")
            self.assertEqual(rows[-1]["weight_class_4"], "0.1")
            self.assertEqual(rows[-1]["recall_delta_class_4"], "0.01")
            self.assertGreater(plot_path.stat().st_size, 10_000)
            self.assertEqual(plot_path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        finally:
            os.unlink(csv_path)
            os.unlink(plot_path)


if __name__ == "__main__":
    unittest.main()
