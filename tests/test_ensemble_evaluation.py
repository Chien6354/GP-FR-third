import io
import signal
import time
import unittest
from contextlib import redirect_stdout

import numpy as np

from ensemble_evaluation import collect_ensemble_scores, configure_worker
from experiment_sampling import uniform_ensemble_assignment


def image_features(image):
    return [image.reshape(-1)]


def compile_fixture(individual):
    if individual < 0:
        raise ValueError("synthetic member failure")
    time.sleep(.05 * (3 - individual))
    return image_features


def initialize_fixture(train, labels, test):
    configure_worker(train, labels, test, False, compile_fixture)


class EnsembleEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.repeat(np.arange(10), 25)
        self.train = np.eye(10)[self.labels].reshape(-1, 2, 5)
        self.test = np.eye(10)[np.tile(np.arange(10), 2)].reshape(-1, 2, 5)
        self.tasks = []
        for slot, individual in enumerate([0, -1, 2, 3]):
            indices, seed = uniform_ensemble_assignment(self.labels, 9, slot)
            self.tasks.append((slot, individual, indices, 1, seed))

    def evaluate(self, processes, tasks=None):
        with redirect_stdout(io.StringIO()) as logs:
            scores, valid = collect_ensemble_scores(
                self.tasks if tasks is None else tasks, np.arange(10), len(self.test),
                processes, initialize_fixture, (self.train, self.labels, self.test))
        return scores, valid, logs.getvalue()

    def test_real_spawn_parallel_matches_serial_with_failed_member(self):
        serial, serial_valid, _ = self.evaluate(1)
        parallel, parallel_valid, logs = self.evaluate(2)
        self.assertEqual(serial_valid, 3)
        self.assertEqual(parallel_valid, serial_valid)
        np.testing.assert_array_equal(parallel, serial)
        np.testing.assert_array_equal(np.argmax(parallel, axis=1), np.tile(np.arange(10), 2))
        self.assertNotIn("completed=", logs)
        self.assertNotIn("features", logs)
        self.assertIn("synthetic member failure", logs)

    def test_serial_retains_interrupt_handler_and_success_is_silent(self):
        previous = signal.getsignal(signal.SIGINT)
        _, _, logs = self.evaluate(1, [self.tasks[0]])
        self.assertIs(signal.getsignal(signal.SIGINT), previous)
        self.assertEqual(logs, "")

    def test_parallel_success_is_silent(self):
        _, valid, logs = self.evaluate(2, [self.tasks[0], self.tasks[2]])
        self.assertEqual(valid, 2)
        self.assertEqual(logs, "")

    def test_no_valid_members_and_empty_ensemble_raise(self):
        task = self.tasks[1]
        task = (0, *task[1:])
        for count in (1, 2):
            with self.assertRaisesRegex(RuntimeError, "No Hall-of-Fame individual"):
                self.evaluate(count, [task])
        with self.assertRaisesRegex(RuntimeError, "No Hall-of-Fame individuals"):
            self.evaluate(2, [])


if __name__ == "__main__":
    unittest.main()
