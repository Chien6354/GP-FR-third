"""Parallel final evaluation with the same member order and seeds as serial voting."""
import multiprocessing

import numpy as np

from gp_fitness import fit_ensemble_member_scores
from process_control import ignore_worker_interrupts


_context = None


def configure_worker(train_data, train_labels, test_data, is_rgb, compiler):
    global _context
    _context = (train_data, train_labels, test_data, is_rgb, compiler)


def _features(func, data, indices, is_rgb):
    rows = []
    for index in indices:
        sample = data[index]
        value = func(sample[0, :, :], sample[1, :, :], sample[2, :, :]) if is_rgb else func(sample[:, :])
        rows.append(np.asarray(value[0]))
    return np.asarray(rows)


def evaluate_member(task):
    slot, individual, indices, classifier_idx, seed = task
    try:
        train_data, labels, test_data, is_rgb, compiler = _context
        func = compiler(individual)
        train_features = _features(func, train_data, indices, is_rgb)
        test_features = _features(func, test_data, range(len(test_data)), is_rgb)
        scores, classes = fit_ensemble_member_scores(
            train_features, labels[indices], test_features, classifier_idx, seed)
        return slot, scores, classes, None
    except Exception as exc:
        return slot, None, None, f"{type(exc).__name__}: {exc}"


def _initialize_pool(initializer, initargs):
    ignore_worker_interrupts()
    initializer(*initargs)


def collect_ensemble_scores(tasks, classes, test_count, processes, initializer, initargs=()):
    """Ordered imap preserves the exact serial score accumulation order."""
    if not tasks:
        raise RuntimeError("No Hall-of-Fame individuals available for evaluation")
    processes = min(processes, len(tasks))
    if processes < 1:
        raise ValueError("Evaluation process count must be positive")
    scores = np.zeros((test_count, len(classes)), dtype=float)
    columns = {label: index for index, label in enumerate(classes)}
    valid = 0

    def accumulate(results):
        nonlocal valid
        for slot, matrix, model_classes, error in results:
            if error is not None:
                print(f"Ensemble individual {slot + 1} failed: {error}")
                continue
            for index, label in enumerate(model_classes):
                scores[:, columns[label]] += matrix[:, index]
            valid += 1

    if processes == 1:
        initializer(*initargs)
        accumulate(map(evaluate_member, tasks))
    else:
        with multiprocessing.get_context("spawn").Pool(
                processes=processes, initializer=_initialize_pool,
                initargs=(initializer, initargs)) as pool:
            accumulate(pool.imap(evaluate_member, tasks, chunksize=1))
    if valid == 0:
        raise RuntimeError("No Hall-of-Fame individual produced a valid ensemble model")
    return scores / valid, valid
