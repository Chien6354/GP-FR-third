import csv
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def _class_columns(prefix, class_count):
    return [f"{prefix}_class_{class_label}" for class_label in range(class_count)]


def save_metrics_csv(history, output_path):
    if not history:
        return
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    class_count = len(history[0]["class_weights"])
    fixed_columns = [
        "generation",
        "sampling_mode",
        "valid_individuals",
        "population_size",
        "historical_best_fitness",
        "current_fitness_mean",
        "current_fitness_max",
        "previous_weighted_recall_delta",
    ]
    fieldnames = (
        fixed_columns
        + _class_columns("weight", class_count)
        + _class_columns("mean_recall", class_count)
        + _class_columns("mean_error", class_count)
        + _class_columns("recall_delta", class_count)
    )
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("w", newline="", encoding="utf-8-sig") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        for item in history:
            row = {column: item.get(column, "") for column in fixed_columns}
            for class_label in range(class_count):
                row[f"weight_class_{class_label}"] = item["class_weights"][class_label]
                row[f"mean_recall_class_{class_label}"] = item["mean_class_recalls"][class_label]
                row[f"mean_error_class_{class_label}"] = 1.0 - item["mean_class_recalls"][class_label]
                recall_delta = item.get("recall_delta")
                row[f"recall_delta_class_{class_label}"] = (
                    "" if recall_delta is None else recall_delta[class_label]
                )
            writer.writerow(row)
    os.replace(temporary_path, output_path)


def _generation_ticks(generations):
    tick_count = min(10, len(generations))
    positions = np.linspace(0, len(generations) - 1, tick_count, dtype=int)
    positions = np.unique(positions)
    return positions, [generations[position] for position in positions]


def save_metrics_plot(history, output_path):
    if not history:
        return
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    generations = np.asarray([item["generation"] for item in history])
    recalls = np.asarray([item["mean_class_recalls"] for item in history])
    weights = np.asarray([item["class_weights"] for item in history])
    fitness_mean = np.asarray([item["current_fitness_mean"] for item in history])
    fitness_max = np.asarray([item["current_fitness_max"] for item in history])
    historical_best = np.asarray([item["historical_best_fitness"] for item in history])
    weighted_delta = np.asarray([
        np.nan
        if item.get("previous_weighted_recall_delta") in (None, "")
        else item["previous_weighted_recall_delta"]
        for item in history
    ])

    figure, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    positions, generation_labels = _generation_ticks(generations)
    class_labels = np.arange(recalls.shape[1])

    recall_image = axes[0, 0].imshow(
        recalls, aspect="auto", interpolation="nearest", cmap="viridis", vmin=0, vmax=1
    )
    axes[0, 0].set_title("Mean class OOF recall")
    axes[0, 0].set_xlabel("Class")
    axes[0, 0].set_ylabel("Generation")
    axes[0, 0].set_xticks(class_labels)
    axes[0, 0].set_yticks(positions, generation_labels)
    figure.colorbar(recall_image, ax=axes[0, 0], label="Recall")

    weight_limit = max(float(np.max(weights)), 1.0 / weights.shape[1])
    weight_image = axes[0, 1].imshow(
        weights,
        aspect="auto",
        interpolation="nearest",
        cmap="magma",
        vmin=0,
        vmax=weight_limit,
    )
    axes[0, 1].set_title("Fixed class weights (sampling experiment)")
    axes[0, 1].set_xlabel("Class")
    axes[0, 1].set_ylabel("Generation")
    axes[0, 1].set_xticks(class_labels)
    axes[0, 1].set_yticks(positions, generation_labels)
    figure.colorbar(weight_image, ax=axes[0, 1], label="Weight")

    axes[1, 0].plot(generations, fitness_mean, label="Current mean", linewidth=2)
    axes[1, 0].plot(generations, fitness_max, label="Current max", linewidth=2)
    axes[1, 0].plot(
        generations, historical_best, label="Historical best", linewidth=2, linestyle="--"
    )
    axes[1, 0].set_title("Macro recall fitness")
    axes[1, 0].set_xlabel("Generation")
    axes[1, 0].set_ylabel("Fitness")
    axes[1, 0].set_ylim(0, 1)
    axes[1, 0].grid(alpha=0.25)
    axes[1, 0].legend()

    axes[1, 1].axhline(0, color="black", linewidth=1)
    axes[1, 1].plot(generations, weighted_delta, color="#246bce", linewidth=2)
    axes[1, 1].fill_between(
        generations, 0, weighted_delta, where=weighted_delta >= 0, color="#2d8a55", alpha=0.3
    )
    axes[1, 1].fill_between(
        generations, 0, weighted_delta, where=weighted_delta < 0, color="#c44b4b", alpha=0.3
    )
    axes[1, 1].set_title("Mean recall change from previous generation")
    axes[1, 1].set_xlabel("Generation")
    axes[1, 1].set_ylabel("Weighted recall delta")
    axes[1, 1].grid(alpha=0.25)

    figure.suptitle("GP sampling experiment diagnostics", fontsize=16)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    figure.savefig(temporary_path, format="png", dpi=160)
    plt.close(figure)
    os.replace(temporary_path, output_path)


def save_metrics_artifacts(history, csv_path, plot_path):
    save_metrics_csv(history, csv_path)
    save_metrics_plot(history, plot_path)


def save_sampling_artifacts(history, labels, output_path):
    """Per-generation/class CSV plus lossless sample-level exposure snapshots."""
    if not history:
        return
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["generation", "group", "sampling_mode", "difficulty_source_generation"]
    columns += list(dict.fromkeys(key for item in history for row in item["classes"] for key in row))
    temporary = output_path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for item in history:
            for row in item["classes"]:
                writer.writerow({**{key: item[key] for key in columns[:4]}, **row})
    os.replace(temporary, output_path)
    archive_path = output_path.with_suffix(".npz")
    temporary_archive = archive_path.with_suffix(".npz.tmp")
    with temporary_archive.open("wb") as handle:
        np.savez_compressed(
            handle, labels=np.asarray(labels),
            generations=np.asarray([item["generation"] for item in history]),
            selected_counts=np.asarray([item["selected_counts"] for item in history]),
            class_quotas=np.asarray([item.get("class_quotas", np.full(len(np.unique(labels)), 20)) for item in history]),
            difficulty=np.asarray([
                np.full(len(labels), np.nan) if item["difficulty"] is None else item["difficulty"]
                for item in history
            ]),
        )
    os.replace(temporary_archive, archive_path)
