"""Recompute appendix tables and paired confusion matrices from Task 2 predictions."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from course_scope import FEATURE_RESULTS, VIDEO_FEATURE_SETS, VIDEO_CLASSIFIER
from video_feature_classification_2.accuracy import aggregate_clip_predictions

ROOT = Path(__file__).resolve().parent
BASE = FEATURE_RESULTS[2]
FIGURES = ROOT / "reports/LaTeX/figures"


def draw(matrices, classes, file, counts):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.1), layout="constrained")
    for ax, matrix, title in zip(axes, matrices, ["Frames", "Clips"]):
        rates = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
        ax.set(xticks=range(7), yticks=range(7), xticklabels=classes, yticklabels=classes,
               xlabel="Predicted class", ylabel="True class")
        ax.set_title(f"{title}   (n = {matrix.sum():,})", weight="bold", pad=10)
        ax.tick_params(length=0, pad=6)
        for i, j in np.ndindex(matrix.shape):
            value = rates[i, j]
            label = f"{matrix[i,j]}\n{value:.1%}" if counts else f"{value:.2f}"
            ax.text(j, i, label, ha="center", va="center", fontsize=10 if counts else 12,
                    color="white" if value > 0.55 else "#102c48")
    fig.savefig(file, dpi=200, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def collect(dataset, split, folder, charts=True):
    summary = pd.read_csv(folder / "feature_comparison/summary.csv").set_index("feature_count")
    predictions = pd.read_csv(folder / "clip_predictions.csv")
    labels = np.load(folder / "evaluation_labels.npz")
    full = np.load(folder / f"{VIDEO_CLASSIFIER}_predictions.npz")
    lengths = labels["test_clip_lengths"]
    classes = np.arange(7) + (2 if dataset == "ryerson" else 0)
    assert str(labels["split"]) == split
    assert np.array_equal(predictions["clip"], labels["clip_ids"])
    assert np.array_equal(predictions["frames"], lengths)
    assert np.array_equal(predictions["label"], full["clip_target"])
    assert np.array_equal(full["target"], np.repeat(labels["test_clip_labels"], lengths))
    rows, per_class = [], []
    for name, width in VIDEO_FEATURE_SETS.items():
        variant = folder / "feature_comparison" / name
        data = full if width == 236 else np.load(variant / "predictions.npz")
        frames = data["prediction" if width == 236 else "frame_prediction"]
        clips = aggregate_clip_predictions(frames, lengths)
        assert np.array_equal(clips, data["clip_prediction"])
        assert np.array_equal(clips, predictions[f"prediction_{width}"])
        matrices = []
        for level, actual, predicted in [("frame", full["target"], frames), ("clip", full["clip_target"], clips)]:
            matrix = confusion_matrix(actual, predicted, labels=classes)
            matrices.append(matrix)
            macro = f1_score(actual, predicted, average="macro", zero_division=0)
            accuracy = accuracy_score(actual, predicted)
            weighted = f1_score(actual, predicted, average="weighted", zero_division=0)
            assert np.isclose(macro, summary.loc[width, level + "_macro_f1"])
            assert np.isclose(accuracy, summary.loc[width, level + "_accuracy"])
            rows.append([dataset, split, width, level, len(actual), accuracy, macro, weighted])
            for label, count, score in zip(classes, matrix.sum(axis=1),
                                            f1_score(actual, predicted, labels=classes, average=None, zero_division=0)):
                per_class.append([dataset, split, width, level, label, count, score])
        if charts and split == "test":
            draw(matrices, classes, FIGURES / f"task02-{dataset}-{width}-confusion.png", True)
            if width == 236:
                draw(matrices, classes, FIGURES / ("task02-02.png" if dataset == "omg" else "task02-01.png"), False)
    return rows, per_class


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    results, scores = [], []
    for dataset, split in [("ryerson", "test"), ("omg", "validation"), ("omg", "test")]:
        folder = BASE / dataset
        rows, per_class = collect(dataset, split, folder if split == "test" else folder / split)
        results.extend(rows)
        scores.extend(per_class)
    common = ["dataset", "split", "width", "level"]
    table = pd.DataFrame(results, columns=common + ["count", "accuracy", "macro_f1", "weighted_f1"])
    table.to_csv(BASE / "metrics.csv", index=False)
    pd.DataFrame(scores, columns=common + ["label", "count", "f1"]).to_csv(BASE / "per_class.csv", index=False)
    print(table.round(4).to_string(index=False))
