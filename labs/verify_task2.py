"""Check the source split and reproduce classification and regression scores."""
import argparse
from pathlib import Path
from collections import Counter
from hashlib import sha256

import numpy as np
import pandas as pd

from report_results import collect, BASE

OMG = Path(__file__).resolve().parent / "my_work/task2/data/OMGEmotionChallenge"
split_dir = OMG / "task2"


def verify_split():
    clips = pd.read_csv(split_dir / "clips.csv", dtype={"source": str}).set_index("clip")
    assert clips.index.is_unique
    groups = {s: clips[clips.split == s] for s in ("train", "validation", "test")}
    assert [len(t) for t in groups.values()] == [1954, 125, 101]
    assert sum(map(len, groups.values())) == len(clips)
    sources = {s: set(t.source) for s, t in groups.items()}
    assert sources["validation"] <= sources["train"]
    assert not (sources["train"] | sources["validation"]) & sources["test"]
    assert [len(s) for s in sources.values()] == [110, 14, 20]
    counts, targets = Counter(), {}
    previous = None
    hashes = {"validation": sha256(), "test": sha256()}
    for name in ("train", "valid"):
        with (OMG / f"{name}_data_with_landmarks.txt").open("rb") as stream:
            for raw in stream:
                if not raw.strip():
                    continue
                image, a, v, label, _ = raw.decode("utf-8-sig").split(maxsplit=4)
                key = image.replace("\\", "/").rsplit("/", 1)[0]
                if key != previous:
                    assert not counts[key]
                    previous = key
                    row = clips.loc[key]
                    assert row.source == key.split("/")[0].split("_")[0]
                    assert row.label == int(label)
                    targets[key] = (float(v), float(a))
                assert row.label == int(label)
                assert targets[key] == (float(v), float(a))
                assert (row.split == "train") == (name == "train")
                if name == "valid":
                    hashes[row.split].update(raw)
                counts[key] += 1
    assert dict(counts) == clips.raw_frames.to_dict()
    for split, digest in hashes.items():
        name = "valid" if split == "validation" else "test"
        path = split_dir / f"{name}_data_with_landmarks.txt"
        assert sha256(path.read_bytes()).digest() == digest.digest()
    return groups, pd.DataFrame.from_dict(targets, orient="index", columns=["valence", "arousal"])


def verify_regression(split, groups, targets):
    folder = BASE / "omg/regression"
    if split == "validation":
        folder /= split
    pred = pd.read_csv(folder / "predictions.csv").set_index("clip")
    score = pd.read_csv(folder / "metrics.csv").set_index("target")
    assert pred.index.equals(groups[split].index)
    for axis in ("valence", "arousal"):
        true = targets.loc[pred.index, axis].to_numpy()
        guess = pred[f"prediction_{axis}"].to_numpy()
        baseline = targets.loc[groups["train"].index, axis].mean()
        np.testing.assert_allclose(true, pred[f"target_{axis}"], atol=1e-7)
        np.testing.assert_allclose(baseline, pred[f"baseline_{axis}"], atol=1e-7)
        diff = guess - true
        ccc = 2 * np.cov(true, guess, ddof=0)[0, 1] / (true.var() + guess.var() + diff.mean()**2)
        actual = [abs(diff).mean(), np.mean(diff**2)**.5, ccc, np.mean((baseline-true)**2)**.5]
        np.testing.assert_allclose(actual, score.loc[axis, ["mae", "rmse", "ccc", "baseline_rmse"]], atol=1e-7)
        assert score.loc[axis, split + "_clips"] == len(pred)


def replay_models():
    """Run saved models on the original evaluation landmarks, without refitting."""
    from joblib import load
    from video_feature_classification_2.main import read_features, clip_features
    from course_scope import VIDEO_FEATURE_SETS, VIDEO_CLASSIFIER

    ryerson = OMG.parent / "Ryerson"
    for dataset, split, root, path in [
        ("ryerson", "test", ryerson / "Video", ryerson / "test_data_with_landmarks(1).txt"),
        ("omg", "validation", OMG / "frames", split_dir / "valid_data_with_landmarks.txt"),
        ("omg", "test", OMG / "frames", split_dir / "test_data_with_landmarks.txt"),
    ]:
        folder = BASE / dataset
        out = folder if split == "test" else folder / split
        data = read_features(root, path)
        x, y, clips = data
        stored = np.load(out / f"{VIDEO_CLASSIFIER}_predictions.npz")
        np.testing.assert_array_equal(stored["target"], y)
        ids = [Path(c.folder_rel_path).relative_to(root).as_posix() for c in clips]
        np.testing.assert_array_equal(np.load(out / "evaluation_labels.npz")["clip_ids"], ids)
        for name, width in VIDEO_FEATURE_SETS.items():
            relative = Path(".") if width == 236 else Path("feature_comparison") / name
            fit = load(folder / relative / "model.joblib")
            values = fit["scaler"].transform(fit["imputer"].transform(x[:, :width]))
            expected = (stored["prediction"] if width == 236 else
                        np.load(out / relative / "predictions.npz")["frame_prediction"])
            np.testing.assert_array_equal(fit["model"].predict(values), expected)
        if dataset == "omg":
            reg = folder / "regression"
            pred = pd.read_csv((reg if split == "test" else reg / split) / "predictions.csv")
            replay = load(reg / "model.joblib").predict(clip_features(data)[0])
            np.testing.assert_allclose(replay, pred[["prediction_valence", "prediction_arousal"]], atol=1e-6)
    print("Saved models reproduced all evaluation predictions.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so all split and model checks are active.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", action="store_true", help="Also replay trusted local models")
    args = parser.parse_args()
    groups, targets = verify_split()
    print("OMG split OK. 1954 train, 125 validation, 101 test. No test source overlap.")
    for split in ("validation", "test"):
        folder = BASE / "omg"
        if split == "validation":
            folder /= split
        table = pd.read_csv(folder / "clip_predictions.csv").set_index("clip")
        assert table.index.equals(groups[split].index)
        assert np.array_equal(table.label, groups[split].label)
        verify_regression(split, groups, targets)
        collect("omg", split, folder, charts=False)
    collect("ryerson", "test", BASE / "ryerson", charts=False)
    print("All three feature sets and both regression targets verified.")
    if args.models:
        replay_models()
