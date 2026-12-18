"""Experiment 2 only. Keep whole source videos together in the test set."""
import csv
from collections import Counter
from pathlib import Path


def source_id(clip):
    folder = clip.split("/", 1)[0]
    if "_" not in folder:
        return folder
    video, suffix = folder.rsplit("_", 1)
    if not video or not suffix.isdigit():
        raise ValueError(f"Unexpected OMG source path: {clip}")
    return video


def split_omg(root):
    # 不改写原始训练和验证标注。只按来源分组，情绪标签仅用于检查分布。
    train = root / "train_data_with_landmarks.txt"
    original = root / "valid_data_with_landmarks.txt"
    folder = root / "task2"
    folder.mkdir(exist_ok=True)
    valid = folder / "valid_data_with_landmarks.txt"
    test = folder / "test_data_with_landmarks.txt"
    records = {}
    seen = set()

    def scan(path, outputs=None):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in stream:
                if not row.strip():
                    continue
                image, _, _, label, _ = row.split(maxsplit=4)
                clip = image.replace("\\", "/").rsplit("/", 1)[0]
                source = source_id(clip)
                if outputs is None:
                    seen.add(source)
                    split = "train"
                else:
                    split = "validation" if source in seen else "test"
                    outputs[split].write(row)
                record = records.setdefault(clip, [split, source, int(label), 0])
                if record[0] != split or record[2] != int(label):
                    raise ValueError(f"Overlapping clip or inconsistent label: {clip}")
                record[3] += 1

    scan(train)
    with valid.with_suffix(".tmp").open("w", encoding="utf-8", newline="") as val, \
            test.with_suffix(".tmp").open("w", encoding="utf-8", newline="") as tst:
        scan(original, {"validation": val, "test": tst})
    for name in ("train", "validation", "test"):
        rows = [r for r in records.values() if r[0] == name]
        counts = Counter(r[2] for r in rows)
        if set(counts) != set(range(7)):
            raise ValueError(f"{name} lacks classes. Use the complete OMG landmark files.")
        print(name, len(rows), "clips,", len({r[1] for r in rows}), "sources,", sorted(counts.items()))
    with (folder / "clips.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["clip", "split", "source", "label", "raw_frames"])
        writer.writerows([clip, *row] for clip, row in records.items())
    for path in (valid, test):
        path.with_suffix(".tmp").replace(path)
    return train, valid, test


if __name__ == "__main__":
    split_omg(Path(__file__).resolve().parents[1] / "my_work/task2/data/OMGEmotionChallenge")
