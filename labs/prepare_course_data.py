# 将课程原始分卷归档解包并规整数据目录，同时盘点各划分的图片、录音、类别和片段数量。
"""Extract the original course data and record the evaluation split inventory."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from restore_course_data import PART_SIZES, SHARE


ROOT = Path(__file__).resolve().parent
WORK = ROOT / "my_work"
DOWNLOADS = WORK / "downloads"
DATA = WORK / "data"
UNRAR = WORK / "tools" / "UnRAR.exe"
OMG_NAMES = {
    "train": "omg_TrainVideos",
    "valid": "omg_ValidVideos",
    "test": "omg_TestVideos",
}


# 用参数列表调用项目中的 UnRAR 程序，解包失败时将非零退出状态交给调用方。
def rar(args):
    return subprocess.run([str(UNRAR), *map(str, args)], check=True)


# 解包到指定目录并在成功后写入完成标记。
# 通过 overwrite 控制是否允许覆盖已有文件。
def extract_once(archive, destination, *members, overwrite=True):
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / f".{archive.stem}.extracted"
    if marker.exists():
        return
    print(f"Extracting {archive.name} to {destination}", flush=True)
    rar(["x", "-p-", "-o+" if overwrite else "-o-", "-idq", archive, *members,
         str(destination) + os.sep])
    marker.touch()


# 搜索带有可选数字后缀的标注文件名，并用排序得到稳定的选择。
def find_split(root, split):
    candidates = sorted(p for p in root.rglob("*.txt") if re.fullmatch(
        rf"{split}_data_with_landmarks(?:\s*\(\d+\))?\.txt", p.name, re.IGNORECASE
    ))
    if not candidates:
        raise FileNotFoundError(f"Missing {split} annotation in {root}")
    return candidates[0]


# 若有官方 CSV，则用视频名和片段名匹配课程标注。
# 核对原始两列的唤醒度、效价顺序，报告匹配数和最大偏差。
def confirm_omg_labels(file_list, split):
    official_names = {"train": "omg_TrainVideos.csv", "valid": "omg_ValidationVideos.csv",
                      "test": "omg_TestVideos_WithLabels.csv"}
    labels_file = DOWNLOADS / "omg_official" / official_names[split]
    if not labels_file.is_file():
        return None
    with labels_file.open(encoding="utf-8-sig", newline="") as file:
        official = {(row["video"], row["utterance"]): row for row in csv.DictReader(file)}

    seen = set()
    matched = 0
    max_label_error = 0.0
    with file_list.open(encoding="utf-8-sig") as file:
        for line in file:
            fields = line.split()
            if not fields:
                continue
            relative = Path(fields[0].replace("\\", "/"))
            # 课程清单按帧重复同一片段标签，使用父目录键让每段在官方标签核对时只计一次。
            key = relative.parent.parent.name, relative.parent.name
            if key in seen:
                continue
            seen.add(key)
            if key in official:
                row = official[key]
                matched += 1
                max_label_error = max(max_label_error,
                                      abs(float(fields[1]) - float(row["arousal"])),
                                      abs(float(fields[2]) - float(row["valence"])))
    result = {"course_clips": len(seen), "official_rows": len(official),
              "matched_clips": matched, "max_arousal_valence_error": max_label_error}
    print(f"OMG {split} label audit: {result}", flush=True)
    if not matched or max_label_error > 0.01:
        raise ValueError(f"OMG {split}: check the alignment of the course and official labels")
    return result


# 按数据集和划分逐行统计帧、唯一片段、类别分布和缺失媒体。
# 检查片段是否在划分间重复并保存 JSON 盘点报告。
def snapshot_annotations():
    ravdess = DATA / "Ryerson"
    omg = DATA / "OMGEmotionChallenge"
    official_dir = DOWNLOADS / "omg_official"
    inventory = {"archive_source": SHARE, "datasets": {}}
    split_files = {
        "RAVDESS": [ravdess / "train_data_with_landmarks(1).txt", ravdess / "test_data_with_landmarks(1).txt"],
        "AFEW-VA": [DATA / "AFEW-VA" / f"{split}_data_with_landmarks.txt" for split in ("train", "test")],
        "OMG": [omg / f"{split}_data_with_landmarks.txt" for split in ("train", "valid", "test")],
    }
    for dataset, paths in split_files.items():
        seen = set()
        stats = inventory["datasets"][dataset] = {}
        for path in paths:
            split = path.name.split("_", 1)[0]
            if not path.is_file():
                stats[split] = {"status": "missing"}
                continue
            frames = 0
            clips = set()
            labels = {}
            missing_frames = 0
            missing_audio = 0
            frame_root = path.parent / {"RAVDESS": "Video", "AFEW-VA": "crop", "OMG": "frames"}[dataset]
            with path.open(encoding="utf-8-sig") as file:
                for line in file:
                    fields = line.split()
                    if not fields:
                        continue
                    relative = Path(fields[0].replace("\\", "/"))
                    clip = relative.parent.as_posix()
                    frames += 1
                    if not (frame_root / relative).is_file():
                        missing_frames += 1
                    # 帧文件每行检查一次，类别和 WAV 路径仅在首次遇到该片段时检查，计数单位不同。
                    if clip not in clips:
                        if len(fields) == 140:
                            labels[fields[3]] = labels.get(fields[3], 0) + 1
                        if dataset == "OMG":
                            wav_path = path.parent / "wave" / (clip + ".wav")
                            missing_audio += not wav_path.is_file()
                        elif dataset == "RAVDESS":
                            clip_path = relative.parent
                            wav_name = clip_path.stem
                            if wav_name.startswith("01-"):
                                wav_name = "03-" + wav_name[3:]
                            wav_path = path.parent / "Audio" / clip_path.parent / (wav_name + ".wav")
                            missing_audio += not wav_path.is_file()
                    clips.add(clip)
            # 已见片段集用于检查不同划分之间的重复。
            # 官方标签核验的信息仅在存在官方对照文件时产生。
            overlap = len(seen & clips)
            if overlap and dataset != "AFEW-VA":
                raise ValueError(f"{dataset} {split}: {overlap} clips are shared by splits")
            seen.update(clips)
            stats[split] = {"frames": frames, "clips": len(clips), "missing_frames": missing_frames,
                            "clip_labels": labels, "overlap_with_earlier_splits": overlap,
                            "file": str(path.relative_to(ROOT))}
            if dataset == "OMG":
                stats[split]["official_label_audit"] = confirm_omg_labels(path, split)
            if dataset != "AFEW-VA":
                stats[split]["missing_audio_clips"] = missing_audio
    labels_file = official_dir / "omg_TestVideos_WithLabels.csv"
    if labels_file.is_file():
        with labels_file.open(encoding="utf-8-sig", newline="") as file:
            inventory["official_omg_test_labels"] = sum(1 for _ in csv.DictReader(file))
    report = ROOT / "results" / "data_inventory.json"
    report.parent.mkdir(exist_ok=True)
    report.write_text(json.dumps(inventory, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Dataset inventory: {report}", flush=True)


# 解开训练、验证以及可用的测试分包，补齐规范标注名并检查帧和 WAV 目录。
def prepare_omg(archives):
    output = DATA / "OMGEmotionChallenge"
    for split, name in OMG_NAMES.items():
        archive = archives / "OMGEmotionChallenge" / f"{name}.rar"
        if not archive.is_file():
            if split == "test":
                continue
            raise FileNotFoundError(archive)
        extract_once(archive, output)
        canonical = output / f"{split}_data_with_landmarks.txt"
        if not canonical.exists():
            alias = find_split(output, split)
            shutil.copyfile(alias, canonical)
        confirm_omg_labels(canonical, split)
    for directory in ("frames", "wave"):
        if not (output / directory).is_dir():
            raise FileNotFoundError(output / directory)


# 解开 RAVDESS，将平铺结构归入 Ryerson，补齐训练和测试的标准清单名并检查音频、视频目录。
def prepare_ravdess(archive):
    extract_once(archive, DATA)
    output = DATA / "Ryerson"
    # Some archives already include the Ryerson wrapper. Accept a flat archive too.
    if not (output / "Video").is_dir() and (DATA / "Video").is_dir():
        output.mkdir(exist_ok=True)
        for pattern in ("Audio", "Video", "*data_with_landmarks*.txt"):
            for path in DATA.glob(pattern):
                path.replace(output / path.name)
    for split in ("train", "test"):
        canonical = output / f"{split}_data_with_landmarks(1).txt"
        if not canonical.exists():
            shutil.copyfile(find_split(output, split), canonical)
    for directory in ("Video", "Audio"):
        if not (output / directory).is_dir():
            raise FileNotFoundError(output / directory)


# 检查六个分卷的实际字节数，再依次解包、规整目录、写准备标记和数据盘点。
# `--wait` 可等待尚未完成的下载。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true", help="Wait for the six downloads")
    args = parser.parse_args()
    archives = DOWNLOADS / "unpacked"
    paths = [DOWNLOADS / f"data.part{number}.rar" for number in range(1, 7)]
    while True:
        missing = [p.name for p, size in zip(paths, PART_SIZES)
                   if not p.is_file() or p.stat().st_size != size]
        if not missing:
            break
        if not args.wait:
            parser.error(f"Incomplete course downloads: {', '.join(missing)}")
        print(f"Waiting for: {', '.join(missing)}", flush=True)
        time.sleep(30)

    # 分卷只需把首卷交给 UnRAR，它会依次读取其余卷。
    # 先取出内部归档，再按数据集处理。
    extract_once(paths[0], archives, overwrite=False)
    prepare_omg(archives)
    (DATA / "OMGEmotionChallenge" / ".course_ready").touch()
    prepare_ravdess(archives / "Ryerson.rar")
    (DATA / "Ryerson" / ".course_ready").touch()
    prepare_afew = DATA / "AFEW-VA"
    extract_once(archives / "AFEW-VA.rar", prepare_afew)
    for split in ("train", "test"):
        canonical = prepare_afew / f"{split}_data_with_landmarks.txt"
        if not canonical.exists():
            shutil.copyfile(find_split(prepare_afew, split), canonical)
    snapshot_annotations()


if __name__ == "__main__":
    main()
