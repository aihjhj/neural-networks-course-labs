# 实验三入口。
# 对 RAVDESS 和 OMG 的录音提取两套 OpenSMILE 逐帧描述符，分类时聚合帧概率，附加回归使用片段均值和标准差。
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from course_scope import AUDIO_FEATURES, FEATURE_RESULTS
from pytorch_5.common.datasets_parsers.av_parser import AVDBParser
from pytorch_5.common.feature_regression import fit_clip_regression

from audio_feature_classification_3.accuracy import Accuracy
from audio_feature_classification_3.voice_feature_extraction import OpenSMILE


# 配置名与不同 LLD 特征集合对应。
# 类别名称由数据集各自定义，避免把相同编码当成相同情绪。
CONFIGS = {
    "IS09_emotion": "config/IS09_emotion.conf",
    "eGeMAPSv01a": "config/gemaps/eGeMAPSv01a.conf",
}


DATASET_CONFIGS = {
    "ravdess": {
        "train_root": "Ryerson/Video",
        "train_list": "Ryerson/train_data_with_landmarks(1).txt",
        "test_root": "Ryerson/Video",
        "test_list": "Ryerson/test_data_with_landmarks(1).txt",
        "label_map": {
            2: "calm",
            3: "happy",
            4: "sad",
            5: "angry",
            6: "fearful",
            7: "disgust",
            8: "surprised",
        },
    },
    "omg": {
        "train_root": "OMGEmotionChallenge/frames",
        "train_list": "OMGEmotionChallenge/train_data_with_landmarks.txt",
        "test_root": "OMGEmotionChallenge/frames",
        "test_list": "OMGEmotionChallenge/valid_data_with_landmarks.txt",
        "label_map": {
            0: "anger",
            1: "disgust",
            2: "fear",
            3: "happy",
            4: "neutral",
            5: "sad",
            6: "surprise",
        },
    },
}


# 每段取一帧标注以定位整段 WAV 和片段标签。
# 音频特征的帧数由 OpenSMILE 决定，与图像帧数无关。
def get_data(dataset_root: Path, file_list: Path, max_num_clips: int = 0):
    dataset_parser = AVDBParser(
        str(dataset_root),
        str(file_list),
        max_num_clips=max_num_clips,
        max_num_samples=1,  # 语音按 clip 提取，每个片段只需读 1 帧元数据即可极大提速
        ungroup=False,
        load_image=False,
        load_landmarks=False,
    )
    data = dataset_parser.get_data()
    print(f"Loaded {file_list.name} -> clips count: {len(data)}")
    return data


# 并发调用外部提取器。
# `executor.map` 按原清单顺序返回矩阵，便于与标签配对。
def calc_features(clips, extractor, feature, workers):
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(tqdm(
            executor.map(extractor.process_frames, (clip.wav_rel_path for clip in clips)),
            total=len(clips), desc=f"{feature} audio frames", unit="clip",
        ))


# 用中位数填补、标准化和带 log loss 的 SGDClassifier 拟合声学帧。
# 输出帧级类别和片段级类别，保存模型与逐条结果。
def classification(train_clips, eval_clips, train_features, eval_features, out_dir, label_map, split, feature):
    # 将变长片段矩阵按时间顺序纵向拼接。
    # 根据每段声学帧数复制其真实情绪，保留分段长度供聚合。
    def frame_inputs(clips, matrices):
        lengths = np.asarray([len(matrix) for matrix in matrices])
        targets = np.repeat([int(clip.labels) for clip in clips], lengths)
        return np.concatenate(matrices), targets, lengths

    X_train, y_train, train_lengths = frame_inputs(train_clips, train_features)
    X_eval, y_eval, eval_lengths = frame_inputs(eval_clips, eval_features)
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", SGDClassifier(loss="log_loss", class_weight="balanced", random_state=42)),
    ])
    # 每帧权重与片段长度成反比，使长录音不会只因帧多就主导拟合。
    # 归一化后的权重均值为 1。
    weights = np.repeat(1.0 / train_lengths, train_lengths)
    model.fit(X_train, y_train, clf__sample_weight=weights / weights.mean())
    probabilities = model.predict_proba(X_eval)
    classes = model.classes_
    frame_prediction = classes[np.argmax(probabilities, axis=1)]
    # 从帧数得到各段起点，按片段和类别加总预测概率再取最大值。
    # 每段内各类别同除帧数，最大值位置不变。
    starts = np.r_[0, np.cumsum(eval_lengths[:-1])]
    clip_prediction = classes[np.argmax(np.add.reduceat(probabilities, starts, axis=0), axis=1)]
    clip_target = np.asarray([int(clip.labels) for clip in eval_clips])
    save_evaluation(out_dir, feature, split, label_map, clip_target, eval_lengths,
                    frame_prediction, clip_prediction)
    np.savez_compressed(out_dir / "frame_clip_predictions.npz", lengths=eval_lengths,
                        frame_target=y_eval, frame_prediction=frame_prediction,
                        clip_target=clip_target, clip_prediction=clip_prediction)
    dump(model, out_dir / "frame_model.joblib", compress=3)


# 分别调用帧级和片段级评价方法，两者均基于片段情绪标注。
# 汇总样本数、准确率、宏 F1 与加权 F1。
def save_evaluation(folder, feature, split, label_map, clip_target, lengths, frame_prediction, clip_prediction):
    evaluator = Accuracy(clip_target, feature, folder, label_map, frame_lengths=lengths)
    frame_metrics = evaluator.by_frames(frame_prediction, prefix="frame")
    clip_metrics = evaluator.by_clips(clip_prediction, prefix="clip")
    rows = []
    for level, metrics, prediction in (("frame", frame_metrics, frame_prediction),
                                       ("clip", clip_metrics, clip_prediction)):
        rows.append({"split": split, "level": level, "samples": len(prediction),
                     "target_annotation": "clip emotion", "accuracy": metrics["acc"],
                     "macro_f1": metrics["macro_f1"], "weighted_f1": metrics["weighted_f1"]})
    temporary = folder / "frame_clip_metrics.tmp"
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(folder / "frame_clip_metrics.csv")


# 从既有模型和预测复算 CSV 与混淆矩阵。
# 复算前检查重复展开的片段标签等于保存的帧标签。
def refresh_saved_evaluation(folder, feature, split, label_map):
    predictions = folder / "frame_clip_predictions.npz"
    if not predictions.is_file() or not (folder / "frame_model.joblib").is_file():
        return False
    with np.load(predictions) as saved:
        clip_target, lengths = saved["clip_target"], saved["lengths"]
        if not np.array_equal(saved["frame_target"], np.repeat(clip_target, lengths)):
            raise ValueError(f"{folder}: frame labels do not agree with clip labels and lengths")
        save_evaluation(folder, feature, split, label_map, clip_target, lengths,
                        saved["frame_prediction"], saved["clip_prediction"])
    return True


# 每段沿时间轴对有限值求均值、总体标准差，拼成固定长度。
# 整列缺失时输出 NaN，由回归流水线填补。
def clip_statistics(matrices):
    rows = []
    for matrix in matrices:
        matrix = matrix.astype(np.float64)
        valid = np.isfinite(matrix)
        count = valid.sum(axis=0)
        denominator = np.maximum(count, 1)
        means = np.where(valid, matrix, 0).sum(axis=0) / denominator
        variances = np.where(valid, (matrix - means) ** 2, 0).sum(axis=0) / denominator
        statistics = np.concatenate([means, np.sqrt(variances)])
        statistics[np.tile(count == 0, 2)] = np.nan
        rows.append(statistics)
    return np.stack(rows)


# 校验同一数据划分所需模型、预测、指标表和四幅混淆矩阵齐备，用于决定是否重跑。
def has_audio_results(folder, split):
    csv_path = folder / "frame_clip_metrics.csv"
    if not all((folder / name).is_file() for name in
               ("frame_clip_metrics.csv", "frame_clip_predictions.npz", "frame_model.joblib")):
        return False
    metrics = pd.read_csv(csv_path)
    return (set(metrics["split"]) == {split} and set(metrics["level"]) == {"frame", "clip"}
            and all((folder / f"{folder.name}_{level}{suffix}.png").is_file()
                    for level in ("frame_frames", "clip_clips")
                    for suffix in ("_confusion_matrix", "_normalized_confusion_matrix")))


# 解析数据集、线程数和实验类型。
# 按数据集及特征配置运行，最终把可验证的分类结果合并为总表。
def main():
    parser = argparse.ArgumentParser(description="Task 3: compare two OpenSMILE LLD feature sets")
    parser.add_argument("--dataset", choices=["all", *DATASET_CONFIGS], default="all")
    parser.add_argument("--workers", type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--regression-only", action="store_true", help="Fit the additional OMG regressors")
    mode.add_argument("--classification-only", action="store_true", help="Evaluate the audio classifiers")
    args = parser.parse_args()
    if args.regression_only and args.dataset == "ravdess":
        parser.error("regression is available only for OMG")
    if args.workers < 1:
        parser.error("--workers must be positive")

    data = PROJECT_ROOT / "my_work" / "data"
    opensmile = data / "opensmile-2.3.0"
    output = FEATURE_RESULTS[3]
    for dataset, cfg in DATASET_CONFIGS.items():
        if args.dataset not in ("all", dataset) or (args.regression_only and dataset != "omg"):
            continue
        split = "test" if dataset == "ravdess" else "validation"
        clips = None
        for feature in AUDIO_FEATURES:
            # 先检查是否能复用完整输出或仅重生成评估产物。
            # 只有仍需拟合时才读取录音并运行特征提取。
            folder = output / dataset / feature
            folder.mkdir(parents=True, exist_ok=True)
            classify = not args.regression_only and not has_audio_results(folder, split)
            if classify and refresh_saved_evaluation(folder, feature, split, cfg["label_map"]):
                classify = False
            regress = dataset == "omg" and not args.classification_only
            if not (classify or regress):
                continue
            if clips is None:
                clips = (get_data(data / cfg["train_root"], data / cfg["train_list"]),
                         get_data(data / cfg["test_root"], data / cfg["test_list"]))
            extractor = OpenSMILE(opensmile, opensmile / CONFIGS[feature],
                                  tmp_dir=PROJECT_ROOT / "my_work" / "opensmile_required")
            train_features, eval_features = (
                calc_features(items, extractor, feature, args.workers) for items in clips
            )
            if classify:
                classification(*clips, train_features, eval_features, folder,
                               cfg["label_map"], split, feature)
            # 连续值回归仅用于 OMG。
            # 64 维 IS09 与 46 维 eGeMAPS 片段特征来自各帧描述符的均值和标准差。
            if regress:
                train_clips, eval_clips = clips
                fit_clip_regression(clip_statistics(train_features), train_clips,
                                    clip_statistics(eval_features), eval_clips,
                                    data / cfg["test_root"], folder / "regression")

    if args.regression_only:
        return
    tables = []
    for dataset in DATASET_CONFIGS:
        split = "test" if dataset == "ravdess" else "validation"
        for feature in AUDIO_FEATURES:
            folder = output / dataset / feature
            if has_audio_results(folder, split):
                metrics = pd.read_csv(folder / "frame_clip_metrics.csv")
                tables.append(metrics.assign(dataset=dataset, feature=feature,
                                             classifier="SGDClassifier(log_loss)"))
    if tables:
        pd.concat(tables, ignore_index=True).to_csv(output / "task3_summary.csv", index=False)
    print(f"Task 3 results: {output}", flush=True)


if __name__ == "__main__":
    main()
