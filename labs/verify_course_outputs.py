# 独立核验六个已保存的实验结果。
# 读取模型、配置、预测、标签及运行历史，按实验协议复算指标和覆盖数量。
"""Independently check stored predictions and checkpoints while the course runs."""

import argparse
import subprocess
import sys
import csv
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from joblib import load
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, silhouette_score
from sklearn.preprocessing import StandardScaler
import torch
import yaml

from video_feature_classification_2.accuracy import CLIP_AGGREGATION, aggregate_clip_predictions
from course_scope import (
    TASK6_CNN, TASK6_ENTRY, AUDIO_FEATURES, DEEP_FOLDERS, DEEP_GROUPS, DEEP_RUN_PREFIXES, DEEP_SUMMARIES,
    FEATURE_RESULTS, REQUIRED, RESULTS, TASK4_RESNET_REPORT, TASK5_STRIDES, VIDEO_CLASSIFIER, VIDEO_FEATURE_SETS, VISUAL_FEATURES,
    required_snapshots, task4_resnet_pair,
)


ROOT = RESULTS.parent
TERMINAL = {"complete", "failed", "missing_data"}
SPLITS = {
    "train": ROOT / "my_work/data/OMGEmotionChallenge/train_data_with_landmarks.txt",
    "validation": ROOT / "my_work/data/OMGEmotionChallenge/valid_data_with_landmarks.txt",
    "test": ROOT / "my_work/data/OMGEmotionChallenge/test_data_with_landmarks.txt",
}


# 将存在的 CSV 读取为字典行列表，兼容 UTF-8 BOM。
# 缺失文件返回空列表，让调用方结合运行状态判断。
def read_csv(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


# 读取 UTF-8 JSON，文件尚未生成时返回空字典。
def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


# 用绝对误差容限比较复算值和保存值，失败信息带上实验、指标或轮次。
def compare(actual, recorded, label, tolerance=0.000051):
    if not math.isclose(float(actual), float(recorded), rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"{label}: recomputed {actual:.7f}, recorded {recorded}")


# 读取 OMG 标注并按片段平均连续目标。
# 媒体示例的清单是完整参考的真子集时，使用随包保存的完整参考标签。
@lru_cache(maxsize=2)
def annotations(path):
    split = next((label for label, expected in SPLITS.items() if expected == path), None)
    saved = (read_json(RESULTS / "evaluation_reference" / f"omg_{split}.json")
             if split in ("train", "validation") else {})
    clips = defaultdict(list)
    try:
        with path.open(encoding="utf-8-sig") as source:
            for row in source:
                if row.strip():
                    image, arousal, valence, *_ = row.split(maxsplit=4)
                    clip = image.replace("\\", "/").rsplit("/", 1)[0]
                    clips[clip].append((float(valence), float(arousal)))
    except FileNotFoundError:
        if not saved:
            raise
    # 完整数据可能另存于用户设备。
    # 本包内的参考标签用于在只有阅读示例时复算正式结果。
    if saved and clips.keys() < saved.keys():
        # The reading sample contains a strict subset of the archived clips.
        return {clip: (int(entry[0]), np.asarray(entry[1:])) for clip, entry in saved.items()}
    return {clip: (len(targets), np.mean(targets, axis=0)) for clip, targets in clips.items()}


# 读出训练中未见源视频的验证片段 ID 集合，供验证子集诊断。
@lru_cache(maxsize=1)
def unseen_source_clips():
    path = RESULTS / "validation_unseen_source_clips.txt"
    return set(path.read_text(encoding="utf-8").splitlines()) if path.is_file() else set()


# 首先核对输入目标与参考片段顺序相符，再构造对应的布尔掩码。
def unseen_source_mask(targets):
    official = annotations(SPLITS["validation"])
    expected = np.asarray([target for _, target in official.values()])
    if targets.shape != expected.shape or not np.allclose(targets, expected, rtol=0, atol=1e-6):
        raise ValueError("Saved validation labels could not be aligned to original clip IDs")
    return np.asarray([clip in unseen_source_clips() for clip in official])


# 检查预期图像文件数量及 PNG 文件签名，快速排查没有输出或生成中断的图。
def verify_pngs(paths, expected):
    paths = list(paths)
    if len(paths) != expected:
        raise ValueError(f"Expected {expected} charts, found {len(paths)}")
    for path in paths:
        with path.open("rb") as chart:
            if chart.read(8) != bytes.fromhex("89504e470d0a1a0a"):
                raise ValueError(f"Invalid PNG chart: {path}")


# 确认两套特征共用样本，独立计算 PCA、t-SNE 与原特征空间的轮廓系数，并检查 1,000 轮 KL 记录。
def verify_visualization():
    folder = FEATURE_RESULTS[1]
    rows = read_csv(folder / "feature_comparison.csv")
    if [row["Features"] for row in rows] != list(VISUAL_FEATURES):
        raise ValueError("Task 1 requires the raw baseline and aligned geometry")
    shared_labels = None
    for row in rows:
        variant = folder / row["Features"]
        with np.load(variant / "embeddings.npz") as data:
            labels = data["labels"]
            if set(data.files) != {"labels", "pca", "torch_tsne"} or len(labels) != int(row["Clips"]):
                raise ValueError("Unexpected embeddings or sample count in Task 1")
            if shared_labels is not None and not np.array_equal(shared_labels, labels):
                raise ValueError("Task 1 feature variants use different samples")
            shared_labels = labels
            # 在保存的二维坐标上直接复算轮廓系数，无需重复训练 t-SNE。
            for score, coordinates in (("PCA", "pca"), ("PyTorch_tSNE", "torch_tsne")):
                compare(silhouette_score(data[coordinates], labels), row[score], score, 1e-6)
        features = np.load(variant / "feature_matrix.npy")
        compare(silhouette_score(StandardScaler().fit_transform(features), shared_labels),
                row["FeatureSpace"], "standardized feature silhouette", 1e-6)
        history = read_csv(variant / "tsne_loss_history.csv")
        if (int(row["Epochs"]) != 1000 or [int(epoch["epoch"]) for epoch in history] != list(range(1, 1001))
                or any(not math.isfinite(float(epoch["kl_divergence"])) for epoch in history)):
            raise ValueError("Task 1 requires 1,000 consecutive t-SNE epochs")
        compare(history[-1]["kl_divergence"], row["FinalKL"], "final KL", 1e-8)
        verify_pngs([variant / "tsne_comparison.png"], 1)
    return {"verified_variants": len(rows), "methods": ["PCA", "PyTorch t-SNE"]}


# 校验三个视觉特征维数、模型设置、样本对齐和投票结果，并逐组重算帧和片段 Macro-F1。
def verify_video_feature_comparison(folder, actual, lengths, clip_labels, full_prediction):
    directory = folder / "feature_comparison"
    rows = read_csv(directory / "summary.csv")
    if [row["feature_set"] for row in rows] != list(VIDEO_FEATURE_SETS):
        raise ValueError(f"{folder.name}: feature comparison must cover all three landmark representations")
    full_name = list(VIDEO_FEATURE_SETS)[-1]
    output = {}
    expected_params = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced", random_state=42).get_params()
    for row in rows:
        name = row["feature_set"]
        width = VIDEO_FEATURE_SETS[name]
        if int(row["feature_count"]) != width:
            raise ValueError(f"{folder.name} {name}: wrong feature count")
        if name == full_name:
            frame_prediction = full_prediction
            clip_prediction = aggregate_clip_predictions(frame_prediction, lengths)
            model_path = folder / "model.joblib"
        else:
            variant = directory / name
            model_path = variant / "model.joblib"
            with np.load(variant / "predictions.npz") as saved:
                frame_prediction, clip_prediction = saved["frame_prediction"], saved["clip_prediction"]
            if not np.array_equal(clip_prediction, aggregate_clip_predictions(frame_prediction, lengths)):
                raise ValueError(f"{folder.name} {name}: clip predictions disagree with frame votes")
            verify_pngs(variant.glob("*confusion_matrix.png"), 4)
        # 校验载入的逻辑回归参数与固定实验设计一致，填补器输入维数应等于该组保存的特征宽度。
        model = load(model_path)
        classifier = model["model"]
        if (type(classifier) is not LogisticRegression or classifier.get_params() != expected_params
                or model["imputer"].n_features_in_ != width or frame_prediction.shape != actual.shape
                or not np.isin(frame_prediction, np.unique(actual)).all()):
            raise ValueError(f"{folder.name} {name}: wrong model or frame predictions")
        result = {
            "feature_count": width,
            "frame_macro_f1": f1_score(actual, frame_prediction, average="macro", zero_division=0),
            "clip_macro_f1": f1_score(clip_labels, clip_prediction, average="macro", zero_division=0),
        }
        for metric in ("frame_macro_f1", "clip_macro_f1"):
            compare(result[metric], row[metric], f"{folder.name} {name} {metric}", 1e-8)
        output[name] = result
    return output


def task2_omg_ids(split):
    train = annotations(SPLITS["train"])
    original = annotations(SPLITS["validation"])
    def source(clip):
        return clip.split("/", 1)[0].rsplit("_", 1)[0]

    seen = {source(clip) for clip in train}
    if train.keys() & original.keys():
        raise ValueError("Duplicate OMG clips")
    ids = [clip for clip in original if (source(clip) in seen) == (split == "validation")]
    if len(ids) != {"validation": 125, "test": 101}[split]:
        raise ValueError("Unexpected OMG split size")
    return ids


# 实验二对 OMG 单独划分验证和测试集，其他实验仍使用课程验证集。
def verify_video_classification():
    output = {}
    folder = FEATURE_RESULTS[2]
    summary = read_csv(folder / "task2_summary.csv")
    if len(summary) != 2 or {row["Dataset"] for row in summary} != {"ryerson", "omg"}:
        raise ValueError("Task 2 requires one classifier for each dataset")
    for row in summary:
        dataset = row["Dataset"]
        split = "test"
        if (row["Split"] != split or row["Model"] != VIDEO_CLASSIFIER
                or row.get("Clip_Aggregation") != CLIP_AGGREGATION):
            raise ValueError(f"{dataset}: wrong classifier, split or clip aggregation")
        path = folder / dataset
        with np.load(path / "evaluation_labels.npz") as data:
            lengths, clip_labels = data["test_clip_lengths"], data["test_clip_labels"]
            if str(data["split"]) != split or int(row["Evaluated_Clips"]) != len(lengths):
                raise ValueError(f"{dataset}: wrong evaluation split or count")
            if dataset == "omg":
                expected = task2_omg_ids("test")
                original = annotations(SPLITS["validation"])
                if (data["clip_ids"].tolist() != expected
                        or not np.allclose(data["test_va"], [original[k][1] for k in expected], atol=1e-6)):
                    raise ValueError("OMG test clips do not match the source split")
        with np.load(path / f"{VIDEO_CLASSIFIER}_predictions.npz") as data:
            actual, predicted = data["target"], data["prediction"]
            stored_clip_targets, stored_clip_predictions = data["clip_target"], data["clip_prediction"]
        if (len(actual) != lengths.sum() or len(actual) != int(row["Evaluated_Frames"])
                or len(lengths) != len(clip_labels) or not np.array_equal(actual, np.repeat(clip_labels, lengths))):
            raise ValueError(f"{dataset}: inconsistent frame or clip labels")
        # 按同一平票策略从帧预测重建片段预测，再与文件中保存的片段结果逐项比较。
        clip_pred = aggregate_clip_predictions(predicted, lengths)
        if (not np.array_equal(stored_clip_targets, clip_labels)
                or not np.array_equal(stored_clip_predictions, clip_pred)):
            raise ValueError(f"{dataset}: stored clip predictions disagree with the frame votes")
        frame_f1 = f1_score(actual, predicted, average="macro", zero_division=0)
        clip_f1 = f1_score(clip_labels, clip_pred, average="macro", zero_division=0)
        compare(frame_f1, row["Frame_MacroF1"], f"{dataset} frame Macro-F1")
        compare(clip_f1, row["Clip_MacroF1"], f"{dataset} clip Macro-F1")
        compare(accuracy_score(clip_labels, clip_pred), row["Clip_Acc"], f"{dataset} clip accuracy")
        compare(f1_score(clip_labels, clip_pred, average="weighted", zero_division=0),
                row["Clip_WeightedF1"], f"{dataset} clip Weighted-F1")
        verify_pngs(path.glob(f"*{VIDEO_CLASSIFIER}_*confusion_matrix.png"), 4)
        detail = {"split": split, "verified_models": len(VIDEO_FEATURE_SETS), "frame_macro_f1": frame_f1,
                  "clip_macro_f1": clip_f1, "clip_aggregation": CLIP_AGGREGATION}
        if dataset == "omg":
            from report_results import collect
            valid = path / "validation"
            with np.load(valid / "evaluation_labels.npz") as data:
                if data["clip_ids"].tolist() != task2_omg_ids("validation"):
                    raise ValueError("Invalid OMG validation subset")
            collect("omg", "validation", valid, charts=False)
            collect("omg", "test", path, charts=False)
            detail.update(test_clips=101, validation_clips=125, test_sources=20)
        detail["feature_comparison"] = verify_video_feature_comparison(
            path, actual, lengths, clip_labels, predicted,
        )
        output[dataset] = detail
    return output


# 对两数据集、两套 OpenSMILE 配置、两种粒度检查完整性，核对 SGD 参数并从预测复算 Macro-F1。
def verify_audio_classification(status):
    folder = FEATURE_RESULTS[3]
    summary = read_csv(folder / "task3_summary.csv")
    expected = {(dataset, feature, level) for dataset in ("ravdess", "omg")
                for feature in AUDIO_FEATURES for level in ("frame", "clip")}
    indexed = {(row["dataset"], row["feature"], row["level"]): row for row in summary}
    if len(indexed) != len(summary) or not indexed.keys() <= expected:
        raise ValueError("Task 3 summary has duplicate or out-of-scope results")
    if status == "complete" and indexed.keys() != expected:
        raise ValueError("Task 3 summary is incomplete")
    output = {}
    for dataset in ("ravdess", "omg"):
        split = "validation" if dataset == "omg" else "test"
        details = {"split": split, "features": {}}
        for feature in AUDIO_FEATURES:
            path = folder / dataset / feature
            rows = read_csv(path / "frame_clip_metrics.csv")
            prediction_path = path / "frame_clip_predictions.npz"
            if status != "complete" and (len(rows) != 2 or not prediction_path.is_file()
                                         or len(list(path.glob("*confusion_matrix.png"))) != 4):
                continue
            if len(rows) != 2 or {row["level"] for row in rows} != {"frame", "clip"}:
                raise ValueError(f"{dataset} {feature} requires frame and clip results")
            for level, kind in (("frame", "frames"), ("clip", "clips")):
                verify_pngs([path / f"{feature}_{level}_{kind}{suffix}.png"
                             for suffix in ("_confusion_matrix", "_normalized_confusion_matrix")], 2)
            model = load(path / "frame_model.joblib")
            classifier = model.named_steps["clf"]
            reference = SGDClassifier(loss="log_loss", class_weight="balanced", random_state=42)
            if type(classifier) is not SGDClassifier or classifier.get_params() != reference.get_params():
                raise ValueError(f"{dataset} {feature}: wrong classifier parameters")
            scores = {}
            # 从预测文件提取帧数、帧真值和片段真值。
            # 帧标签须等于片段标签按各段长度展开。
            with np.load(prediction_path) as predictions:
                lengths = predictions["lengths"]
                if not np.array_equal(predictions["frame_target"], np.repeat(predictions["clip_target"], lengths)):
                    raise ValueError(f"{dataset} {feature}: inconsistent frame and clip labels")
                for row in rows:
                    level = row["level"]
                    actual = predictions[f"{level}_target"]
                    predicted = predictions[f"{level}_prediction"]
                    if row["split"] != split or int(row["samples"]) != len(actual):
                        raise ValueError(f"{dataset} {feature} {level}: wrong split or sample count")
                    if dataset == "omg" and level == "clip" and len(actual) != len(annotations(SPLITS["validation"])):
                        raise ValueError(f"{dataset} {feature}: incomplete course validation set")
                    score = f1_score(actual, predicted, labels=np.unique(actual), average="macro", zero_division=0)
                    compare(score, row["macro_f1"], f"{dataset} {feature} {level} Macro-F1")
                    summary_row = indexed.get((dataset, feature, level))
                    if summary_row is not None:
                        if summary_row["split"] != split or summary_row["classifier"] != "SGDClassifier(log_loss)":
                            raise ValueError(f"{dataset} {feature}: wrong split or classifier in summary")
                        compare(score, summary_row["macro_f1"], f"{dataset} {feature} {level} summary Macro-F1")
                    scores[f"{level}_macro_f1"] = score
            details["features"][feature] = scores
        output[dataset] = details
    return output


# 读 CPU 上的轻量检查点元数据，返回最佳轮次、全局步数和监控分数。
# 修改时间参数使缓存能区分新版文件。
@lru_cache(maxsize=32)
def checkpoint_metadata(path, modified):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return checkpoint["current_epoch"], checkpoint["current_iter"], checkpoint["monitor_value"]


# 独立用协方差、方差和均值差计算单目标 CCC，等于零的分母用零处理。
def concordance(actual, predicted):
    denominator = actual.var() + predicted.var() + (actual.mean() - predicted.mean()) ** 2
    covariance = np.mean((actual - actual.mean()) * (predicted - predicted.mean()))
    return 2 * covariance / denominator if denominator else 0.0


# 根据 OMG 参考标签和保存的岭回归预测复算两个目标的误差、CCC 和均值基线，检查用到的特征数及正则强度。
def verify_feature_regression(folder, task2_split=None):
    train = annotations(SPLITS["train"])
    validation = annotations(SPLITS["validation"])
    split = task2_split or "validation"
    if task2_split:
        validation = {key: validation[key] for key in task2_omg_ids(split)}
    predictions = read_csv(folder / "predictions.csv")
    metrics = read_csv(folder / "metrics.csv")
    ids = [row["clip"] for row in predictions]
    axes = ("valence", "arousal")
    if (len(ids) != len(validation) or set(ids) != set(validation)
            or [row["target"] for row in metrics] != list(axes)):
        raise ValueError(f"{folder}: incorrect OMG clips or target columns")
    # 以预测 CSV 的片段 ID 对齐真值，均值基线仅从训练集目标计算。
    official = np.asarray([validation[clip][1] for clip in ids])
    baseline = np.asarray([target for _, target in train.values()]).mean(axis=0)
    model_dir = folder.parent if task2_split == "validation" else folder
    model = load(model_dir / "model.joblib")
    ridge = model.named_steps["ridge"]
    if ridge.coef_.shape[0] != len(axes):
        raise ValueError(f"{folder}: expected a model for two targets")
    result = {"split": split, "training_clips": len(train), f"{split}_clips": len(ids)}
    for index, (axis, row) in enumerate(zip(axes, metrics)):
        target, estimate, stored_baseline = (
            np.asarray([float(item[f"{prefix}_{axis}"]) for item in predictions])
            for prefix in ("target", "prediction", "baseline")
        )
        if (not np.allclose(target, official[:, index], atol=1e-6, rtol=0)
                or not np.allclose(stored_baseline, baseline[index], atol=1e-6, rtol=0)
                or int(row[f"{split}_clips"]) != len(ids)
                or int(row["training_clips"]) != len(train)
                or int(row["features"]) != model.n_features_in_
                or float(row["alpha"]) != ridge.alpha):
            raise ValueError(f"{folder}: inconsistent {axis} labels, baseline or model")
        error = estimate - target
        expected = {
            "mae": np.abs(error).mean(),
            "rmse": np.sqrt(np.mean(error ** 2)),
            "ccc": concordance(target, estimate),
            "baseline_rmse": np.sqrt(np.mean((baseline[index] - target) ** 2)),
        }
        for metric, value in expected.items():
            compare(value, row[metric], f"{folder} {axis} {metric}", 1e-7)
        result[axis] = {metric: float(value) for metric, value in expected.items()}
    return result


# 用独立公式复核 CCC 损失，执行梯度数值检查和常数目标检查，并比对纯 CCC 配置与纯 MSE 入口。
def verify_task4_objective():
    from pytorch_4.common.losses import CCCLoss, TotalLoss

    prediction = torch.tensor([[0.2, 0.6], [-0.4, 0.0], [0.5, 0.3]], dtype=torch.float64,
                              requires_grad=True)
    target = torch.tensor([[-0.3, 0.5], [-0.2, 0.2], [0.8, 0.7]], dtype=torch.float64)
    expected = 1 - np.mean([concordance(actual, estimate)
                            for actual, estimate in zip(target.numpy().T, prediction.detach().numpy().T)])
    loss = CCCLoss()
    compare(loss(prediction, target).item(), expected, "Task 4 paper CCC objective", 1e-7)
    # 将解析梯度与小扰动下的数值梯度对照，避免损失函数只在前向值上看似正确。
    if not torch.autograd.gradcheck(loss, (prediction, target)):
        raise ValueError("Task 4 CCC objective failed the gradient check")
    fixed = torch.zeros_like(target)
    if not torch.isfinite(loss(fixed, fixed)):
        raise ValueError("Task 4 CCC objective is undefined on constant targets")
    cfg = yaml.safe_load((ROOT / "pytorch_4/VEmotionNet/configs/config_resnet18_ccc.yml").read_text(encoding="utf-8"))
    if cfg["losses"] != {"CCC": {"w": 1.0}}:
        raise ValueError("Task 4 requires a standalone CCC configuration")
    compare(TotalLoss(cfg["losses"], 1, -1)(prediction, target).item(), expected,
            "Task 4 configured CCC objective", 1e-7)
    mse = torch.nn.functional.mse_loss(prediction, target)
    torch.testing.assert_close(TotalLoss({"MSE": {"w": 1.0}}, 1, -1)(prediction, target), mse,
                               atol=0, rtol=0)
    return {"objective": "1 - (CCC_valence + CCC_arousal) / 2",
            "reference_value": float(expected), "gradient_verified": True,
            "unchanged_mse_verified": True}


# 按窗口或帧所属片段聚合 CSV，统一数值 ID 与路径 ID，核对真值顺序并复算两个目标的指标和未见源视频子集 CCC。
def verify_predictions(path, expected_rows):
    official = annotations(SPLITS["validation"])
    rows = read_csv(path)
    groups = defaultdict(list)
    for row in rows:
        key = row["clip_id"].replace("\\", "/")
        groups[key].append([float(row[name]) for name in
                            ("gt_valence", "gt_arousal", "pred_valence", "pred_arousal")])
    if len(rows) != expected_rows or len(groups) != len(official):
        raise ValueError(f"{path.name}: {len(rows)} predictions for {len(groups)} clips")
    values = np.asarray([np.mean(group, axis=0) for group in groups.values()])
    if not np.isfinite(values).all():
        raise ValueError(f"{path.name}: non-finite values in predictions")
    official_targets = np.asarray([target for _, target in official.values()])
    official_keys = tuple(official)
    clip_keys = list(groups)
    # 如果编号为整数，就按原标注顺序映射回片段路径。
    # 路径编号可以直接查参考标签。
    if all(key.isdecimal() for key in groups):
        # The 3D evaluator exports integer group IDs in original annotation order.
        if set(map(int, groups)) != set(range(len(official_targets))):
            raise ValueError(f"{path.name}: unexpected numeric clip IDs")
        targets = official_targets[[int(key) for key in groups]]
        clip_keys = [official_keys[int(key)] for key in groups]
    else:
        targets = np.asarray([official[key][1] for key in groups])
    if not np.allclose(values[:, :2], targets, rtol=0, atol=1e-6):
        raise ValueError(f"{path.name}: validation labels or valence/arousal order differ")
    scores = {}
    mask = np.asarray([key in unseen_source_clips() for key in clip_keys])
    subset = {"clips": int(mask.sum())} if mask.any() else {}
    for index, axis in enumerate(("valence", "arousal")):
        actual, predicted = values[:, index], values[:, index + 2]
        error = actual - predicted
        scores[f"val_ccc_{axis}"] = concordance(actual, predicted)
        scores[f"val_mae_{axis}"] = np.abs(error).mean()
        scores[f"val_rmse_{axis}"] = np.sqrt(np.mean(error ** 2))
        if subset:
            subset[f"ccc_{axis}"] = concordance(actual[mask], predicted[mask])
    if subset:
        subset["mean_ccc"] = (subset["ccc_valence"] + subset["ccc_arousal"]) / 2
    return scores, subset


# 对比逐条与批大小 8 的复评 CSV，检查相同标签、最大预测差和统计量，并用真实权重在合成变长频谱上验证边界处理。
def verify_task6_padding():
    from pytorch_5.AEmotionNet.models.stp_net import STPNet
    from pytorch_5.common.batcher.batch_primitives import pad_spectrograms

    folder = DEEP_SUMMARIES[6]
    metrics = read_json(folder / "validation_per_clip_metrics.json")
    expected_clips = len(annotations(SPLITS["validation"]))
    if (metrics["padding_policy"] != "per_clip" or metrics["evaluation_split"] != "validation"
            or metrics["num_clips"] != expected_clips or metrics["batch_sizes"] != [1, 8]):
        raise ValueError("Unexpected protocol for the Task 6 padding check")

    batch1 = folder / "validation_per_clip_batch1.csv"
    batch8 = folder / "validation_per_clip_batch8.csv"
    scores, subset = verify_predictions(batch8, expected_clips)
    for key, score in scores.items():
        compare(score, metrics[key], f"Task 6 per-clip {key}", 1e-6)

    rows1, rows8 = read_csv(batch1), read_csv(batch8)
    label_fields = ("clip_id", "gt_valence", "gt_arousal")
    if [tuple(row[field] for field in label_fields) for row in rows1] != [
        tuple(row[field] for field in label_fields) for row in rows8
    ]:
        raise ValueError("Task 6 batching comparison used different clips or labels")

    axes = ("valence", "arousal")
    predictions1 = np.asarray([[float(row[f"pred_{axis}"]) for axis in axes] for row in rows1])
    predictions8 = np.asarray([[float(row[f"pred_{axis}"]) for axis in axes] for row in rows8])
    targets = np.asarray([[float(row[f"gt_{axis}"]) for axis in axes] for row in rows8])
    # 比较两种批大小在所有片段及两个目标上的最大绝对差，而不仅比较汇总 CCC。
    max_delta = float(np.max(np.abs(predictions1 - predictions8)))
    compare(max_delta, 0, "Task 6 batch-size invariance", 1e-6)
    compare(max_delta, metrics["max_abs_prediction_difference"], "Task 6 recorded batch delta", 1e-10)
    errors = targets - predictions8
    for axis, accuracy in zip(axes, (np.abs(errors) < 0.1).mean(axis=0) * 100):
        compare(accuracy, metrics[f"val_acc_{axis}"], f"Task 6 per-clip accuracy {axis}")
    compare(np.mean(errors ** 2), metrics["clip_mse"], "Task 6 per-clip MSE", 1e-6)
    compare(np.mean([scores[f"val_ccc_{axis}"] for axis in axes]), metrics["mean_ccc"], "Task 6 mean CCC", 1e-6)
    compare(subset["mean_ccc"], metrics["unseen_source"]["mean_ccc"], "Task 6 unseen-source CCC", 1e-6)

    # Exercise the model as well as the stored comparison. A valid zero column
    # at the end of the short clip must keep its place in the supplied length.
    # 短频谱最后一列设为真实零值，配对一个更长的频谱，以覆盖零列与补齐列的区分逻辑。
    model = STPNet().eval()
    state = torch.load(ROOT / metrics["model_path"], map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    rng = np.random.default_rng(42)
    short = rng.normal(size=(80, 17)).astype(np.float32)
    short[:, -1] = 0
    long = rng.normal(size=(80, 65)).astype(np.float32)
    with torch.inference_mode():
        alone = model(torch.from_numpy(pad_spectrograms([short])))
        paired = model(torch.from_numpy(pad_spectrograms([long, short])))[1:]
    torch.testing.assert_close(alone, paired, rtol=0, atol=1e-6)
    return {"clips": expected_clips, "batch_sizes": [1, 8], "max_abs_prediction_difference": max_delta}


# 将复算结果和指定最佳权重的指标 JSON、组别汇总 CSV 交叉核对，检查评估划分、条目数量与最佳轮次。
def verify_summary(task, run, config, best, scores, summary, expected_predictions, group=None):
    if task == 6:
        rows = [row for row in summary if row["experiment"] == config["train"]["experiment_name"]]
        if not rows:
            return False
        row, = rows
        if (row["evaluation_split"] != "validation" or int(row["epochs_completed"]) != 30
                or int(row["best_epoch"]) != int(best["epoch"])
                or int(row["evaluated_clips"]) != expected_predictions):
            raise ValueError(f"{run.name}: invalid split, count or epoch in the experiment summary")
        for key, score in scores.items():
            _, metric, axis = key.split("_")
            compare(score, row[f"{metric}_{axis}"], f"{run.name} summary {key}")
        return True

    if group is None:
        config_dir = ROOT / f"pytorch_{task}" / "VEmotionNet" / "configs"
        actual_name = config["train"]["experiment_name"]
        keys = [path.stem.removeprefix("config_") for path in config_dir.glob("config_exp*.yml")
                if yaml.safe_load(path.read_text(encoding="utf-8"))["train"]["experiment_name"] == actual_name]
    else:
        keys = [group]
    rows = [row for row in summary if row["Exp"] in keys]
    if not rows:
        return False
    row, = rows
    metrics = read_json(run / f"{run.name}_best_validation_metrics.json")
    if (row["Evaluation_Split"] != "validation" or metrics.get("evaluation_split") != "validation"
            or (ROOT / metrics["test_file_list"]).resolve() != SPLITS["validation"].resolve()
            or int(metrics["num_samples"]) != expected_predictions
            or int(metrics["num_clips"]) != len(annotations(SPLITS["validation"]))
            or int(row["Epochs_Completed"]) != 30 or int(row["Best_Epoch"]) != int(best["epoch"])):
        raise ValueError(f"{run.name}: invalid split, count or epoch in the experiment summary")
    compare(metrics["evaluation_loss"], row["Evaluation_Loss"], f"{run.name} summary loss", 0.00000051)
    for key, score in scores.items():
        compare(score, metrics[key], f"{run.name} evaluation {key}", 1e-5)
        _, metric, axis = key.split("_")
        if metric in ("ccc", "mae"):
            compare(score, row[f"Clip_{metric.upper()}_{axis[0].upper()}"], f"{run.name} summary {key}")
    return True


# 用课程组别规则校验模型、输入帧数、窗口、步长、损失和增强设置，并要求完成 30 个整轮。
def verify_deep_design(task, name, config, *, task4_model="SimpleCNN", mirror=None):
    # 正式组以完整 30 轮、关闭提前停止校验。
    # 小规模调试产物按单独协议检查。
    if config["train"]["epochs"] != 30 or config["train"]["early_stopping_patience"] != 0:
        raise ValueError(f"{name}: expected 30 full epochs")
    net = config["net"]
    losses = set(config["losses"])
    if task == 4:
        aug = config["preproc"]["aug"]
        if mirror is None:
            mirror = name.startswith(DEEP_RUN_PREFIXES[4][1] + "_")
        valid = (net["type"] == task4_model and losses == {"MSE"}
                 and aug["use_mirroring"] == mirror
                 and not any(aug.get(key, False) for key in
                             ("use_cutout", "use_random_crop", "use_center_crop", "use_random_gray")))
        if task4_model == "ResNet18":
            valid &= net["pretrained"] is True and net["softmax_size"] == 2
    elif task == 5:
        stride = TASK5_STRIDES[0] if name.startswith(DEEP_RUN_PREFIXES[5][0] + "_") else TASK5_STRIDES[1]
        valid = (net["type"] == "SimpleCNN3D" and config["preproc"]["data_frame"]["depth"] == 5
                 and config["losses"] == {"MSE": {"w": 1.0}, "CCC": {"w": 0.5}}
                 and net.get("pooling", "avg") == "avg"
                 and config["sampler"]["step_size_for_samples"] == stride
                 and config["sampler"]["windows_per_clip"] == 8)
    else:
        valid = (net["type"] == "STPNet" and losses == {"MSE"}
                 and net["pool_mode"] == "mean_var" and net["use_mask"] is True)
    if not valid:
        raise ValueError(f"{name}: recorded configuration violates the required experiment design")


# 复制已存配置并移除应当不同的字段。
# 随后比较剩余字段，确认两组对照没有额外变量。
def comparison_settings(config, task):
    settings = deepcopy(config)
    settings["train"].pop("experiment_name")
    settings["test"].pop("file_model")
    if task == 4:
        settings["preproc"]["aug"].pop("use_mirroring")
    else:
        settings["sampler"].pop("step_size_for_samples")
    return settings


# 对每个正式训练组独立核对训练覆盖、迭代数、最佳模型和验证预测。
# 运行状态与已生成的产物应当能够互相印证。
def verify_deep(task, status, *, resnet_pair=None, summary_folder=None):
    if task == 4 and resnet_pair is None:
        resnet_pair = task4_resnet_pair()
    expected_groups = tuple(resnet_pair) if resnet_pair is not None else DEEP_GROUPS[task]
    if summary_folder is None:
        summary_folder = DEEP_SUMMARIES[task]
    if resnet_pair is None:
        folder = DEEP_FOLDERS[task]
        runs = ((None, run, folder / run.name / "config.yml") for run in required_snapshots(task))
    else:
        runs = ((group, run, config) for group, (run, config) in resnet_pair.items())
    found = {}
    summary = read_csv(summary_folder / f"task{task}_summary.csv")
    summary_key = "experiment" if task == 6 else "Exp"
    if summary and (len(summary) != len({row[summary_key] for row in summary})
                    or set(row[summary_key] for row in summary) - set(expected_groups)):
        raise ValueError(f"task {task}: summary contains duplicate or out-of-scope results")
    distinct_settings = None
    for group, run, config_path in runs:
        train = read_csv(run / "epoch_history.csv")
        val = read_csv(run / "val_history.csv")
        if not train or not val or len(train) != len(val):
            continue
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if (Path(config["dataset"]["train"]["local"]["file_list"]).name != SPLITS["train"].name
                or Path(config["dataset"]["valid"]["local"]["file_list"]).name != SPLITS["validation"].name
                or Path(config["test"]["dataset"]["local"]["test_file_list"]).name != SPLITS["test"].name):
            raise ValueError(f"{run.name}: train, validation and test lists differ from the protocol")
        if resnet_pair is None:
            verify_deep_design(task, run.name, config)
        else:
            verify_deep_design(task, run.name, config, task4_model="ResNet18", mirror=group == "resnet18_mirror")
        # 对照实验去掉组别名称和计划中的改变量后应有一致的训练配置。
        if task in (4, 5):
            settings = comparison_settings(config, task)
            if resnet_pair is not None:
                settings.pop("logging")
            if distinct_settings is None:
                distinct_settings = settings
            elif settings != distinct_settings:
                raise ValueError(f"task {task}: groups have additional configuration differences")
        depth = config["preproc"].get("data_frame", {}).get("depth", 1)
        windows = config.get("sampler", {}).get("windows_per_clip", 1)
        cap = config["parser"]["max_num_samples"]

        # 从参考清单计算指定划分的采样单元数与模型输入数。
        # 窗口模型一段多窗，频谱一段一个输入，帧模型受采样上限约束。
        def counts(split):
            clips = annotations(SPLITS[split])
            if task == 6:
                return len(clips), len(clips)
            if depth > 1:
                return len(clips), len(clips) * windows
            frames = sum(min(size, cap) if cap else size for size, _ in clips.values())
            return frames, frames

        # 用全量参考样本及配置计算每轮预期批数，再逐轮检查样本数、训练步数和 CCC 范围。
        units, samples = counts("train")
        batches = math.ceil(units / config["train_batcher"]["batch"])
        for epoch, (train_row, val_row) in enumerate(zip(train, val), start=1):
            if (int(train_row["epoch"]) != epoch or int(val_row["epoch"]) != epoch
                    or int(train_row["samples"]) != samples or int(train_row["batches"]) != batches
                    or int(val_row["iter"]) != batches * epoch):
                raise ValueError(f"{run.name}: epoch {epoch} coverage or iteration count differs")
            if any(not math.isfinite(float(row[key])) for row, key in
                   ((train_row, "train_loss"), (val_row, "val_loss"))):
                raise ValueError(f"{run.name}: non-finite loss at epoch {epoch}")
            for axis in ("valence", "arousal"):
                if not -1.0 <= float(val_row[f"val_ccc_{axis}"]) <= 1.0:
                    raise ValueError(f"{run.name}: invalid CCC at epoch {epoch}")
            ccc = (float(val_row["val_ccc_valence"]) + float(val_row["val_ccc_arousal"])) / 2
            compare(ccc, val_row["val_mean_ccc"], f"{run.name} epoch {epoch} mean CCC", 1e-8)
        # 日志最佳轮按平均验证 CCC 从高到低选择，同分优先更小的验证损失，再核对权重元信息。
        best = max(val, key=lambda row: (float(row["val_mean_ccc"]), -float(row["val_loss"])))
        model = run / f"{run.name}_best.model"
        epoch, iteration, monitor = checkpoint_metadata(model, model.stat().st_mtime_ns)
        if epoch > len(val) and status == "running":
            # A best model is atomically published before its matching history row.
            continue
        if (int(best["epoch"]) != epoch or int(best["iter"]) != iteration
                or best["is_best"] != "True"):
            raise ValueError(f"{run.name}: best checkpoint epoch/iteration disagrees with the log")
        compare(monitor, best["val_mean_ccc"], f"{run.name} checkpoint CCC", 1e-8)
        detail = {"verified_epochs": len(train), "samples_per_epoch": samples,
                  "batches_per_epoch": batches, "best_epoch": epoch, "best_mean_ccc": monitor}
        prediction_name = "best_validation_predictions.csv" if task == 6 else f"{model.stem}_validation_predictions.csv"
        prediction_path = run / prediction_name
        # 保存了逐项验证预测时，从预测复算指标并与最佳轮及汇总表作三方检查。
        if prediction_path.is_file():
            expected_predictions = counts("validation")[1]
            scores, subset = verify_predictions(prediction_path, expected_predictions)
            for key, score in scores.items():
                compare(score, best[key], f"{run.name} prediction {key}", 1e-5)
            detail["verified_validation_predictions"] = expected_predictions
            detail["verified_summary"] = verify_summary(task, run, config, best, scores, summary,
                                                        expected_predictions, group)
            if subset:
                detail["unseen_source_validation"] = subset
        found[run.name] = detail
    if status == "complete" and (len(found) != len(expected_groups) or any(
        row["verified_epochs"] != 30 or not row.get("verified_summary") for row in found.values()
    )):
        raise ValueError(f"task {task}: completion flag disagrees with verified artifacts")
    if status == "complete":
        chart = "training_curves.png" if task == 6 else f"task{task}_comparison.png"
        verify_pngs([summary_folder / chart], 1)
    return found


# 选择单次核验、只读核验或持续跟踪。
# 依次复核所有任务，将异常限定在具体任务的报告，并以退出码反映整体是否通过。
def main():
    if not __debug__:
        raise RuntimeError("Run without -O so all validation assertions are active.")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--follow", action="store_true")
    mode.add_argument("--check-only", action="store_true", help="Check results without rewriting files")
    args = parser.parse_args()
    previous = None
    destination = REQUIRED / "independent_verification.json"
    if not args.check_only:
        REQUIRED.mkdir(parents=True, exist_ok=True)
    while True:
        state = read_json(RESULTS / "run_status.json").get("tasks", {})
        resnet = read_json(TASK4_RESNET_REPORT / "run_status.json")
        if resnet:
            state["4"] = resnet
        report = {}
        for task in range(1, 7):
            details = state.get(str(task), {})
            status = details.get("status", "queued")
            check = {"status": status}
            try:
                if task == 1:
                    check.update(verify_visualization())
                elif task == 2:
                    check.update(verify_video_classification())
                    check["additional_regression"] = verify_feature_regression(
                        FEATURE_RESULTS[2] / "omg" / "regression", "test")
                    check["validation_regression"] = verify_feature_regression(
                        FEATURE_RESULTS[2] / "omg" / "regression" / "validation", "validation")
                elif task == 3:
                    check.update(verify_audio_classification(status))
                    check["additional_regression"] = {
                        feature: verify_feature_regression(FEATURE_RESULTS[3] / "omg" / feature / "regression")
                        for feature in AUDIO_FEATURES
                    }
                elif task == 4 and resnet:
                    check["model"] = "ResNet18"
                    check["additional_objective"] = verify_task4_objective()
                    if status == "failed":
                        check["check_issue"] = resnet["error"]
                    else:
                        check["runs"] = verify_deep(4, status, resnet_pair=task4_resnet_pair(),
                                                    summary_folder=TASK4_RESNET_REPORT)
                elif task == 6:
                    check["reference_stpnet"] = verify_deep(6, status)
                    check["reference_padding"] = verify_task6_padding()
                    result = subprocess.run([sys.executable, "-B", str(TASK6_ENTRY/"check_results.py")],
                                            text=True, capture_output=True, cwd=ROOT, encoding="utf8", errors="replace")
                    if result.returncode:
                        raise ValueError("AudioCNN verification failed: " + result.stderr[-1600:])
                    check.update(json.loads(result.stdout))
                    for part in ("train", "validation"):
                        refs = annotations(SPLITS[part])
                        items = read_csv(TASK6_CNN/"retrained"/f"mean_var_{part}.csv")
                        if [item["clip_id"] for item in items] != list(refs):
                            raise ValueError(f"Task 6 {part}: unexpected clip IDs")
                        for item in items:
                            for index, field in enumerate(("gt_valence", "gt_arousal")):
                                compare(item[field], refs[item["clip_id"]][1][index], field, 1e-6)
                    verify_pngs([REQUIRED/"task6"/"training_curves.png"],1)
                else:
                    check["runs"] = verify_deep(task,status)
            except (AssertionError, OSError, KeyError, ValueError, RuntimeError, StopIteration) as exc:
                check["check_issue"] = str(exc).strip() or type(exc).__name__
            # 持续跟踪时检查日志或轮次记录最近是否推进，帮助辨认仍在运行但长时间无更新的任务。
            if status == "running" and details.get("log"):
                log = ROOT / details["log"]
                progress = [log]
                if task == 4 and resnet:
                    progress.extend(run / "epoch_history.csv" for run, _ in task4_resnet_pair().values())
                elif task in DEEP_FOLDERS:
                    progress.extend(run / "epoch_history.csv" for run in required_snapshots(task))
                latest = max((path.stat().st_mtime for path in progress if path.is_file()), default=time.time())
                if time.time() - latest > 30 * 60:
                    check["activity_issue"] = "Neither the training log nor the epoch records have advanced for 30 minutes"
            report[f"task{task}"] = check
        # 报告发生变化才发布新 JSON。
        # 只读模式仅打印而不写回提交包的已有结果。
        if report != previous:
            output = {"updated": datetime.now().astimezone().isoformat(timespec="seconds"),
                      "tasks": report}
            if not args.check_only:
                temporary = destination.with_suffix(f".{os.getpid()}.tmp")
                temporary.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
                temporary.replace(destination)
            print(json.dumps(output, ensure_ascii=False), flush=True)
            previous = report
        if not args.follow or (len(state) == 6 and all(row["status"] in TERMINAL for row in state.values())):
            return int(any(row["status"] != "complete" or "check_issue" in row
                           for row in report.values()))
        time.sleep(60)


if __name__ == "__main__":
    raise SystemExit(main())
