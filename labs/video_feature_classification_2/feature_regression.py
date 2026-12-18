# 实验二与三共享的附加回归流程。
# 输入每段固定维数特征，输出连续效价和唤醒度以及分组评估指标。
"""Fit and evaluate clip-level valence and arousal regressors."""

from pathlib import Path

from joblib import dump
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# 接收同一片段顺序下的二维真值和预测，按效价、唤醒度分别计算误差和一致性相关系数。
class Accuracy_regression:
    """Report MAE, RMSE and concordance separately for each target."""

    # 保存形状为 `[片段数, 2]` 的有限真值，列顺序为效价、唤醒度。
    def __init__(self, targets):
        self.targets = np.asarray(targets, dtype=np.float64)
        if (self.targets.ndim != 2 or self.targets.shape[1] != 2
                or not len(self.targets) or not np.isfinite(self.targets).all()):
            raise ValueError("Expected finite clip targets in valence, arousal order")

    # 检查预测形状，按目标列计算 MAE、RMSE、CCC。
    # CCC 分母为零时该项记为 0。
    def by_clips(self, predictions):
        predictions = np.asarray(predictions, dtype=np.float64)
        if predictions.shape != self.targets.shape or not np.isfinite(predictions).all():
            raise ValueError("Expected one finite valence/arousal prediction per clip")
        error = predictions - self.targets
        centered_prediction = predictions - predictions.mean(axis=0)
        centered_target = self.targets - self.targets.mean(axis=0)
        numerator = 2 * np.mean(centered_prediction * centered_target, axis=0)
        denominator = (predictions.var(axis=0) + self.targets.var(axis=0)
                       + error.mean(axis=0) ** 2)
        ccc = np.divide(numerator, denominator, out=np.zeros(2), where=denominator > 0)
        return pd.DataFrame({
            "target": ["valence", "arousal"],
            "validation_clips": len(predictions),
            "mae": np.abs(error).mean(axis=0),
            "rmse": np.sqrt((error ** 2).mean(axis=0)),
            "ccc": ccc,
        })


# 对训练集按来源视频做五折选参，拟合填补、缩放及双输出岭回归。
# 比较训练目标均值基线，保存模型、验证预测和指标。
def fit_clip_regression(train_features, train_clips, valid_features, valid_clips, root, output, *, scaler=None, test=None):
    # 按传入清单顺序取每段的效价和唤醒度，形成两列监督信号。
    def labels(clips):
        return np.asarray([(clip.valence, clip.arousal) for clip in clips], dtype=np.float64)

    # 把绝对或完整路径转为相对数据根目录的稳定 ID，用于去重和回查输出。
    def clip_ids(clips):
        return [Path(clip.folder_rel_path).relative_to(root).as_posix() for clip in clips]

    train_ids = clip_ids(train_clips)
    valid_ids = clip_ids(valid_clips)
    if (len(set(train_ids)) != len(train_ids) or len(set(valid_ids)) != len(valid_ids)
            or not set(train_ids).isdisjoint(valid_ids)):
        raise ValueError("Training and validation must contain distinct clips")
    # OMG uses a numeric suffix for sections of the same source video.
    # 将同一原视频剪出的片段分为一组，让交叉验证中的同源片段留在同一折。
    groups = [clip.split("/", 1)[0].rsplit("_", 1)[0] for clip in train_ids]
    train_targets = labels(train_clips)
    valid_targets = labels(valid_clips)
    scaler = StandardScaler() if scaler is None else scaler
    # 每折在流水线内拟合缺失值填补和缩放。
    # 比较五个 L2 正则强度，以负均方误差选择参数。
    search = GridSearchCV(
        make_pipeline(SimpleImputer(strategy="median"), scaler, Ridge()),
        {"ridge__alpha": [0.1, 1.0, 10.0, 100.0, 1000.0]},
        cv=GroupKFold(n_splits=5),
        scoring="neg_mean_squared_error",
    )
    search.fit(train_features, train_targets, groups=groups)
    # 只在训练集选参并拟合一次。实验二用同一模型分别评估验证集和自建测试集。
    def evaluate(valid_features, valid_ids, valid_targets, output, split):
        predicted = search.predict(valid_features)
        # 训练标签全局均值为常数基线，供各评估集计算 RMSE 对照。
        baseline = np.broadcast_to(train_targets.mean(axis=0), valid_targets.shape)
        evaluator = Accuracy_regression(valid_targets)
        scores = evaluator.by_clips(predicted).rename(columns={"validation_clips": f"{split}_clips"})
        scores["baseline_rmse"] = evaluator.by_clips(baseline)["rmse"]
        scores["alpha"] = search.best_params_["ridge__alpha"]
        scores["training_clips"] = len(train_targets)
        scores["features"] = train_features.shape[1]
        output.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "clip": valid_ids,
            "target_valence": valid_targets[:, 0],
            "target_arousal": valid_targets[:, 1],
            "prediction_valence": predicted[:, 0],
            "prediction_arousal": predicted[:, 1],
            "baseline_valence": baseline[:, 0],
            "baseline_arousal": baseline[:, 1],
        }).to_csv(output / "predictions.csv", index=False)
        scores.to_csv(output / "metrics.csv", index=False)
        print(scores.to_string(index=False), flush=True)

    output.mkdir(parents=True, exist_ok=True)
    dump(search.best_estimator_, output / "model.joblib", compress=3)
    if test is None:
        evaluate(valid_features, valid_ids, valid_targets, output, "validation")
    else:
        test_features, test_clips = test
        test_ids = clip_ids(test_clips)
        sources = {clip.split("/", 1)[0].rsplit("_", 1)[0] for clip in test_ids}
        other = {clip.split("/", 1)[0].rsplit("_", 1)[0] for clip in train_ids + valid_ids}
        if len(set(test_ids)) != len(test_ids) or sources & other:
            raise ValueError("Duplicate clips or source overlap in OMG test set")
        evaluate(valid_features, valid_ids, valid_targets, output / "validation", "validation")
        evaluate(test_features, test_ids, labels(test_clips), output, "test")
