# 实验二的评估工具。
# 帧级结果直接对照逐帧标签，片段级结果先多数投票，两级均可输出混淆矩阵和 F1。
import itertools
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


CLIP_AGGREGATION = "majority_vote_first_frame_tie"


# 按每段有效帧数切分连续的预测序列。
# 取出现次数最多的类别，并列时取当前片段中最先出现的并列类。
def aggregate_clip_predictions(predictions, lengths):
    """Choose the most frequent frame prediction, breaking ties by first occurrence."""
    predictions = np.asarray(predictions, dtype=np.int32)
    lengths = np.asarray(lengths)
    if (predictions.ndim != 1 or lengths.ndim != 1 or lengths.dtype.kind not in "iu"
            or np.any(lengths <= 0)
            or lengths.sum() != predictions.size):
        raise ValueError("Clip lengths must partition the frame predictions")
    votes = []
    start = 0
    # `Counter` 保留类别首次出现顺序。
    # `max` 遇到相同票数时保留第一个最大值，从而实现平票规则。
    for end in np.cumsum(lengths):
        counts = Counter(predictions[start:end])
        votes.append(max(counts, key=counts.get))
        start = end
    return np.asarray(votes, dtype=np.int32)


# 保存两种粒度的真值与边界，并提供可选绘图的评估入口。
class Accuracy:
    # 建立整数真值数组和显示用类别名称，确保输出目录存在。
    def __init__(self, frame_labels, clip_labels, clip_lengths, experiment_name="", save_dir=None):
        self.clip_lengths = clip_lengths
        self.experiment_name = experiment_name
        self.save_dir = Path(save_dir) if save_dir is not None else Path(".")
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.target_all = np.asarray(frame_labels, dtype=np.int32)
        self.target_clips = np.asarray(clip_labels, dtype=np.int32)
        self.target_names = sorted([str(int(l)) for l in Counter(self.target_all).keys()])

    # 将矩阵绘制为色块并标注数字。
    # 归一化时在每个真实类别行内相除，无样本的行保留零值。
    def plot_confusion_matrix(
        self, cm, classes, normalize=False, title="Confusion matrix", cmap=plt.cm.Blues
    ):
        if normalize:
            row_sums = cm.sum(axis=1)[:, np.newaxis]
            cm = np.divide(
                cm.astype("float"),
                row_sums,
                out=np.zeros_like(cm, dtype=float),
                where=row_sums != 0,
            )

        plt.imshow(cm, interpolation="nearest", cmap=cmap)
        plt.title(title)
        plt.colorbar()
        tick_marks = np.arange(len(classes))
        plt.xticks(tick_marks, classes, rotation=45)
        plt.yticks(tick_marks, classes)

        fmt = ".2f" if normalize else "d"
        thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
        for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
            plt.text(
                j,
                i,
                format(cm[i, j], fmt),
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black",
            )

        plt.tight_layout()
        plt.ylabel("True label")
        plt.xlabel("Predicted label")

    # 按模型和评估级别命名文件，分别保存绝对计数图和行归一化图。
    def calc_cnf_matrix(self, target, predict, level="frames", prefix=None):
        cnf_matrix = confusion_matrix(target, predict)
        np.set_printoptions(precision=2)
        tag = prefix if prefix else self.experiment_name

        # 普通混淆矩阵
        title = f"{tag}_{level}_confusion_matrix"
        fig = plt.figure(figsize=(7, 6))
        self.plot_confusion_matrix(
            cnf_matrix, classes=self.target_names, title=f"{tag} ({level})"
        )
        plt.savefig(self.save_dir / f"{title}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        # 归一化混淆矩阵
        title_norm = f"{tag}_{level}_normalized_confusion_matrix"
        fig = plt.figure(figsize=(7, 6))
        self.plot_confusion_matrix(
            cnf_matrix,
            classes=self.target_names,
            normalize=True,
            title=f"{tag} ({level}, normalized)",
        )
        plt.savefig(self.save_dir / f"{title_norm}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # 检查预测数等于真值帧数，报告准确率、等权的 Macro-F1 与按类别样本数加权的 Weighted-F1。
    def by_frames(self, predict, prefix=None, save_plot=True):
        predict = np.asarray(predict, np.int32)
        assert self.target_all.shape[0] == predict.shape[0], (
            f"Invalid predict! expected {self.target_all.shape[0]}, got {predict.shape[0]}"
        )
        print(f"\n--- Frame-level Report ({prefix or self.experiment_name}) ---")
        print(
            classification_report(
                self.target_all, predict, target_names=self.target_names, zero_division=0
            )
        )
        if save_plot:
            self.calc_cnf_matrix(self.target_all, predict, level="frames", prefix=prefix)
        return {
            "acc": accuracy_score(self.target_all, predict),
            "macro_f1": f1_score(self.target_all, predict, average="macro", zero_division=0),
            "weighted_f1": f1_score(self.target_all, predict, average="weighted", zero_division=0),
        }

    # 对同一组帧预测执行片段投票，按片段真值计算指标，并返回一个类别编号对应一个片段的预测数组。
    def by_clips(self, predict, prefix=None, save_plot=True):
        predict_clips = aggregate_clip_predictions(predict, self.clip_lengths)
        assert self.target_clips.shape[0] == predict_clips.shape[0], "Invalid predict!"

        print(f"\n--- Clip-level Report ({prefix or self.experiment_name}) ---")
        print(
            classification_report(
                self.target_clips, predict_clips, target_names=self.target_names, zero_division=0
            )
        )
        if save_plot:
            self.calc_cnf_matrix(self.target_clips, predict_clips, level="clips", prefix=prefix)
        return {
            "prediction": predict_clips,
            "acc": accuracy_score(self.target_clips, predict_clips),
            "macro_f1": f1_score(self.target_clips, predict_clips, average="macro", zero_division=0),
            "weighted_f1": f1_score(self.target_clips, predict_clips, average="weighted", zero_division=0),
        }

