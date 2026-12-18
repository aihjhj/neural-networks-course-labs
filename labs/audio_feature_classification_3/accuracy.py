# 实验三的分类评价。
# 按声学帧数展开真实标签，并对帧预测、片段预测分别生成报告和混淆矩阵。
import matplotlib

matplotlib.use("Agg")

import itertools
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


# 管理当前数据集的标签顺序、类别显示名和评估输出目录。
class Accuracy:
    # 接受片段对象或标签整数。
    # 提供每段正整数帧数时，为每帧复制其所属片段的标签。
    def __init__(self, data, experiment_name="", save_dir=None, label_map=None, *, frame_lengths=None):
        super().__init__()
        self.experiment_name = experiment_name
        self.save_dir = Path(save_dir) if save_dir is not None else Path(".")
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.target_clips = np.asarray(
            [int(round(float(getattr(clip, "labels", clip)))) for clip in data], dtype=np.int32
        )
        self.target_frames = None
        if frame_lengths is not None:
            lengths = np.asarray(frame_lengths)
            if (lengths.shape != self.target_clips.shape or lengths.dtype.kind not in "iu"
                    or np.any(lengths <= 0)):
                raise ValueError("Expected a positive frame count for each clip")
            self.target_frames = np.repeat(self.target_clips, lengths)
        self.labels_int = sorted(int(l) for l in Counter(self.target_clips).keys())
        self.label_map = label_map or {}
        self.target_names = [
            self.label_map.get(lbl, str(lbl)) for lbl in self.labels_int
        ]

    # 绘制原始计数或真实类别的行比例。
    # 零样本类别避免除以零，单元格文字按背景深浅着色。
    def plot_confusion_matrix(
        self, cm, classes, normalize=False, title="Confusion matrix", cmap=plt.cm.Blues
    ):
        if normalize:
            cm_float = cm.astype("float")
            row_sums = cm_float.sum(axis=1)[:, np.newaxis]
            cm = np.divide(
                cm_float, row_sums, out=np.zeros_like(cm_float), where=row_sums != 0
            )

        plt.imshow(cm, interpolation="nearest", cmap=cmap)
        plt.title(title)
        plt.colorbar()
        tick_marks = np.arange(len(classes))
        plt.xticks(tick_marks, classes, rotation=45, ha="right")
        plt.yticks(tick_marks, classes)

        fmt = ".2f" if normalize else "d"
        thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
        for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
            plt.text(
                j,
                i,
                format(cm[i, j], fmt),
                horizontalalignment="center",
                verticalalignment="center",
                color="white" if cm[i, j] > thresh else "black",
            )

        plt.ylabel("True label")
        plt.xlabel("Predicted label")
        plt.tight_layout()

    # 使用固定类别顺序计算混淆矩阵，并将原始版、归一化版分别写入 PNG。
    def calc_cnf_matrix(self, target, predict, prefix="", *, level="clips"):
        cnf_matrix = confusion_matrix(target, predict, labels=self.labels_int)

        tag = f"{self.experiment_name}_{prefix}" if prefix else self.experiment_name
        tag = tag.strip("_")

        fig = plt.figure(figsize=(8, 7))
        self.plot_confusion_matrix(
            cnf_matrix, classes=self.target_names, title=f"{tag} Confusion Matrix"
        )
        plt.savefig(self.save_dir / f"{tag}_{level}_confusion_matrix.png", dpi=150)
        plt.close(fig)

        fig = plt.figure(figsize=(8, 7))
        self.plot_confusion_matrix(
            cnf_matrix,
            classes=self.target_names,
            normalize=True,
            title=f"{tag} Normalized Confusion Matrix",
        )
        plt.savefig(
            self.save_dir / f"{tag}_{level}_normalized_confusion_matrix.png", dpi=150
        )
        plt.close(fig)

    # 确定帧真值已按长度展开，再交给统一评价例程处理。
    def by_frames(self, predict, prefix="frame"):
        if self.target_frames is None:
            raise ValueError("Frame evaluation requires frame_lengths")
        return self._evaluate(self.target_frames, predict, prefix, "frames")

    # 用整段录音的真实情绪评价调用方已经聚合好的类别，每段只计一次。
    def by_clips(self, predict, prefix=""):
        return self._evaluate(self.target_clips, predict, prefix, "clips")

    # 校验预测与真值形状，输出分类报告、准确率和两种 F1。
    # 类别无预测时用零分处理有关比率。
    def _evaluate(self, target, prediction, prefix, level):
        prediction = np.asarray(prediction, dtype=np.int32)
        if target.shape != prediction.shape:
            raise ValueError(f"Expected {len(target)} {level} predictions, found {len(prediction)}")
        report = classification_report(
            target, prediction, labels=self.labels_int, target_names=self.target_names, zero_division=0,
        )
        print(report)
        self.calc_cnf_matrix(target, prediction, prefix=prefix, level=level)
        return {
            "acc": float(accuracy_score(target, prediction)),
            "macro_f1": float(f1_score(target, prediction, labels=self.labels_int, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(target, prediction, labels=self.labels_int, average="weighted", zero_division=0)),
            "report": report,
        }
