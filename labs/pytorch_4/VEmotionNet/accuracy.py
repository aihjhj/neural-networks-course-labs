# 实验四、五的连续情绪评价。
# 分别报告效价和唤醒度的阈值准确率、MAE、RMSE、CCC，支持帧级和片段级聚合。
import logging

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr

logger = logging.getLogger("root")


# 评价单帧模型，按片段 ID 将多张脸的预测汇总到一个片段。
class Accuracy:
    # 建立每帧真值、每段的真值均值及片段 ID 映射。
    # 默认误差阈值为 0.1。
    def __init__(self, data, threshold=0.1):
        super().__init__()
        self.data = data
        self.threshold = threshold
        self.target_names = ["Valence", "Arousal"]
        self.last_metrics = {}

        if not self.data:
            self.target_all = np.zeros((0, 2), dtype=np.float32)
            self.target_clips = np.zeros((0, 2), dtype=np.float32)
            return

        self.target_all = np.asarray(
            [[sample.valence, sample.arousal] for sample in self.data],
            dtype=np.float32,
        )

        # 解析器保证同一片段的帧连续出现。
        # 遇到新的片段 ID，先结算上一段的标签均值。
        idx = self.data[0].idx
        valence_per_clip, arousal_per_clip = [], []
        self.target_clips = []
        self.clip_ids_order = []
        for sample in self.data:
            if idx != sample.idx:
                self.clip_ids_order.append(idx)
                self.target_clips.append(
                    [np.mean(valence_per_clip), np.mean(arousal_per_clip)]
                )
                valence_per_clip, arousal_per_clip = [], []
                idx = sample.idx
            valence_per_clip.append(sample.valence)
            arousal_per_clip.append(sample.arousal)
        self.clip_ids_order.append(idx)
        self.target_clips.append([np.mean(valence_per_clip), np.mean(arousal_per_clip)])
        self.target_clips = np.asarray(self.target_clips, dtype=np.float32)
        self.target_clip_map = {
            clip_id: target
            for clip_id, target in zip(self.clip_ids_order, self.target_clips)
        }

    # 根据 Pearson 相关、预测与真值标准差和均值差计算 Lin CCC，常数序列或太短的序列返回 0。
    @staticmethod
    def calc_ccc(targets, predict):
        targets = np.asarray(targets, dtype=np.float64)
        predict = np.asarray(predict, dtype=np.float64)
        if targets.size < 2 or predict.size < 2:
            return 0.0
        std_gt = np.std(targets)
        std_pred = np.std(predict)
        if std_gt < 1e-8 or std_pred < 1e-8:
            return 0.0
        true_mean = np.mean(targets)
        pred_mean = np.mean(predict)
        rho, _ = pearsonr(predict, targets)
        if np.isnan(rho):
            return 0.0
        denom = std_pred**2 + std_gt**2 + (pred_mean - true_mean) ** 2
        if denom < 1e-12:
            return 0.0
        return float(2 * rho * std_gt * std_pred / denom)

    # 对两列分别计算误差和一致程度，误差严格小于阈值的比例乘 100 作为准确率，并记录超阈值幅度。
    def _eval_array(self, gt_arr, pred_arr, level_name, prefix):
        result = []
        details = {}
        if len(gt_arr) == 0 or len(pred_arr) == 0:
            for name in self.target_names:
                key = name.lower()
                result.append(0.0)
                details[f"{prefix}_acc_{key}"] = 0.0
                details[f"{prefix}_mae_{key}"] = 0.0
                details[f"{prefix}_rmse_{key}"] = 0.0
                details[f"{prefix}_ccc_{key}"] = 0.0
            return result, details

        lines = []
        for k, name in enumerate(self.target_names):
            gt_k = gt_arr[:, k]
            pred_k = pred_arr[:, k]
            target_t = torch.from_numpy(gt_k)
            pred_t = torch.from_numpy(pred_k)

            abs_err = (target_t - pred_t).abs()
            test_acc = float((abs_err < self.threshold).float().mean().item() * 100.0)
            over_err = F.relu(abs_err - self.threshold)
            over_err = over_err[over_err > 0]
            err_mean = float(over_err.mean().item()) if over_err.numel() > 0 else 0.0
            err_std = float(over_err.std().item()) if over_err.numel() > 1 else 0.0

            mae = float(np.mean(np.abs(gt_k - pred_k)))
            rmse = float(np.sqrt(np.mean((gt_k - pred_k) ** 2)))
            ccc = self.calc_ccc(gt_k, pred_k)

            key = name.lower()
            result.append(test_acc)
            details[f"{prefix}_acc_{key}"] = test_acc
            details[f"{prefix}_mae_{key}"] = mae
            details[f"{prefix}_rmse_{key}"] = rmse
            details[f"{prefix}_ccc_{key}"] = ccc

            lines.append(
                f"{name} ({level_name}, N={len(gt_k)}):\n"
                f"   accuracy (<{self.threshold}): {test_acc:.3f}%\n"
                f"   MAE={mae:.4f}, RMSE={rmse:.4f}, CCC={ccc:.4f}\n"
                f"   over-threshold error: mean={err_mean:.3f}, std={err_std:.3f}"
            )

        msg = "\n".join(lines) + "\n---------\n"
        print(msg)
        logger.info("\n%s", msg)
        return result, details

    # 按读取顺序对齐现有预测与帧标签，计算帧一级的指标并记录到 last_metrics。
    def by_frames(self, predict):
        predict = np.asarray(predict, dtype=np.float32)
        n = min(len(self.target_all), len(predict))
        result, details = self._eval_array(
            self.target_all[:n], predict[:n], "by frames", "frame"
        )
        self.last_metrics.update(details)
        return result

    # 优先按显式 ID 分组，对帧预测求均值并查找对应片段真值。
    # 旧调用可依赖数据原有的连续片段顺序。
    def by_clips(self, predict, clip_ids=None):
        predict = np.asarray(predict, dtype=np.float32)
        n = min(
            len(self.data),
            len(predict),
            len(clip_ids) if clip_ids is not None else len(self.data),
        )
        if n == 0:
            result, details = self._eval_array(
                np.zeros((0, 2), dtype=np.float32),
                np.zeros((0, 2), dtype=np.float32),
                "by clips",
                "val",
            )
            self.last_metrics.update(details)
            return result

        # 显式标识允许预测按实际批处理顺序到达，同时避免把其他片段的帧纳入均值。
        if clip_ids is not None:
            grouped = {}
            for pred_val, clip_id in zip(predict[:n], clip_ids[:n]):
                grouped.setdefault(clip_id, []).append(pred_val)
            ordered_ids = [cid for cid in grouped if cid in self.target_clip_map]
            predict_clips = np.asarray(
                [
                    np.mean(np.asarray(grouped[cid], dtype=np.float32), axis=0)
                    for cid in ordered_ids
                ],
                dtype=np.float32,
            )
            target_clips = np.asarray(
                [self.target_clip_map[cid] for cid in ordered_ids],
                dtype=np.float32,
            )
        else:
            idx = self.data[0].idx
            valence_per_clip, arousal_per_clip = [], []
            collected_predictions = []
            for sample, pred_val in zip(self.data[:n], predict[:n]):
                if idx != sample.idx:
                    collected_predictions.append(
                        [np.mean(valence_per_clip), np.mean(arousal_per_clip)]
                    )
                    valence_per_clip, arousal_per_clip = [], []
                    idx = sample.idx
                valence_per_clip.append(pred_val[0])
                arousal_per_clip.append(pred_val[1])
            collected_predictions.append(
                [np.mean(valence_per_clip), np.mean(arousal_per_clip)]
            )
            predict_clips = np.asarray(collected_predictions, dtype=np.float32)
            target_clips = self.target_clips

        m = min(len(target_clips), len(predict_clips))
        result, details = self._eval_array(
            target_clips[:m], predict_clips[:m], "by clips", "val"
        )
        self.last_metrics.update(details)
        return result

    # 每次评价清空旧指标，先计算帧级数据再计算片段级数据，返回片段阈值准确率。
    def __call__(self, targets, predict, clip_ids=None):
        self.last_metrics = {}
        self.by_frames(predict)
        return self.by_clips(predict, clip_ids=clip_ids)


# 评价窗口模型。
# 输入是窗口标注和预测，给出对同一片段求均值后的指标。
class Accuracy3D:
    # 保存输入窗口深度、误差阈值与输出列名称。
    def __init__(self, data, depth=1, threshold=0.1):
        super().__init__()
        self.depth = depth
        self.threshold = threshold
        self.target_names = ["Valence", "Arousal"]
        self.last_metrics = {}

    # 按片段 ID 对窗口真值和预测分别平均，没有 ID 时把输入视为已聚合值。
    # 最终计算两列连续目标指标。
    def by_clips(self, targets, predict, clip_ids=None):
        target_clips = np.asarray(targets, dtype=np.float32)
        predict_clips = np.asarray(predict, dtype=np.float32)
        # 工作批中的多个窗口可能属于同一片段，对真值和预测采用相同分组与顺序。
        if clip_ids is not None:
            n = min(len(target_clips), len(predict_clips), len(clip_ids))
            grouped_targets = {}
            grouped_predictions = {}
            for target, pred, clip_id in zip(
                target_clips[:n], predict_clips[:n], clip_ids[:n]
            ):
                grouped_targets.setdefault(clip_id, []).append(target)
                grouped_predictions.setdefault(clip_id, []).append(pred)
            ordered_ids = list(grouped_predictions)
            target_clips = np.asarray(
                [
                    np.mean(np.asarray(grouped_targets[cid]), axis=0)
                    for cid in ordered_ids
                ],
                dtype=np.float32,
            )
            predict_clips = np.asarray(
                [
                    np.mean(np.asarray(grouped_predictions[cid]), axis=0)
                    for cid in ordered_ids
                ],
                dtype=np.float32,
            )

        result = []
        details = {}
        lines = []
        for k, name in enumerate(self.target_names):
            gt_k = target_clips[:, k]
            pred_k = predict_clips[:, k]
            abs_err = np.abs(gt_k - pred_k)
            test_acc = float(np.mean(abs_err < self.threshold) * 100.0)
            over_err = abs_err[abs_err > self.threshold] - self.threshold
            err_mean = float(np.mean(over_err)) if len(over_err) > 0 else 0.0
            err_std = float(np.std(over_err)) if len(over_err) > 1 else 0.0
            mae = float(np.mean(abs_err))
            rmse = float(np.sqrt(np.mean((gt_k - pred_k) ** 2)))
            ccc = Accuracy.calc_ccc(gt_k, pred_k)

            key = name.lower()
            result.append(test_acc)
            details[f"val_acc_{key}"] = test_acc
            details[f"val_mae_{key}"] = mae
            details[f"val_rmse_{key}"] = rmse
            details[f"val_ccc_{key}"] = ccc

            lines.append(
                f"{name} (by clips 3D, N={len(gt_k)}):\n"
                f"   accuracy (<{self.threshold}): {test_acc:.3f}%\n"
                f"   MAE={mae:.4f}, RMSE={rmse:.4f}, CCC={ccc:.4f}\n"
                f"   over-threshold error: mean={err_mean:.3f}, std={err_std:.3f}"
            )

        msg = "\n".join(lines) + "\n---------\n"
        print(msg)
        logger.info("\n%s", msg)
        self.last_metrics = details
        return result

    # 统一训练器与评估脚本的调用形式，将窗口标签、预测和片段编号传给片段评估。
    def __call__(self, targets, predict, clip_ids=None):
        return self.by_clips(targets, predict, clip_ids=clip_ids)
