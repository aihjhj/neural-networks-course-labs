# 实验六的连续情绪评价。
# 主流程的每行预测已对应整段录音，不需要再对时间轴做回归聚合。
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr


# 兼容历史的帧级与顺序分段评价方式，并提供当前录音评价共享的 CCC 计算。
class Accuracy:
    # 以给定顺序构造帧真值，再按相邻的片段编号计算每段标签均值。
    def __init__(self, data, threshold=0.1):
        super().__init__()
        self.data = data
        self.threshold = threshold

        self.target_all = np.asarray(
            [[sample.valence, sample.arousal] for sample in self.data],
            dtype=np.float32,
        )

        idx = self.data[0].idx
        valence_per_clip, arousal_per_clip = [], []
        self.target_clips = []
        for sample in self.data:
            if idx != sample.idx:
                self.target_clips.append(
                    [np.mean(valence_per_clip), np.mean(arousal_per_clip)]
                )
                valence_per_clip, arousal_per_clip = [], []
                idx = sample.idx
            valence_per_clip.append(sample.valence)
            arousal_per_clip.append(sample.arousal)
        self.target_clips.append([np.mean(valence_per_clip), np.mean(arousal_per_clip)])
        self.target_clips = np.asarray(self.target_clips, dtype=np.float32)

        self.target_names = ["Valence", "Arousal"]

    # 用 Pearson 相关、标准差和均值差计算 CCC。
    # 预测或真值近似常数时返回 0。
    @staticmethod
    def calc_ccc(targets, predict):
        targets = np.asarray(targets, dtype=np.float64)
        predict = np.asarray(predict, dtype=np.float64)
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

    # 分别打印效价和唤醒度的阈值准确率、MAE、RMSE、CCC 和超阈值误差幅度。
    def _eval_array(self, gt_arr, pred_arr, level_name):
        result = []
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

            result.append(test_acc)
            print(f"{name} ({level_name}):")
            print(f"   accuracy (<{self.threshold}): {test_acc:.3f}%")
            print(f"   MAE={mae:.4f}, RMSE={rmse:.4f}, CCC={ccc:.4f}")
            print(f"   over-threshold error: mean={err_mean:.3f}, std={err_std:.3f}")
        print("---------\n")
        return result

    # 用帧数组的共同长度对齐预测和真值，交给统一评价函数。
    def by_frames(self, predict):
        predict = np.asarray(predict, dtype=np.float32)
        n = min(len(self.target_all), len(predict))
        return self._eval_array(self.target_all[:n], predict[:n], "by frames")

    # 用顺序连续的片段 ID 累积帧预测，取均值后与片段真值比较。
    def by_clips(self, predict):
        predict = np.asarray(predict, dtype=np.float32)
        n = min(len(self.data), len(predict))
        idx = self.data[0].idx
        valence_per_clip, arousal_per_clip = [], []
        predict_clips = []
        for sample, pred_val in zip(self.data[:n], predict[:n]):
            if idx != sample.idx:
                predict_clips.append(
                    [np.mean(valence_per_clip), np.mean(arousal_per_clip)]
                )
                valence_per_clip, arousal_per_clip = [], []
                idx = sample.idx
            valence_per_clip.append(pred_val[0])
            arousal_per_clip.append(pred_val[1])
        predict_clips.append([np.mean(valence_per_clip), np.mean(arousal_per_clip)])
        predict_clips = np.asarray(predict_clips, dtype=np.float32)

        m = min(len(self.target_clips), len(predict_clips))
        return self._eval_array(self.target_clips[:m], predict_clips[:m], "by clips")

    # 执行旧式帧和片段两级评价，返回片段指标。
    def __call__(self, targets, predict):
        self.by_frames(predict)
        return self.by_clips(predict)


# 当前主流程使用的录音级指标计算器，每行已经是一个独立片段。
class Accuracy3D:
    # 记录阈值、连续目标名称和通用接口所需的窗口深度字段。
    def __init__(self, data, depth=1, threshold=0.1):
        super().__init__()
        self.depth = depth
        self.last_metrics = {}
        self.threshold = threshold
        self.target_names = ["Valence", "Arousal"]

    # 直接对两列已对齐的录音预测求指标，更新 last_metrics 供训练选优与 JSON 导出。
    def by_clips(self, targets, predict):
        target_clips = np.asarray(targets, dtype=np.float32)
        predict_clips = np.asarray(predict, dtype=np.float32)

        result = []
        self.last_metrics = {}
        for k, name in enumerate(self.target_names):
            gt_k = target_clips[:, k]
            pred_k = predict_clips[:, k]
            abs_err = np.abs(gt_k - pred_k)
            # 阈值准确率是绝对误差严格小于设定阈值的片段百分比。
            # 它是回归指标。
            test_acc = float(np.mean(abs_err < self.threshold) * 100.0)
            over_err = abs_err[abs_err > self.threshold] - self.threshold
            err_mean = float(np.mean(over_err)) if len(over_err) > 0 else 0.0
            err_std = float(np.std(over_err)) if len(over_err) > 1 else 0.0
            mae = float(np.mean(abs_err))
            rmse = float(np.sqrt(np.mean((gt_k - pred_k) ** 2)))
            ccc = Accuracy.calc_ccc(gt_k, pred_k)

            result.append(test_acc)
            axis = name.lower()
            self.last_metrics.update({
                f"val_acc_{axis}": test_acc, f"val_mae_{axis}": mae,
                f"val_rmse_{axis}": rmse, f"val_ccc_{axis}": ccc,
            })
            print(f"{name} (by clips 3D):")
            print(f"   accuracy (<{self.threshold}): {test_acc:.3f}%")
            print(f"   MAE={mae:.4f}, RMSE={rmse:.4f}, CCC={ccc:.4f}")
            print(f"   over-threshold error: mean={err_mean:.3f}, std={err_std:.3f}")
        print("---------\n")
        return result

    # 接受通用训练器传来的参数形式。
    # 录音已逐段对应，直接对整段预测进行评估。
    def __call__(self, targets, predict, clip_ids=None):
        return self.by_clips(targets, predict)