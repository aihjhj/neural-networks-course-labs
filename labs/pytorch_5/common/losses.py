# 实验五、六使用的连续值损失。
# 支持只用 MSE、只用 CCC 或按配置权重组合两者。
import torch
import torch.nn as nn


# 在小批次内按目标列计算 Lin 一致性相关系数，再取 `1 - 平均 CCC` 作为待最小化目标。
class CCCLoss(nn.Module):
    """Concordance correlation loss from arXiv:1704.08619."""

    # 保存分母稳定项 epsilon，用于方差很小或目标为常数的批次。
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    # 预测和真值均为 `[批大小, 目标数]`。
    # 按列求总体方差、协方差和均值差，不同目标最后等权平均。
    def forward(self, logits, targets):
        mean_pred = torch.mean(logits, dim=0)
        mean_gt = torch.mean(targets, dim=0)

        pred_centered = logits - mean_pred
        gt_centered = targets - mean_gt

        var_pred = torch.mean(pred_centered**2, dim=0)
        var_gt = torch.mean(gt_centered**2, dim=0)
        cov = torch.mean(pred_centered * gt_centered, dim=0)

        # 按目标分别计算 CCC，分母加入稳定项，最后最小化两个目标的平均不一致程度。
        denom = var_pred + var_gt + (mean_pred - mean_gt) ** 2 + self.eps
        ccc = (2.0 * cov) / denom
        return 1.0 - torch.mean(ccc)


# 按 YAML 的 `losses` 字段组合已开启的目标，并在训练记录中分别记录损失数值。
class TotalLoss(nn.Module):
    # 记下配置中开启的目标名，创建 MSE 和 CCC 计算模块供前向调用。
    def __init__(self, loss_param, num_samples_per_classes, cuda_id):
        super().__init__()
        self.loss_param = loss_param
        self.loss_types = list(loss_param.keys())
        self.mse_loss = nn.MSELoss()
        self.ccc_loss = CCCLoss()

    # 将各目标乘配置权重后相加，返回仍可求梯度的标量。
    # 可选写入日志记录损失的原始值。
    def forward(
        self, logits, targets, emb=None, emb_norm=None, step=None, summary_writer=None
    ):
        total_loss = None

        if "MSE" in self.loss_types:
            weight = float(self.loss_param["MSE"]["w"])
            mse_value = self.mse_loss(logits, targets)
            total_loss = weight * mse_value
            if summary_writer is not None and step is not None:
                summary_writer.add_scalar("loss_mse", mse_value.item(), global_step=step)

        if "CCC" in self.loss_types:
            weight = float(self.loss_param["CCC"]["w"])
            ccc_value = self.ccc_loss(logits, targets)
            weighted_ccc = weight * ccc_value
            total_loss = (
                weighted_ccc if total_loss is None else total_loss + weighted_ccc
            )
            if summary_writer is not None and step is not None:
                summary_writer.add_scalar(
                    "loss_ccc", ccc_value.item(), global_step=step
                )

        # 没有任何受支持目标时给出明确配置错误，避免训练循环拿到不可求梯度的空值。
        if total_loss is None:
            raise ValueError(
                f"未配置有效的损失函数，当前 losses={self.loss_types}，支持: MSE, CCC"
            )
        return total_loss
