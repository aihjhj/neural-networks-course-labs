# 实现精确 t-SNE 的高维邻居概率和低维 KL 目标，低维坐标由 PyTorch 的 Embedding 参数维护。
import numpy as np
import torch
from torch import nn


# 输入 `[N, N]` 的高维距离平方矩阵。
# 逐行寻找匹配指定困惑度的高斯带宽，最终返回总和为 1 的对称联合概率矩阵。
def joint_probabilities(distances_squared, perplexity):
    """Find each Gaussian bandwidth, then symmetrize the conditional probabilities."""
    n = len(distances_squared)
    if not 1 <= perplexity < n:
        raise ValueError("perplexity must be at least 1 and less than the sample count")
    off_diagonal = ~np.eye(n, dtype=bool)
    distances = np.asarray(distances_squared, dtype=np.float64)[off_diagonal].reshape(n, -1)
    # 每行减去最小距离会给该行的指数权重乘上相同常数，归一化后的概率不变，同时减小下溢风险。
    distances -= distances.min(axis=1, keepdims=True)
    target_entropy = np.log(perplexity)
    precision = np.ones(n)
    lower = np.zeros(n)
    upper = np.full(n, np.inf)
    # 用 log(困惑度) 作为目标熵。
    # 熵过大时提高精度、缩小带宽，反之降低精度。
    for _ in range(60):
        weights = np.exp(-distances * precision[:, None])
        normalizer = weights.sum(axis=1)
        conditional = weights / normalizer[:, None]
        entropy = np.log(normalizer) + precision * (conditional * distances).sum(axis=1)
        if np.max(np.abs(entropy - target_entropy)) < 1e-5:
            break
        too_high = entropy > target_entropy
        lower = np.where(too_high, precision, lower)
        upper = np.where(too_high, upper, precision)
        precision = np.where(np.isfinite(upper), (lower + upper) / 2, precision * 2)
    # 将条件概率放回非对角位置，合并 i 到 j 与 j 到 i 的概率，再按样本数归一化。
    probabilities = np.zeros((n, n), dtype=np.float64)
    probabilities[off_diagonal] = conditional.ravel()
    return (probabilities + probabilities.T) / (2 * n)


# 每个样本的低维坐标是一个待学习参数向量。
# 给定高维概率和样本对索引，前向计算两种邻居分布之间的 KL 散度。
class TSNE(nn.Module):
    # 创建 `[点数, 投影维数]` 的嵌入权重。
    # 用集中在原点附近的小噪声初始化，避免初始坐标过于分散。
    def __init__(self, n_points, n_dim):
        super().__init__()
        self.n_points = n_points
        self.n_dim = n_dim
        # 使用标准 t-SNE 的小方差初始化，避免初始距离过大陷入局部最优
        self.logits = nn.Embedding(n_points, n_dim)
        nn.init.normal_(self.logits.weight, mean=0.0, std=1e-4)

    # 用两个索引向量查找样本对坐标，在全量异点对上归一化 Student t 相似度。
    # 分布越接近高维概率，KL 损失越小。
    def forward(self, pij, i, j):
        # Windows 下 numpy 默认 int32，nn.Embedding 必须转为 long (int64)
        x_i = self.logits(i.long())
        x_j = self.logits(j.long())

        # 计算低维欧氏距离平方和学生 t 分布相似度 q_ij
        dist_sq = torch.sum((x_i - x_j) ** 2, dim=1)
        qij = 1.0 / (1.0 + dist_sq)

        # 全局归一化 q_ij（配合全量 batch 使用，保证 sum(q_ij) = 1）
        eps = 1e-12
        qij = qij / (torch.sum(qij) + eps)

        # 计算 KL 散度: sum(p_ij * log(p_ij / q_ij))，理论上恒 >= 0
        pij_safe = torch.clamp(pij, min=eps)
        qij_safe = torch.clamp(qij, min=eps)
        loss_kld = pij * (torch.log(pij_safe) - torch.log(qij_safe))
        return loss_kld.sum()
