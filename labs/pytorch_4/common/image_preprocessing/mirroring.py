# 提供可按概率启用的简单水平镜像变换，供图像预处理兼容调用。
import numpy as np


# 以给定概率将图像左右翻转。
class Mirroring:
    """Apply mirror trick for face images, randomly mirror input images."""

    # 保存镜像发生的概率。
    def __init__(self, m_prob):
        self.m_prob = m_prob

    # 在 [0, 1) 内均匀取一个随机数，低于配置概率时用 `np.fliplr` 反转图像的左右列。
    def flip(self, img):
        """Run mirroring."""
        if np.random.uniform(0, 1) < self.m_prob:
            return np.fliplr(img)
        else:
            return img
