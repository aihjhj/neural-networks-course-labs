# 实验六的频谱网络。
# 二维卷积压缩时间与频率，再对有效时间位置求通道均值及方差，把任意长度录音变成固定长度表示。
import random

import torch
import torch.nn as nn
import torch.nn.functional as F


# 按有效帧掩码算总体方差和均值。
# 两个统计量拼接可同时描述通道的平均强度和时间波动。
class MaskedStatisticalPooling(nn.Module):
    """Concatenate the temporal mean and population variance of valid frames."""

    # 输入 `[B, C, T]` 的特征及 `[B, 1, T]` 的二值掩码，只统计有效时间位置，返回 `[B, 2C]`。
    def forward(self, x, mask):
        # x: [B, C, T'], mask: [B, 1, T'] (1=有效帧, 0=补零帧)
        # 有效时间步数是均值和总体方差的分母，极短或全空掩码通过下界避免除以零。
        mask_sum = mask.sum(dim=2).clamp(min=1.0)  # [B, 1]
        mean = (x * mask).sum(dim=2) / mask_sum  # [B, C]
        diff = (x - mean.unsqueeze(2)) * mask
        var = (diff * diff).sum(dim=2) / mask_sum
        return torch.cat([mean, var], dim=1)


# 包含四块二维卷积、时间掩码池化和连续值回归头。
# 训练和推理分别处理历史方式和实长标记。
class STPNet(nn.Module):
    """2D 时频卷积 + SpecAugment + 按有效时间帧拼接均值和方差的统计池化网络。"""

    # 前三块将时间轴缩小八倍，第四块仅缩频率轴。
    # 256 通道的均值和方差构成 512 维，再经 128 维中间层输出两个值。
    def __init__(
        self,
        num_classes=2,
        depth=18,
        in_channels=80,
    ):
        super().__init__()
        self.in_channels = in_channels

        self.conv_blocks = nn.Sequential(
            # Block 1: [B, 1, 80, T] -> [B, 32, 40, T/2]
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),
            # Block 2: [B, 32, 40, T/2] -> [B, 64, 20, T/4]
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),
            # Block 3: [B, 64, 20, T/4] -> [B, 128, 10, T/8]
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),
            # Block 4: [B, 128, 10, T/8] -> [B, 256, 5, T/8]
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),
        )

        self.stat_pool = MaskedStatisticalPooling()
        self.regressor = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(512, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes),
        )

    # 复制频谱后，以概率随机遮住一段频带或一小段时间，减少模型对单个时频区域的依赖。
    @staticmethod
    def _spec_augment(x, valid_mask):
        """轻量 SpecAugment：随机频带遮蔽 + 随机时间遮蔽（仅作用于有效帧）。"""
        b, f, t = x.shape
        out = x.clone()
        for i in range(b):
            valid_len = int(valid_mask[i].sum().item())
            if valid_len <= 0:
                continue
            if random.random() < 0.5:
                f_width = random.randint(2, min(10, f // 4))
                f0 = random.randint(0, f - f_width)
                out[i, f0 : f0 + f_width, :valid_len] = 0.0
            if valid_len > 16 and random.random() < 0.5:
                t_width = random.randint(2, max(2, int(valid_len * 0.15)))
                t0 = random.randint(0, valid_len - t_width)
                out[i, :, t0 : t0 + t_width] = 0.0
        return out

    # 确保最短输入能通过池化，把补齐位置填成背景值，再卷积并沿频率求平均。
    # 掩码用相同步长下采样后做统计池化。
    def _pooled_features(self, data, valid_mask):
        if data.shape[-1] < 16:
            pad_len = 16 - data.shape[-1]
            data = F.pad(data, (0, pad_len), value=0.0)
            valid_mask = F.pad(valid_mask, (0, pad_len), value=False)

        data = torch.where(
            valid_mask.unsqueeze(1), data, -4.0
        )
        data = data / 4.0

        if self.training:
            data = self._spec_augment(data, valid_mask)

        # 频谱先补一个图像通道，再交给二维卷积。
        # 对频率轴求均值后只剩通道和时间两个特征轴。
        feat = self.conv_blocks(data.unsqueeze(1))
        feat = feat.mean(dim=2)

        # Match the three temporal max-pooling layers in conv_blocks.
        # 三次最大池化与前三个卷积块的时间下采样对齐，一个池化格只要包含有效位置就被视为有效。
        mask_out = valid_mask.unsqueeze(1).to(feat.dtype)
        for _ in range(3):
            mask_out = F.max_pool1d(mask_out, kernel_size=2, stride=2)
        mask_out = mask_out[:, :, :feat.shape[-1]]

        return self.stat_pool(feat, mask_out)

    # 输入 `[B, 80, T]` 或带一个输入通道的四维频谱。
    # 识别有效长度，按独立宽度执行推理，最后回归效价、唤醒度。
    def forward(self, data):
        if data.ndim == 4 and data.shape[1] == 1:
            data = data.squeeze(1)

        # 补齐列由全列负无穷识别。
        # 旧的零补齐输入同时用列幅值推断哪些列含信号。
        marked_padding = torch.isneginf(data).all(dim=1)
        nonzero = (data.abs().sum(dim=1) > 1e-6) & ~marked_padding
        # 训练保持原有的非零掩码逻辑，静音录音保留首列以便正常计算统计量。
        if self.training:
            # Keep the original training mask and handle an entirely silent clip.
            nonzero[:, 0] |= ~nonzero.any(dim=1)
            data = data.masked_fill(marked_padding.unsqueeze(1), 0.0)
            return self.regressor(self._pooled_features(data, nonzero))

        # New batches describe actual length even when valid columns contain zeros.
        # For legacy zero-padded inputs, keep all columns through the last nonzero one.
        positions = torch.arange(data.shape[-1], device=data.device)
        end = data.shape[-1]
        # 有显式标记时以首个补齐列为终点，因此录音内部的真实零列也算有效。
        # 历史零补齐输入退回最后非零列。
        marked_lengths = torch.where(marked_padding, positions, end).amin(dim=1)
        legacy_lengths = torch.where(nonzero, positions + 1, 0).amax(dim=1)
        lengths = torch.where(marked_lengths < end, marked_lengths, legacy_lengths)
        valid = positions < lengths.unsqueeze(1)
        # One width per clip keeps convolution boundaries independent of batch mates.
        # The width includes a right pad and aligns the three temporal pooling stages.
        # 录音宽度固定为下一个 8 的倍数且至少 16。
        # 相同宽度的样本合批，逐条与批量推理使用相同卷积边界。
        widths = ((lengths // 8 + 1) * 8).clamp_min(16)
        pooled = data.new_empty((data.shape[0], self.regressor[1].in_features))
        for width in widths.unique().tolist():
            indices = (widths == width).nonzero(as_tuple=True)[0]
            batch = data[..., :width].index_select(0, indices)
            mask = valid[..., :width].index_select(0, indices)
            pad_len = max(0, width - batch.shape[-1])
            if pad_len:
                batch = F.pad(batch, (0, pad_len))
                mask = F.pad(mask, (0, pad_len), value=False)
            # 按原样本位置写回 512 维向量，保持最终预测与进入批次的标签顺序一致。
            pooled.index_copy_(0, indices, self._pooled_features(batch, mask))
        return self.regressor(pooled)
