# 实验五的三维卷积模型，在时间与空间维上同时提取特征，每个五帧窗口给出两个连续值。
import torch.nn as nn


# 四个时空卷积块逐步增加通道数，并压缩特征的时间轴和空间轴。
# 全局平均后接线性回归头。
class SimpleCNN3D(nn.Module):
    """Four-block 3D CNN for [B, C, D, H, W] inputs."""

    # 搭建 Conv3d、BatchNorm3d、ReLU 和不同池化步幅，最终将 256 通道向量映射成效价和唤醒度。
    def __init__(self, num_classes=2, in_channels=3):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1: [B, 3, D, 128, 128] -> [B, 32, D, 64, 64]
            nn.Conv3d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
            # Block 2: [B, 32, D, 64, 64] -> [B, 64, ceil(D/2), 32, 32]
            nn.Conv3d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            # 时间池化采用向上取整，奇数长度末尾可参与池化。
            # 五帧经过三次池化后的时间长度依次为 5、3、2。
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2), ceil_mode=True),
            # Block 3: [B, 64, D', 32, 32] -> [B, 128, ceil(D'/2), 16, 16]
            nn.Conv3d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2), ceil_mode=True),
            # Block 4: [B, 128, D'', 16, 16] -> [B, 256, D'', 16, 16]
            nn.Conv3d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
        )

        self.regressor = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    # 输入 `[B, 3, 5, 128, 128]` 的 RGB 视频窗口。
    # 对卷积特征的时间、高和宽全局求均值，输出 `[B, 2]`。
    def forward(self, x):
        features = self.features(x)
        return self.regressor(features.mean(dim=(2, 3, 4)))


# 适配通用入口需要的模型参数形式，验证实验五的结构和输入深度。
class CNNNet(nn.Module):
    # 记录输入尺寸，只接受 SimpleCNN3D 和五帧窗口配置，按连续目标数构建模型。
    def __init__(
        self,
        num_classes,
        depth,
        data_size,
        emb_name=None,
        pretrain_weight=None,
        net_type="SimpleCNN3D",
        use_pretrained=False,
    ):
        super().__init__()
        self.sample_size = data_size["width"]
        self.sample_duration = data_size["depth"]
        self.net_type = net_type

        if net_type != "SimpleCNN3D" or self.sample_duration != 5:
            raise ValueError("Task 5 requires SimpleCNN3D with five frames")
        self.net = SimpleCNN3D(num_classes=num_classes)

    # 把已经排列为五维的视频批直接交给内部三维网络。
    def forward(self, data):
        return self.net(data)