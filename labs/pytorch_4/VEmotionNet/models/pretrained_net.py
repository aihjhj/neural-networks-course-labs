# 实验四的模型结构。
# 将 TorchVision ResNet18 的分类头改成两个连续值的回归头。
import torch.nn as nn


# 在通用训练接口下封装用于单帧情绪回归的 ResNet18。
class CNNNet(nn.Module):
    # 根据配置选择随机初始化或默认 ImageNet 权重，保留卷积骨干，将最终全连接层换成 Dropout 与新的线性输出。
    def __init__(
        self,
        num_classes,
        depth,
        data_size,
        emb_name=None,
        pretrain_weight=None,
        net_type="ResNet18",
        use_pretrained=False,
    ):
        super().__init__()
        self.sample_size = data_size["width"]
        self.sample_duration = data_size["depth"]
        self.net_type = net_type

        if net_type != "ResNet18":
            raise ValueError(f"Unsupported Task 4 model: {net_type}")
        from torchvision.models import ResNet18_Weights, resnet18

        # `use_pretrained` 只决定骨干的初始参数来源。
        # 原来用于 ImageNet 类别预测的最后一层一律换掉。
        weights = ResNet18_Weights.DEFAULT if use_pretrained else None
        self.net = resnet18(weights=weights)
        self.net.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(self.net.fc.in_features, num_classes),
        )

    # 兼容含一个时间位置的五维张量和标准的四维图像批。
    # 去掉单帧时间轴后，返回每张图像的两个预测数值。
    def forward(self, data):
        # 兼容 [B, C, 1, H, W] 与 [B, C, H, W]
        if data.ndim == 5 and data.shape[2] == 1:
            data = data.squeeze(2)
        return self.net(data)
