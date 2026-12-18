# 将已读取的样本整理成训练张量和连续回归标签，支持单帧图像与多帧窗口。
import numpy as np
import torch

from pytorch_4.common.abstract.abstract_batch_processor import AbstractBatchProcessor
from pytorch_4.common.batcher.batch_primitives import TorchBatch


# 直接堆叠定长输入与效价、唤醒度标签。
class SimpleBatchProcessor(AbstractBatchProcessor):
    """Simple data processors."""

    # 判断 CUDA 是否可用，只有在向 GPU 传输时才允许锁页和异步传输。
    def __init__(self, cuda_id, use_pin_memory, use_async):
        self.use_cuda = (cuda_id != -1) and torch.cuda.is_available()
        self.cuda_id = cuda_id if self.use_cuda else -1
        self.use_pin_memory = bool(use_pin_memory) and self.use_cuda
        self.use_async = bool(use_async) and self.use_cuda

    # 从样本对象取图像和两列目标，堆成 CPU 批张量，必要时移动到指定显卡。
    def pre_processing(self, batch):
        torchBatch = TorchBatch(
            [sample.image for sample in batch.data_samples],
            [[sample.valence, sample.arousal] for sample in batch.data_samples],
            use_pin_memory=self.use_pin_memory,
        )
        data = torchBatch.data
        target = torchBatch.labels

        if self.use_cuda:
            data = data.to(self.cuda_id, non_blocking=self.use_async)
            target = target.to(self.cuda_id, non_blocking=self.use_async)

        return data, target

    # 为抽象接口保留的批后处理入口，当前实现不做额外变换。
    def post_processing(self, data):
        pass


# 支持单帧 NCHW 和多帧 NCDHW 两种布局，类名沿用历史实现。
class BatchProcessor4D(AbstractBatchProcessor):
    """支持 2D (depth=1 -> NCHW) 与 3D (depth>1 -> NCDHW) 的批处理器。"""

    # 保存帧深度和数据传输选项，验证和推理按同样深度拆分窗口。
    def __init__(self, depth, cuda_id, use_pin_memory, use_async):
        self.depth = int(depth)
        self.use_cuda = (cuda_id != -1) and torch.cuda.is_available()
        self.cuda_id = cuda_id if self.use_cuda else -1
        self.use_pin_memory = bool(use_pin_memory) and self.use_cuda
        self.use_async = bool(use_async) and self.use_cuda

    # 逐组取出连续排列的 depth 帧。
    # 多帧组按通道放在时间轴之前并对标签求均值，单帧组直接保留原目标。
    def pre_processing(self, batch):
        frames = []
        labels = []
        # 总帧数按窗口深度整除，采样器保证同一窗口所需的样本在批内相邻。
        num_groups = len(batch.data_samples) // self.depth

        for i in range(num_groups):
            if self.depth == 1:
                sample = batch.data_samples[i]
                frames.append(sample.image)
                labels.append([sample.valence, sample.arousal])
            else:
                image3D, valence, arousal = [], [], []
                for j in range(self.depth):
                    sample = batch.data_samples[i * self.depth + j]
                    image3D.append(sample.image)
                    valence.append(sample.valence)
                    arousal.append(sample.arousal)
                # (D, C, H, W) -> (C, D, H, W)
                # 三维卷积层要求单样本形状 `[C, D, H, W]`，因此需要把堆叠得到的帧轴移到通道轴之后。
                frame = np.stack(image3D, axis=0)
                frames.append(np.transpose(frame, (1, 0, 2, 3)))
                labels.append([np.mean(valence), np.mean(arousal)])

        torchBatch = TorchBatch(frames, labels, use_pin_memory=self.use_pin_memory)
        data = torchBatch.data
        target = torchBatch.labels

        if self.use_cuda:
            data = data.to(self.cuda_id, non_blocking=self.use_async)
            target = target.to(self.cuda_id, non_blocking=self.use_async)

        return data, target

    # 为通用处理器接口保留的批后处理入口。
    def post_processing(self, data):
        pass
