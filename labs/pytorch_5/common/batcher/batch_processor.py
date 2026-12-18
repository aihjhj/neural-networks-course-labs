# 将已读取的图像、视频窗口或声学频谱转为网络要求的批张量与回归目标。
import numpy as np
import torch

from pytorch_5.common.abstract.abstract_batch_processor import AbstractBatchProcessor
from pytorch_5.common.batcher.batch_primitives import TorchBatch


# 处理音频等定长或变长输入。
# 正式 STPNet 路线的负无穷标记由读者预先设置。
class SimpleBatchProcessor(AbstractBatchProcessor):
    """支持定长数据与变长音频频谱图 (C, T) / (1, C, T) 的批处理器。"""

    # 判断 CUDA 是否可用，只有在向 GPU 传输时才允许锁页和异步传输。
    def __init__(self, cuda_id, use_pin_memory, use_async):
        self.use_cuda = (cuda_id != -1) and torch.cuda.is_available()
        self.cuda_id = cuda_id if self.use_cuda else -1
        self.use_pin_memory = bool(use_pin_memory) and self.use_cuda
        self.use_async = bool(use_async) and self.use_cuda

    # 将频谱转换为 float32 并堆叠为批。
    # 未预先对齐的旧输入可兜底零补齐，最后移动到目标设备。
    def pre_processing(self, batch):
        raw_items = [sample.image for sample in batch.data_samples]
        labels = [[sample.valence, sample.arousal] for sample in batch.data_samples]

        items = [
            item.detach().cpu().numpy().astype(np.float32)
            if isinstance(item, torch.Tensor)
            else np.asarray(item, dtype=np.float32)
            for item in raw_items
        ]

        # 仅对同批内形状不一致的变长项执行补齐。
        # 正式读者传来的负无穷标记频谱已经齐长，会直接保留。
        # 若 batch 内时间维长度不一致，自动在最后一维右侧零填充对齐
        shapes = {item.shape for item in items}
        if len(shapes) > 1 and items[0].ndim in (2, 3):
            max_t = max(item.shape[-1] for item in items)
            padded = []
            for item in items:
                buf = np.zeros((*item.shape[:-1], max_t), dtype=np.float32)
                buf[..., : item.shape[-1]] = item
                padded.append(buf)
            items = padded

        torchBatch = TorchBatch(
            items,
            labels,
            use_pin_memory=self.use_pin_memory,
        )
        data = torchBatch.data.float()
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
        # 输入按窗口排列。
        # 深度大于 1 时重排成通道在前的五维张量并求窗口目标均值。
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