# 定义数据清单、分组样本与批张量之间的基础数据结构。
import numpy as np
import torch


# 将多个 `[梅尔频带, 帧数]` 数组右侧补齐为 `[批大小, 梅尔频带, 最大帧数+1]`。
# 补入负无穷，最长录音也有终止标记。
def pad_spectrograms(spectrograms):
    """Right-pad audio with a marker that cannot be a real Mel value."""
    width = 1 + max(spec.shape[-1] for spec in spectrograms)
    batch = np.full(
        (len(spectrograms), spectrograms[0].shape[0], width),
        -np.inf,
        dtype=np.float32,
    )
    for index, spec in enumerate(spectrograms):
        batch[index, :, :spec.shape[-1]] = spec
    return batch


# 一条帧级标注，含图像、录音路径、离散情绪、连续目标和可选关键点。
class DataSample:
    # 保存标注与路径。
    # 像素或频谱由磁盘读取者延迟载入，片段 ID 由解析或分组阶段设置。
    def __init__(
        self,
        img_rel_path=None,
        wav_rel_path=None,
        labels=None,
        valence=None,
        arousal=None,
        landmarks=None,
    ):
        self.img_rel_path = img_rel_path
        self.wav_rel_path = wav_rel_path
        self.labels = labels
        self.valence = valence
        self.arousal = arousal
        self.landmarks = landmarks
        self.image = None
        self.text_labels = ""
        self.flag = False
        self.idx = -1


# 表示共用片段属性和编号的一组帧，供多帧采样或按片段聚合。
class DataGroup:
    # 记录片段目录、WAV、类别和帧列表，将所有帧的 idx 设为同一片段编号。
    def __init__(
        self,
        folder_rel_path=None,
        wav_rel_path=None,
        data_samples=None,
        labels=None,
        idx=-1,
    ):
        self.folder_rel_path = folder_rel_path
        self.wav_rel_path = wav_rel_path
        self.data_samples = data_samples
        self.labels = labels
        self.valence = 0
        self.arousal = 0
        self.text_labels = ""
        self.variables = {}
        self.idx = idx
        for sample in data_samples:
            sample.idx = idx


# 将同形状输入和标签封装为批张量。
class TorchBatch:
    # 在样本轴堆叠输入，标签转 float32。
    # 按需锁页以配合 GPU 异步传输。
    def __init__(self, images, labels, use_pin_memory=False):
        self.data = torch.from_numpy(np.stack(images))
        self.labels = torch.from_numpy(np.stack(labels).astype(np.float32))
        if use_pin_memory:
            self.data = self.data.pin_memory()
            self.labels = self.labels.pin_memory()


# 采样器和后台进程间传递的样本列表包装，不要求样本已经载入为张量。
class Batch:
    # 保存本批 DataSample 的顺序，后续窗口分组依赖这个顺序。
    def __init__(self, data_samples):
        self.data_samples = data_samples
