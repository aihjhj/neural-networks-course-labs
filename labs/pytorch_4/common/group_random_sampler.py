# 管理数据划分遍历顺序。
# 在选择片段后，按随机抽样或固定步长生成指定长度和数量的窗口。
import sys
import logging
import itertools

from random import shuffle

import numpy as np
import torch
import torch.nn.functional as F

from pytorch_4.common.abstract.abstract_data_sampler import AbstractDataSampler
from pytorch_4.common.batcher.batch_primitives import Batch, DataGroup, DataSample

logger = logging.getLogger("root")


# 将训练或评估列表变成可预取的 Batch，同时保存访问位置、轮转窗口和单轮结束标记。
class GroupRandomSampler(AbstractDataSampler):
    """Random batch sampler for datasets like celeba attributes.

    Returns batches randomly.

    """

    # 保存片段列表、窗口深度、步长及打乱选项。
    # 分别统计片段采样单元数和实际帧数。
    def __init__(
        self,
        data,
        num_sample_per_classes=4,
        samples_is_randomize=True,
        step_size_for_samples=0,
        is_shuffle=True,
        windows_per_clip=1,
        rotate_windows=True,
    ):
        super(AbstractDataSampler, self).__init__()
        # initial random shuffling of the dataset
        self.data = data
        self.num_sample_per_classes = num_sample_per_classes
        self.samples_is_randomize = samples_is_randomize
        self.step_size_for_samples = step_size_for_samples
        self.is_shuffle = is_shuffle
        self.rotate_windows = rotate_windows
        if not data:
            raise ValueError("The split contains no samples")
        self.windows_per_clip = max(1, int(windows_per_clip))

        if self.is_shuffle:
            shuffle(self.data)
        self.current_idx = 0
        self.is_last_batch = False
        self.visit_counts = {}

        # final preparing of the data
        self.dataset_size = len(self.data)
        self.samples_count = 0
        if type(self.data[0]) is DataGroup:
            for clip in self.data:
                self.samples_count += len(clip.data_samples)
        else:
            self.samples_count += len(self.data)

    # 为一个片段选择窗口帧索引。
    # 随机模式按样本是否充足决定是否需要放回补足，固定模式按起点和步长并在越界时重复末帧。
    def gen_samples_id(
        self,
        data_samples,
        num_sample_per_classes,
        samples_is_randomize=True,
        step_size_for_samples=1,
        visit_index=0,
    ):
        num_samples = len(data_samples)
        if num_samples == 0 or num_sample_per_classes <= 0:
            return []

        if samples_is_randomize:
            if num_samples >= num_sample_per_classes:
                samples_id = np.random.choice(
                    num_samples, num_sample_per_classes, replace=False
                )
            else:
                samples_id = [i for i in range(num_samples)]
                samples_id = list(
                    itertools.chain(
                        samples_id,
                        np.random.choice(
                            num_samples, num_sample_per_classes - num_samples
                        ),
                    )
                )
        else:
            # 深度 D 和步长 s 规定窗口跨度为 `1 + (D-1)*s`。
            # 从合法区间给出起点，片段过短时末帧可被重复。
            step = step_size_for_samples if step_size_for_samples > 0 else 1
            span = 1 + (num_sample_per_classes - 1) * step
            last_start = max(0, num_samples - span)
            begin_idx = visit_index % (last_start + 1)
            samples_id = [
                min(begin_idx + step * i, num_samples - 1)
                for i in range(num_sample_per_classes)
            ]
        samples_id.sort()
        return samples_id

    # 平铺输入时直接返回帧列表。
    # 对于片段组，遍历每段的窗口起点，为每个窗口追加按时间排序的帧。
    def gen_samples(self, data_list):
        if type(self.data[0]) is DataSample:
            return data_list

        batch_data = []
        for data in data_list:
            visit_key = id(data)
            visit_index = self.visit_counts.get(visit_key, 0)
            last_start = max(
                0, len(data.data_samples) - 1
                - (self.num_sample_per_classes - 1) * max(1, self.step_size_for_samples)
            )
            # 轮转方式由同一片段累计访问次数决定下一次起点。
            # 固定方式在合法起点区间均匀布置窗口，适合复评。
            if self.rotate_windows:
                starts = range(visit_index, visit_index + self.windows_per_clip)
            else:
                starts = np.linspace(0, last_start, num=self.windows_per_clip, dtype=int)
            for start in starts:
                samples_id = self.gen_samples_id(
                    data.data_samples,
                    self.num_sample_per_classes,
                    self.samples_is_randomize,
                    self.step_size_for_samples,
                    start,
                )
                for sample_id in samples_id:
                    batch_data.append(data.data_samples[sample_id])
            if self.rotate_windows:
                self.visit_counts[visit_key] = visit_index + self.windows_per_clip

        return batch_data

    # 获取下一批数据单元并更新游标。
    # 单轮模式在末批之后返回 None，连续模式到末尾重新开始。
    def sampling(self, batch_size, external_info=None):
        if self.is_last_batch:
            # got last batch. Reset state and return None batch
            self.is_last_batch = False
            return None

        if self.current_idx >= self.dataset_size:
            if self.is_shuffle:
                shuffle(self.data)
            self.current_idx = 0

        # `min` 保留最后一个未满批，随后通过单轮结束标记通知验证循环停止。
        end_idx = min(self.current_idx + batch_size, self.dataset_size)
        data_list = self.data[self.current_idx : end_idx]
        self.current_idx = end_idx
        if self.is_shuffle:
            shuffle(data_list)

        last_single_epoch_batch = (
            hasattr(external_info, "single_epoch") and external_info.single_epoch
        )
        if last_single_epoch_batch and self.current_idx >= self.dataset_size:
            self.is_last_batch = True

        return Batch(self.gen_samples(data_list))

    # 清空同一片段的访问次数并复位采样游标，用于重启确定性窗口覆盖。
    def reset_coverage(self):
        """Restart deterministic multi-window coverage from the first window."""
        self.visit_counts = {}
        self.current_idx = 0
        self.is_last_batch = False

    # 兼容历史分类采样接口，比较分数最大类别与真值并打印准确率，返回 False 表示没有修改采样队列。
    def update(self, labels, logits, step, summary_writer):
        softmax = F.softmax((logits - torch.max(logits)).mul(10.0), dim=1)
        values, indices = torch.max(softmax, 1)
        values, indices = values.data, indices.data

        TP = []
        for i, label in enumerate(labels):
            s_id = int(label)
            if indices[i] == s_id:
                TP.append(s_id)

        sys.stdout.write("\rACC={:0.3f}%\t".format(len(TP) / len(labels) * 100.0))
        sys.stdout.flush()

        return False

    # 返回批大小计量的采样单元数，分组数据按片段数，平铺数据按帧数。
    def get_dataset_size(self):
        return self.dataset_size

    # 返回当前划分的原始样本总数，分组时将各片段帧数相加。
    def get_samples_count(self):
        return self.samples_count
