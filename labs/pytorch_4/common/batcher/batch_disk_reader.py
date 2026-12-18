# 在后台读取数据与做图像或音频预处理，把结果或错误送回主进程。
import random
from queue import Empty

import numpy as np

from pytorch_4.common.abstract.abstract_process_worker import AbstractProcessWorker
from pytorch_4.common.batcher.batch_primitives import Batch


# 消费输入批队列中的路径与标注，把图像像素或音频频谱填入这些样本对象。
class BatchDiskReader(AbstractProcessWorker):
    # 保存两个队列和预处理器，为新进程分配自身的随机种子。
    def __init__(self, in_queue, out_queue, image_processor, audio_processor):
        super().__init__()
        self.in_queue = in_queue
        self.out_queue = out_queue
        self.image_processor = image_processor
        self.audio_processor = audio_processor
        self.seed = random.randrange(2 ** 32)

    # 在子进程内初始化随机数生成器，之后执行基类的工作循环。
    def run(self):
        random.seed(self.seed)
        np.random.seed(self.seed)
        super().run()

    # 获取一批元数据，读取媒体并完成预处理。
    # 启用组内一致增强时每个片段共享增强参数。
    # 无论成功或失败都确认消费了任务。
    def do_work_once(self):
        try:
            input_batch = self.in_queue.get(timeout=1)
        except Empty:
            return

        try:
            # 当前批内用片段 ID 键控增强参数，保证同一片段的各帧对齐。
            augmentations = {}
            for sample in input_batch.data_samples:
                if self.image_processor is not None:
                    if getattr(self.image_processor, "consistent_group_augmentation", False):
                        if sample.idx not in augmentations:
                            augmentations[sample.idx] = self.image_processor.sample_augmentation()
                        sample.image = self.image_processor.process(
                            sample.img_rel_path, augmentation=augmentations[sample.idx],
                        )
                    else:
                        sample.image = self.image_processor.process(sample.img_rel_path)
                    if sample.image is None:
                        raise ValueError(f"Could not read image: {sample.img_rel_path}")

                if self.audio_processor is not None:
                    spec = self.audio_processor.process(sample.wav_rel_path)
                    if spec is None:
                        raise ValueError(f"Could not read audio: {sample.wav_rel_path}")
                    sample.image = spec.numpy().astype(np.float32, copy=False)

            # 此版本的音频载入使用零补齐，宽度比最长频谱多一列，便于传统掩码识别。
            if self.audio_processor is not None:
                max_length = 1 + max(sample.image.shape[-1] for sample in input_batch.data_samples)
                for sample in input_batch.data_samples:
                    sample.image = np.pad(
                        sample.image, ((0, 0), (0, max_length - sample.image.shape[-1]))
                    )
            self.out_queue.put(input_batch)
        # 将后台异常放入带 error 字段的空批。
        # 主进程等待结果时可以报出原始读取错误。
        except Exception as exc:
            failed = Batch([])
            failed.error = str(exc)
            self.out_queue.put(failed)
        finally:
            self.in_queue.task_done()
