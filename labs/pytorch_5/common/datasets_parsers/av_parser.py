# 读取课程标注清单，重建数据集、片段和帧之间的关系，同时解析 WAV 路径、类别、连续标签和可选人脸关键点。
from pathlib import Path

import cv2
import numpy as np

from tqdm import tqdm

# local
from pytorch_5.common.abstract.abstract_dataset_parser import AbstractDatasetParser
from pytorch_5.common.batcher.batch_primitives import DataGroup, DataSample


# 将按帧存储的标注转换为帧列表或按片段分组的记录，供实验一至六的输入流程使用。
class AVDBParser(AbstractDatasetParser):
    # 保存采样上限、是否展平、是否读取像素和关键点等选项，然后立即解析清单。
    def __init__(
        self,
        dataset_root,
        file_list,
        max_num_clips=0,
        max_num_samples=0,
        ungroup=False,
        load_image=False,
        normalize=False,
        load_landmarks=True,
    ):
        """Suppose face dataset stored as:

        :param dataset_root: root folder for dataset

        """
        super(AbstractDatasetParser, self).__init__()

        self.dataset_root = dataset_root
        self.file_list = file_list
        self.max_num_clips = max_num_clips
        self.max_num_samples = max_num_samples
        self.ungroup = ungroup
        self.load_image = load_image
        self.normalize = normalize
        self.load_landmarks = load_landmarks

        self.dataset_size = 0
        self.train_label_names = "file_name cls_id"

        # reserve memory for data
        self.data = []
        self.class_num = 0

        self.read_data_samples()

    # 返回已解析的样本对象列表，内容由 ungroup 决定是帧还是片段组。
    def get_data(self):
        return self.data

    # 返回创建解析器时指定的媒体根目录，便于解析相对路径。
    def get_dataset_root(self):
        return self.dataset_root

    # 返回扫描到的标注行计数，用于了解原始帧数。
    # 实际使用数可能因过滤或采样减少。
    def get_dataset_size(self):
        return self.dataset_size

    # 返回供旧接口使用的标签字段描述。
    def get_labels_names(self):
        return self.train_label_names

    # 返回解析过程中遇到的最大标签编码。
    # 具体类别数要结合数据集的编码起点。
    def get_class_num(self):
        return self.class_num

    # 流式读取标注并验证字段、路径与目标范围。
    # 按目录切分片段并按真实帧序排序，统一效价和唤醒度的顺序。
    def read_data_samples(self):
        root = Path(self.dataset_root)
        dataset = {part.lower() for part in root.parts}
        ryerson = "ryerson" in dataset
        omg = "omgemotionchallenge" in dataset
        ravdess_labels = ("neutral", "calm", "happy", "sad", "angry", "fearful",
                          "disgust", "surprised")
        omg_labels = ("anger", "disgust", "fear", "happy", "neutral", "sad", "surprise")

        # 从文件名解析尾部数字帧号，按数字而不是字符串排序，避免第 10 帧排到第 2 帧之前。
        def frame_order(entry):
            name = Path(entry[0]).stem
            prefix, sep, suffix = name.rpartition("_")
            frame = suffix if sep else name
            return (prefix, int(frame), name) if frame.isdecimal() else (name, -1, name)

        # 按指定数量取帧并建立 DataSample 或 DataGroup。
        # 片段级真值用完整清单内的标签和连续值聚合。
        def add_clip(clip):
            if not clip:
                return
            if self.max_num_samples != 1:
                clip.sort(key=frame_order)
            labels = [entry[1] for entry in clip]
            targets = [entry[2:4] for entry in clip]
            samples = []
            selected = clip
            # 只需要定位整段音频时取首帧。
            # 限制为多帧时使用等距索引覆盖整个时间范围。
            if self.max_num_samples == 1:
                selected = clip[:1]
            elif 1 < self.max_num_samples < len(clip):
                indices = np.linspace(0, len(clip) - 1, self.max_num_samples, dtype=int)
                selected = [clip[index] for index in indices]
            for relative, label, valence, arousal, fields in selected:
                image = root / relative
                wave = None
                emotion = ""
                # RAVDESS 的视频和音频分别存放，文件名的模态前缀从 01 改为 03。
                # OMG 使用同名片段路径定位 wave 目录。
                if ryerson:
                    emotion = ravdess_labels[label - 1]
                    if root.name.lower() == "video":
                        audio_name = image.parent.stem
                        if audio_name.startswith("01-"):
                            audio_name = "03-" + audio_name[3:]
                        wave = root.parent / "Audio" / Path(relative).parent.parent / (audio_name + ".wav")
                elif omg:
                    emotion = omg_labels[label]
                    wave = Path(str(root.parent / "wave" / Path(relative).parent) + ".wav")
                points = np.asarray(fields, dtype=np.float32).reshape(68, 2) if self.load_landmarks else None
                sample = DataSample(
                    img_rel_path=str(image), wav_rel_path=str(wave) if wave else None,
                    labels=label, valence=valence, arousal=arousal, landmarks=points,
                )
                sample.idx = str(Path(relative).parent)
                sample.text_labels = emotion
                if self.load_image:
                    sample.image = cv2.imread(str(image))
                samples.append(sample)
            if self.ungroup:
                self.data.extend(samples)
                return
            group = DataGroup(
                folder_rel_path=str(Path(samples[0].img_rel_path).parent),
                wav_rel_path=samples[0].wav_rel_path, data_samples=samples, idx=len(self.data),
            )
            # 帧标签的中位数形成离散片段标签，连续目标取全段各标注的平均，独立于选帧数量。
            group.labels = int(np.median(labels))
            group.valence, group.arousal = np.mean(targets, axis=0)
            group.text_labels = samples[0].text_labels
            if self.max_num_samples == 1:
                samples[0].valence, samples[0].arousal = group.valence, group.arousal
            self.data.append(group)

        clip = []
        current = None
        finished = set()
        with open(self.file_list, encoding="utf-8-sig") as markup:
            for line_number, line in enumerate(tqdm(markup, desc="Reading annotation", unit="frames"), 1):
                fields = line.split()
                if not fields:
                    continue
                # 标注行应有 139 或 140 项。
                # 末尾 136 项为 68 对坐标，额外项可表示离散类别。
                if len(fields) not in (139, 140):
                    raise ValueError(f"{self.file_list}:{line_number}: expected 139 or 140 fields, got {len(fields)}")
                path = fields[0].replace("\\", "/")
                relative = Path(path)
                if relative.is_absolute() or relative.drive or ".." in relative.parts:
                    raise ValueError(f"{self.file_list}:{line_number}: invalid relative path {path}")
                # OMG 原始连续目标字段顺序是唤醒度、效价，此处翻转为内部标准顺序。
                # RAVDESS 分类过滤标签 1 的中性类。
                valence, arousal = float(fields[1]), float(fields[2])
                if omg:
                    arousal, valence = valence, arousal
                label = int(fields[3]) if len(fields) == 140 else int((valence + 10) * (arousal + 10))
                self.dataset_size += 1
                if ryerson and label == 1:
                    continue
                # 拒绝非有限目标及超出数据集编码的类别。
                # 片段分组以相对路径的父目录为边界。
                if ((ryerson and not 1 <= label <= 8) or (omg and not 0 <= label <= 6)
                        or not np.isfinite(valence) or not np.isfinite(arousal)):
                    raise ValueError(f"{self.file_list}:{line_number}: invalid emotion annotations")
                parent = relative.parent
                if current is not None and parent != current:
                    add_clip(clip)
                    finished.add(current)
                    if self.max_num_clips and len(finished) >= self.max_num_clips:
                        clip = []
                        break
                    clip = []
                    # 同一片段再次出现在已经结束的组之后通常表示清单无序，会导致统计边界错误，因此单独报错。
                    if parent in finished:
                        raise ValueError(f"{self.file_list}:{line_number}: non-contiguous clip {parent}")
                current = parent
                self.class_num = max(self.class_num, label)
                clip.append((relative, label, valence, arousal,
                             fields[-136:] if self.load_landmarks else None))
        add_clip(clip)

        # 只有调用方启用归一化时，才按各列绝对值最大值缩放，分母为零则使用 1。
        if self.normalize and self.data:
            samples = self.data if self.ungroup else [
                sample for group in self.data for sample in group.data_samples
            ]
            valence_scale = max(abs(sample.valence) for sample in samples) or 1.0
            arousal_scale = max(abs(sample.arousal) for sample in samples) or 1.0
            for item in self.data if self.ungroup else self.data + samples:
                item.valence /= valence_scale
                item.arousal /= arousal_scale
