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



