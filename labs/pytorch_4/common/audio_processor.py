# 兼容的音频处理器，负责读入波形、提取梅尔频谱及复原波形。
import numpy as np
import torch
import librosa

from librosa.filters import mel as librosa_mel_fn
from scipy.io import wavfile

from pytorch_4.common.audio_preprocessing import librosa_utils


# 把读音频、频谱转换和 WAV 保存封装成一组方法。
class LibrosaAudioProcessor:
    """Simple data processors."""

    # 保存采样率、整型幅值范围、STFT 参数，建立梅尔滤波器矩阵和伪逆。
    def __init__(
        self,
        type,
        sampling_rate,
        max_wave_value,
        sfft={"filter_length": 1024, "hop_length": 256, "win_length": 1024},
        mel=None,
    ):
        """Everything that we need to init."""
        self.type = type
        self.sampling_rate = sampling_rate
        self.max_wave_value = max_wave_value
        self.sfft = sfft

        assert not mel is None
        mel_fmax = None if mel["mel_fmax"] == "None" else mel["mel_fmax"]
        self.mel_basis = librosa_mel_fn(
            self.sampling_rate,
            sfft["filter_length"],
            mel["n_mel_channels"],
            mel["mel_fmin"],
            mel_fmax,
        )
        self.inv_mel_basis = np.linalg.pinv(self.mel_basis)
        self.num_channels = mel["n_mel_channels"]

    # 将 Tensor 移到 CPU 后转为数组，用逆梅尔与迭代相位重建近似波形。
    def spec2wave(self, spec):
        if type(spec) is torch.Tensor:
            spec = spec.data.cpu().numpy()
        wave = librosa_utils.inv_melspectrogram(spec, self.sfft, self.inv_mel_basis)
        return wave

    # 返回频谱特征的频带数，也就是梅尔矩阵的输出维度。
    def get_num_channels(self):
        return self.num_channels

    # 使用 librosa 载入录音，在指定采样率下返回波形。
    def load_wave(self, full_path):
        return librosa.load(full_path, self.sampling_rate)[0]

    # 从给定文件加载 NumPy 频谱数据。
    def load_spec(self, spec):
        return np.load(spec)

    # 将振幅缩放后保存为采样率匹配的整型 WAV。
    def save_wave(self, path, wave):
        wavfile.write(path, self.sampling_rate, self.to_int(wave))

    # 根据最大绝对振幅缩放数组并转 int16。
    # 很小的幅值用下界防止除零。
    def to_int(self, wave):
        wave *= self.max_wave_value / max(0.01, np.max(np.abs(wave)))
        return wave.astype(np.int16)

    # 用梅尔变换生成归一化频谱，返回浮点 Torch 张量，最后一维为时间。
    def get_spec(self, wave):
        """Get spectrogram of loaded audio."""
        mel = librosa_utils.melspectrogram(wave, self.sfft, self.mel_basis)
        return torch.FloatTensor(mel)

    # 一次完成加载、重采样和梅尔特征提取，供批处理器按 WAV 路径调用。
    def process(self, wav_path):
        """Returns processed data."""
        wave = self.load_wave(wav_path)
        return self.get_spec(wave)
