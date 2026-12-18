# 实验六的梅尔频谱输入处理器，支持按文件版本和频谱配置缓存计算结果。
import hashlib
import json
import os
from pathlib import Path

import librosa
import numpy as np
import torch
from librosa.filters import mel as librosa_mel_fn
from scipy.io import wavfile

from pytorch_5.common.audio_preprocessing import librosa_utils


# 把读音频、频谱转换和 WAV 保存封装成一组方法。
class LibrosaAudioProcessor:
    """Audio processor for extracting Mel spectrograms."""

    # 构建梅尔滤波器组并记录缓存版本参数。
    # 逆变换矩阵在确实需要重建波形时才计算。
    def __init__(
        self,
        type,
        sampling_rate,
        max_wave_value,
        sfft={"filter_length": 1024, "hop_length": 256, "win_length": 1024},
        mel=None,
        cache_dir=None,
    ):
        self.type = type
        self.sampling_rate = sampling_rate
        self.max_wave_value = max_wave_value
        self.sfft = sfft

        assert mel is not None
        mel_fmax = None if mel["mel_fmax"] in ("None", None) else mel["mel_fmax"]
        self.mel_basis = librosa_mel_fn(
            sr=self.sampling_rate,
            n_fft=sfft["filter_length"],
            n_mels=mel["n_mel_channels"],
            fmin=mel["mel_fmin"],
            fmax=mel_fmax,
        )
        self.inv_mel_basis = None
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.cache_version = json.dumps([1, type, sampling_rate, sfft, mel], sort_keys=True)
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.num_channels = mel["n_mel_channels"]

    # 将 Tensor 移到 CPU 后转为数组，用逆梅尔与迭代相位重建近似波形。
    def spec2wave(self, spec):
        if isinstance(spec, torch.Tensor):
            spec = spec.data.cpu().numpy()
        if self.inv_mel_basis is None:
            self.inv_mel_basis = np.linalg.pinv(self.mel_basis)
        wave = librosa_utils.inv_melspectrogram(spec, self.sfft, self.inv_mel_basis)
        return wave

    # 返回频谱特征的频带数，也就是梅尔矩阵的输出维度。
    def get_num_channels(self):
        return self.num_channels

    # 使用 librosa 载入录音，在指定采样率下返回波形。
    def load_wave(self, full_path):
        return librosa.load(full_path, sr=self.sampling_rate)[0]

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
        """Get Mel spectrogram of loaded audio, shape: (n_mels, T)."""
        mel = librosa_utils.melspectrogram(wave, self.sfft, self.mel_basis)
        return torch.FloatTensor(mel)

    # 无缓存时直接计算频谱。
    # 启用缓存时以录音路径、大小、修改时间和频谱配置计算缓存键，命中则读取数组。
    def process(self, wav_path):
        """Returns processed spectrogram tensor."""
        if self.cache_dir is None:
            return self.get_spec(self.load_wave(wav_path))
        wav_path = Path(wav_path)
        stat = wav_path.stat()
        identity = json.dumps([str(wav_path.resolve()), stat.st_size, stat.st_mtime_ns,
                               self.cache_version])
        cache = self.cache_dir / (hashlib.sha256(identity.encode("utf-8")).hexdigest() + ".npy")
        if cache.is_file():
            return torch.from_numpy(np.load(cache, allow_pickle=False))
        spectrum = self.get_spec(self.load_wave(wav_path))
        # 临时文件名带进程 ID，写完再替换目标缓存，减少并发写入让读者遇到半写数组的可能。
        temporary = cache.with_suffix(f".{os.getpid()}.npy")
        np.save(temporary, spectrum.numpy(), allow_pickle=False)
        temporary.replace(cache)
        return spectrum