# 波形与时频特征的低层工具，包括短时傅里叶变换、梅尔频带投影、幅值缩放和近似重建。
import numpy as np
import librosa
import librosa.filters

from scipy import signal
from scipy.io import wavfile


# 读 WAV 并按指定采样率重采样，仅返回波形数组。
def load_wav(path, sr):
    return librosa.core.load(path, sr=sr)[0]


# 将浮点波形按最大幅度缩放为 int16，再用指定采样率写入 WAV 文件。
def save_wav(wav, path, sr):
    wav *= 32767 / max(0.01, np.max(np.abs(wav)))
    wavfile.write(path, sr, wav.astype(np.int16))


# 先做预加重再计算 STFT，用线性幅值的分贝值减参考电平并归一化。
def spectrogram(y, pstft, ref_level_db=20):
    D = _stft(_preemphasis(y), pstft)
    S = _amp_to_db(np.abs(D)) - ref_level_db
    return _normalize(S)


# 从归一化线性频谱恢复分贝与幅值，迭代估计相位后抵消预加重，得到近似时间波形。
def inv_spectrogram(spectrogram, pstft, ref_level_db=20, power=1.5):
    S = _db_to_amp(_denormalize(spectrogram) + ref_level_db)  # Convert back to linear
    return _inv_preemphasis(_griffin_lim(S**power, pstft))  # Reconstruct phase


# 计算预加重波形的 STFT 幅度，通过梅尔滤波器投影到较少频带，再做分贝缩放和归一化。
def melspectrogram(y, pstft, mel_basis):
    D = _stft(_preemphasis(y), pstft)
    S = _amp_to_db(_linear_to_mel(np.abs(D), mel_basis))
    return _normalize(S)


# 反归一化并还原幅度，以梅尔基的伪逆近似恢复线性频谱，迭代补充缺失的相位。
def inv_melspectrogram(melspectrogram, pstft, inv_mel_basis):
    S = _mel_to_linear(
        _db_to_amp(_denormalize(melspectrogram)), inv_mel_basis
    )  # Convert back to linear
    return _inv_preemphasis(_griffin_lim(S**1.5, pstft))  # Reconstruct phase


# Based on https://github.com/librosa/librosa/issues/434
# 从随机相位开始，交替执行 STFT 和逆 STFT，固定幅度并反复估计相位。
def _griffin_lim(S, pstft, griffin_lim_iters=100):
    angles = np.exp(2j * np.pi * np.random.rand(*S.shape))
    S_complex = np.abs(S).astype(np.complex)
    for i in range(griffin_lim_iters):
        if i > 0:
            angles = np.exp(1j * np.angle(_stft(y, pstft)))
        y = _istft(S_complex * angles, pstft)
    return y


# 按 FFT 点数、窗长与相邻窗步长将时域数组转换为复数频谱。
def _stft(y, pstft):
    return librosa.stft(
        y=y,
        n_fft=pstft["filter_length"],
        hop_length=pstft["hop_length"],
        win_length=pstft["win_length"],
    )


# 使用对应窗长和步长将复数频谱重建成时域信号。
def _istft(y, pstft):
    return librosa.istft(
        y, hop_length=pstft["hop_length"], win_length=pstft["win_length"]
    )


# Conversions:


# 通过梅尔滤波器矩阵将每帧线性频率幅度映射到梅尔频带。
def _linear_to_mel(spectrogram, mel_basis):
    return np.dot(mel_basis, spectrogram)


# 用伪逆矩阵近似反投影，并对很小或负幅值设置正数下界。
def _mel_to_linear(mel_spectrogram, inv_mel_basis):
    return np.maximum(1e-10, np.dot(inv_mel_basis, mel_spectrogram))


# 对幅度取 `20*log10`，下界防止 `log(0)`。
def _amp_to_db(x):
    return 20 * np.log10(np.maximum(1e-5, x))


# 将分贝换回线性幅值，是分贝变换的逆操作。
def _db_to_amp(x):
    return np.power(10.0, x * 0.05)


# 用一阶差分滤波提高高频相对幅度，减轻自然语音频谱低频占优。
def _preemphasis(x, preemphasis=0.97):
    return signal.lfilter([1, -preemphasis], [1], x)


# 用对应递归滤波反转预加重，恢复近似原始的频谱倾斜。
def _inv_preemphasis(x, preemphasis=0.97):
    return signal.lfilter([1], [1, -preemphasis], x)


# 将 `min_level_db` 到 0 dB 线性映射至指定对称区间，超出范围时裁剪。
def _normalize(S, max_abs_value=4, min_level_db=-100):
    return np.clip(
        (2 * max_abs_value) * ((S - min_level_db) / (-min_level_db)) - max_abs_value,
        -max_abs_value,
        max_abs_value,
    )


# 把对称区间中的归一化值还原到近似原分贝范围。
def _denormalize(D, max_abs_value=4, min_level_db=-100):
    return (
        (np.clip(D, -max_abs_value, max_abs_value) + max_abs_value)
        * -min_level_db
        / (2 * max_abs_value)
    ) + min_level_db


# 将毫秒表示的窗移换算成给定采样率下的采样点数。
def get_hop_size(sample_rate, frame_shift_ms=12.5):
    assert frame_shift_ms is not None
    hop_length = int(frame_shift_ms / 1000 * sample_rate)
    return hop_length
