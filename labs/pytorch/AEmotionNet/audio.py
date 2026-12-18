"""OMG speech front end. All frame features derive from the same power spectrum."""
import os
from pathlib import Path
import numpy as np
from scipy.fft import rfft, irfft
import soundfile as sf
from av_parser import AVDBParser

SR, WIN, HOP, FFT = 16000, 640, 320, 1024
F = np.fft.rfftfreq(FFT, 1/SR)
edges = 700*np.expm1(np.linspace(np.log1p(50/700), np.log1p(7600/700), 42))
left = (F[:, None] - edges[:-2]) / np.diff(edges)[:-1]
right = (edges[2:] - F[:, None]) / np.diff(edges)[1:]
bank = np.maximum(0, np.minimum(left, right))
BANK = (bank/bank.sum(0)).astype('f')
WINDOW = np.hanning(WIN).astype('f')


def spectrum(path):
    wave, sr = sf.read(path, dtype='float32', always_2d=True)
    if not len(wave):
        raise ValueError(f'Empty recording: {path}')
    wave = wave.mean(1)
    if sr != SR:
        from scipy.signal import resample_poly
        wave = resample_poly(wave, SR, sr)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(wave, WIN//2), WIN)[::HOP]
    power = np.abs(rfft((frames-frames.mean(1,keepdims=True))*WINDOW, n=FFT))**2
    mel = 10*np.log10(power @ BANK + 1e-10)
    mel = np.maximum(mel - np.percentile(mel.max(1), 95), -75)
    # Normalised autocorrelation, from the inverse FFT of the power spectrum.
    ac = irfft(power, n=FFT)[:, :231]
    ac /= np.maximum(ac[:, :1], 1e-8)
    peaks = (ac[:,1:-1] > ac[:,:-2]) & (ac[:,1:-1] >= ac[:,2:])
    lags = np.where(peaks[:,39:228], ac[:,40:229], 0).argmax(1) + 40
    strength = np.maximum(ac[np.arange(len(ac)),lags], 0)
    voiced = strength > .30
    pitch = np.where(voiced, np.log2(SR/lags/160), 0)
    energy = 10*np.log10(power.sum(1) + 1e-8)
    energy = np.maximum(energy - np.percentile(energy,95), -60)
    tilt = 10*np.log10((power[:,64:].sum(1)+1e-8)/(power[:,:64].sum(1)+1e-8))
    return np.column_stack([mel, energy, tilt, strength, voiced, pitch]).astype('f')


def prepare(root, output):
    root = Path(root).resolve()
    if root.name.lower() != "omgemotionchallenge":
        raise ValueError('Expected the OMGEmotionChallenge directory')
    ids, targets, arrays = [], [], []
    for part, count in [('train',1954), ('valid',226)]:
        groups = AVDBParser(str(root/'frames'), root/f'{part}_data_with_landmarks.txt',
                            max_num_samples=1, load_landmarks=False).get_data()
        if len(groups) != count:
            raise ValueError(f'{part}: {len(groups)} clips. Expected {count}. Check the full dataset.')
        for i, group in enumerate(groups):
            if i % 250 == 0:
                print(part,i,len(groups),flush=True)
            key = Path(group.folder_rel_path).relative_to(root/'frames').as_posix()
            ids.append(key)
            targets.append((group.valence,group.arousal))
            arrays.append(spectrum(group.wav_rel_path))
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate clip ID')
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez(output, ids=ids, y=targets, lengths=list(map(len,arrays)), x=np.concatenate(arrays))
    print('Saved',output,flush=True)
