"""Audio preprocessing, Log-Mel Spectrogram extraction, and noise/SpecAugment augmentation."""

from pathlib import Path
from typing import List, Optional, Tuple

import librosa
import numpy as np
from scipy.signal import butter, sosfilt

from src.config import (
    DB_MAX,
    DB_MIN,
    EVAL_HOP_SEC,
    FMAX,
    FMIN,
    HIGHPASS_CUTOFF_HZ,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
    TARGET_FRAMES,
    TRAIN_HOP_SEC,
    WINDOW_SAMPLES,
)


def highpass_filter(audio: np.ndarray, sr: int = SAMPLE_RATE, cutoff_hz: float = HIGHPASS_CUTOFF_HZ) -> np.ndarray:
    """Remove DC offset and sub-100 Hz wind/handling rumble."""
    audio = audio - np.mean(audio)
    sos = butter(4, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return sosfilt(sos, audio).astype(np.float32)


def load_and_clean_audio(path: Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load a .wav file as mono float32 at target_sr and apply high-pass filtering."""
    audio, _ = librosa.load(str(path), sr=target_sr, mono=True)
    if len(audio) == 0:
        return np.zeros(WINDOW_SAMPLES, dtype=np.float32)
    return highpass_filter(audio, sr=target_sr)


def slice_audio_windows(
    audio: np.ndarray,
    window_samples: int = WINDOW_SAMPLES,
    hop_samples: Optional[int] = None,
) -> List[np.ndarray]:
    """Slice 1D audio into fixed-length windows, zero-padding if shorter than one window."""
    if hop_samples is None:
        hop_samples = window_samples

    if len(audio) < window_samples:
        padded = np.zeros(window_samples, dtype=np.float32)
        padded[: len(audio)] = audio
        return [padded]

    windows = []
    for start in range(0, len(audio) - window_samples + 1, hop_samples):
        windows.append(audio[start : start + window_samples])

    if not windows:
        windows.append(audio[:window_samples])
    return windows


def audio_to_log_mel(window: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Convert a 1.0 s audio window into a normalized (40, 32, 1) Log-Mel Spectrogram in [0, 1]."""
    mel = librosa.feature.melspectrogram(
        y=window,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        power=2.0,
    )
    # Fixed reference (1.0) preserves absolute energy differences between silence and pest clicks
    mel_db = librosa.power_to_db(mel, ref=1.0, top_db=None)
    mel_clipped = np.clip(mel_db, DB_MIN, DB_MAX)
    mel_norm = (mel_clipped - DB_MIN) / (DB_MAX - DB_MIN)

    # Ensure exact (N_MELS, TARGET_FRAMES) shape
    if mel_norm.shape[1] < TARGET_FRAMES:
        pad_width = TARGET_FRAMES - mel_norm.shape[1]
        mel_norm = np.pad(mel_norm, ((0, 0), (0, pad_width)), mode="constant")
    elif mel_norm.shape[1] > TARGET_FRAMES:
        mel_norm = mel_norm[:, :TARGET_FRAMES]

    return mel_norm[..., np.newaxis].astype(np.float32)


def mix_with_noise(signal: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Mix signal with background noise at a specified Signal-to-Noise Ratio (dB)."""
    sig_power = np.mean(signal ** 2) + 1e-10
    noise_power = np.mean(noise ** 2) + 1e-10
    target_noise_power = sig_power / (10 ** (snr_db / 10.0))
    scale = np.sqrt(target_noise_power / noise_power)
    mixed = signal + scale * noise
    peak = np.max(np.abs(mixed))
    if peak > 1.0:
        mixed = mixed / peak
    return mixed.astype(np.float32)


def spec_augment(spec: np.ndarray, max_freq_mask: int = 6, max_time_mask: int = 4, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Apply lightweight SpecAugment (frequency & time masking) on a (40, 32, 1) spectrogram."""
    if rng is None:
        rng = np.random.default_rng()
    aug = spec.copy()
    n_mels, n_frames, _ = aug.shape

    f = int(rng.integers(0, max_freq_mask + 1))
    if f > 0:
        f0 = int(rng.integers(0, max(1, n_mels - f)))
        aug[f0 : f0 + f, :, :] = 0.0

    t = int(rng.integers(0, max_time_mask + 1))
    if t > 0:
        t0 = int(rng.integers(0, max(1, n_frames - t)))
        aug[:, t0 : t0 + t, :] = 0.0

    return aug


def build_feature_arrays(
    file_label_pairs: List[Tuple[Path, int]],
    is_train: bool = False,
    augment_factor: int = 1,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load audio files, slice into windows, and extract (N, 40, 32, 1) Log-Mel features."""
    rng = np.random.default_rng(seed)
    hop_samples = int(SAMPLE_RATE * (TRAIN_HOP_SEC if is_train else EVAL_HOP_SEC))

    X_list, y_list = [], []
    for wav_path, label in file_label_pairs:
        audio = load_and_clean_audio(wav_path)
        windows = slice_audio_windows(audio, WINDOW_SAMPLES, hop_samples)
        for w in windows:
            spec = audio_to_log_mel(w)
            X_list.append(spec)
            y_list.append(label)

            if is_train and augment_factor > 0:
                for _ in range(augment_factor):
                    shift = int(rng.integers(-SAMPLE_RATE // 10, SAMPLE_RATE // 10))
                    w_aug = np.roll(w, shift)
                    if rng.random() < 0.7:
                        white_noise = rng.normal(0, 1, len(w_aug)).astype(np.float32)
                        snr = float(rng.uniform(5.0, 20.0))
                        w_aug = mix_with_noise(w_aug, white_noise, snr)
                    spec_aug = spec_augment(audio_to_log_mel(w_aug), rng=rng)
                    X_list.append(spec_aug)
                    y_list.append(label)

    return np.asarray(X_list, dtype=np.float32), np.asarray(y_list, dtype=np.int32)
