"""Decode audio and produce log-Mel features for the baseline CNN."""

from math import gcd
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


SAMPLE_RATE = 16_000
N_MELS = 64
N_FFT = 400
HOP_LENGTH = 160
DB_FLOOR = -100.0


def load_mono_16khz(path: Path) -> tuple[np.ndarray, int]:
    """Return a finite mono waveform at 16 kHz and the original sample rate."""
    audio, source_rate = sf.read(path, dtype="float32", always_2d=True)
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError(f"Empty or nonfinite audio: {path}")

    mono = audio.mean(axis=1)
    if source_rate != SAMPLE_RATE:
        divisor = gcd(source_rate, SAMPLE_RATE)
        mono = resample_poly(mono, SAMPLE_RATE // divisor, source_rate // divisor)
    return mono, source_rate


def log_mel(waveform: np.ndarray) -> np.ndarray:
    """Use a 25 ms Hann window, 10 ms hop and log power in dB."""
    mel = librosa.feature.melspectrogram(
        y=waveform,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0,
    )
    return librosa.power_to_db(mel, amin=10 ** (DB_FLOOR / 10), top_db=None)


def pad_log_mels(spectrograms: list[np.ndarray], *, frames: int | None = None) -> np.ndarray:
    """Pad in time at the dB floor and return float32 in NCHW order."""
    longest = max(mel.shape[1] for mel in spectrograms)
    if frames is None:
        frames = longest
    if frames < longest:
        raise ValueError(f"Padding length {frames} is shorter than {longest} Mel frames.")
    batch = np.full((len(spectrograms), 1, N_MELS, frames), DB_FLOOR, dtype=np.float32)
    for index, mel in enumerate(spectrograms):
        batch[index, 0, :, :mel.shape[1]] = mel
    return batch / abs(DB_FLOOR)
