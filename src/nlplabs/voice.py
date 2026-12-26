"""From a spectrogram back to sound: mel compression, the Griffin-Lim algorithm, and the melody of a sentence."""

from __future__ import annotations

import numpy as np
import torch
import torchaudio.functional as AF

RATE = 16000
SIZE, HOP = 1024, 256
WINDOW = torch.hann_window(SIZE)


def spectrum(wave: torch.Tensor) -> torch.Tensor:
    """Complex spectrum, frequencies x frames."""
    return torch.stft(wave, SIZE, HOP, window=WINDOW, return_complex=True)


def sound(spectrum: torch.Tensor, length: int) -> torch.Tensor:
    return torch.istft(spectrum, SIZE, HOP, window=WINDOW, length=length)


def bands(count: int) -> torch.Tensor:
    """Mel filters, frequencies x bands."""
    return AF.melscale_fbanks(SIZE // 2 + 1, 0.0, RATE / 2, count, RATE, norm="slaney", mel_scale="slaney")


def through_mel(magnitude: torch.Tensor, count: int) -> torch.Tensor:
    """Magnitudes after squeezing them into a few mel bands and stretching them back.

    The way back has many solutions. The pseudoinverse gives the smallest one, values below zero are cut.
    """
    filters = bands(count)
    return (torch.linalg.pinv(filters.T) @ (filters.T @ magnitude)).clamp(min=0)


def griffin_lim(magnitude: torch.Tensor, rounds: int, length: int, seed: int = 0) -> torch.Tensor:
    """Find a phase for the magnitudes: turn into sound, take the phase of that sound, repeat."""
    angle = 2 * torch.pi * torch.rand(magnitude.shape, generator=torch.Generator().manual_seed(seed))
    phase = torch.polar(torch.ones_like(magnitude), angle)
    for _ in range(rounds):
        heard = spectrum(sound(magnitude * phase, length))
        phase = heard / heard.abs().clamp(min=1e-8)
    return sound(magnitude * phase, length)


def mismatch(wave: torch.Tensor, magnitude: torch.Tensor) -> float:
    """How far the magnitudes of a sound are from the wanted ones, in decibels; lower is better."""
    wrong = torch.linalg.norm(spectrum(wave).abs() - magnitude) / torch.linalg.norm(magnitude)
    return float(20 * torch.log10(wrong))


def melody(wave: np.ndarray, rate: int) -> np.ndarray:
    """Pitch in semitones above 100 Hz for frames of about 12 ms, nan where the voice does not vibrate."""
    import librosa  # needed only here

    pitch, voiced, _ = librosa.pyin(wave, fmin=100, fmax=500, sr=rate, hop_length=round(rate * 0.0116))
    return 12 * np.log2(np.where(voiced, pitch, np.nan) / 100)


def rise_at_the_end(melody: np.ndarray, frames: int = 22) -> float:
    """Mean pitch of the last quarter of a second of voice minus the half second before it, in semitones."""
    voice = melody[~np.isnan(melody)]
    return float(voice[-frames:].mean() - voice[-3 * frames : -frames].mean())
