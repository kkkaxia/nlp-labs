"""Sound that can be rebuilt exactly, and melodies that rise by a known amount."""

import math

import numpy as np
import pytest
import torch

from nlplabs import voice as v


@pytest.fixture(scope="module")
def wave():
    """A gliding tone with overtones, a rough stand-in for a voice."""
    time = torch.arange(v.RATE) / v.RATE
    phase = 2 * math.pi * torch.cumsum(150 + 60 * torch.sin(2 * math.pi * time), dim=0) / v.RATE
    return sum(torch.sin(k * phase) / k for k in range(1, 20)) * 0.1


def test_a_spectrum_with_its_phase_gives_the_sound_back(wave):
    torch.testing.assert_close(v.sound(v.spectrum(wave), len(wave)), wave, atol=1e-5, rtol=0)


def test_more_rounds_find_a_better_phase(wave):
    magnitude = v.spectrum(wave).abs()
    distances = [v.mismatch(v.griffin_lim(magnitude, rounds, len(wave)), magnitude) for rounds in (0, 2, 10, 40)]
    assert distances == sorted(distances, reverse=True)
    assert distances[-1] < distances[0] - 6


def test_fewer_bands_lose_more(wave):
    magnitude = v.spectrum(wave).abs()
    lost = [float((v.through_mel(magnitude, count) - magnitude).norm()) for count in (80, 40, 20, 10)]
    assert lost == sorted(lost)


def test_squeezing_twice_changes_nothing_more_in_the_bands(wave):
    magnitude, filters = v.spectrum(wave).abs(), v.bands(20)
    once = v.through_mel(magnitude, 20)
    wrong = (filters.T @ once - filters.T @ magnitude).norm() / (filters.T @ magnitude).norm()
    assert float(wrong) < 0.1


def test_the_rise_at_the_end_is_measured_in_semitones():
    flat = np.full(100, 3.0)
    raised = flat.copy()
    raised[-22:] += 2
    raised[40:45] = np.nan  # moments without voice are skipped
    assert v.rise_at_the_end(flat) == pytest.approx(0)
    assert v.rise_at_the_end(raised) == pytest.approx(2)


def test_the_melody_of_a_tone():
    librosa = pytest.importorskip("librosa")
    wave = librosa.tone(200, sr=v.RATE, duration=0.6).astype(np.float32)
    assert np.nanmedian(v.melody(wave, v.RATE)) == pytest.approx(12, abs=0.2)  # one octave above 100 Hz
