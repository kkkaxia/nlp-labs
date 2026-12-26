"""Reading rules, error rates and spectrograms on inputs with known answers."""

import math

import numpy as np
import pytest
import torch

from nlplabs import speech as s


@pytest.mark.parametrize(
    ("frames", "text"), [("--hhe-ll-o", "helo"), ("--hhe-l-lo", "hello"), ("---", ""), ("aa-a", "aa")]
)
def test_ctc_reading(frames, text):
    assert s.collapse([0 if letter == "-" else s.NUMBER[letter] for letter in frames]) == text


@pytest.mark.parametrize(
    ("a", "b", "count"), [("kitten", "sitting", 3), ("", "abc", 3), ("abc", "abc", 0), ("ab", "ba", 2)]
)
def test_edits(a, b, count):
    assert s.edits(a, b) == s.edits(b, a) == count


def test_error_rates_counted_by_hand():
    rates = s.error_rates(["hello word this is a example"], ["hello world this is an example"])
    assert rates == {"wer": pytest.approx(2 / 6), "cer": pytest.approx(2 / 30)}


def test_error_rates_agree_with_jiwer():
    jiwer = pytest.importorskip("jiwer")
    truths = ["the cat sat on the mat", "good morning", "a b c d"]
    guesses = ["the bat sat on mat", "good good morning", ""]
    rates = s.error_rates(guesses, truths)
    assert rates["wer"] == pytest.approx(jiwer.wer(truths, guesses))
    assert rates["cer"] == pytest.approx(jiwer.cer(truths, guesses))


def test_a_word_list_mends_only_unknown_words():
    words = s.WordList(["the cat sat", "the cat"])
    assert words.correct("teh cat") == "the cat"
    assert words.correct("aat") == "cat"  # one letter from "cat" and from "sat", "cat" is more frequent
    assert words.correct("extraordinary") == "extraordinary"  # nothing of similar length


def test_noise_has_the_wanted_strength():
    wave = torch.sin(torch.arange(160000) * 0.05)
    for snr in (0, 10, 20):
        noise = s.add_noise(wave, snr, torch.Generator().manual_seed(0)) - wave
        assert 10 * math.log10(wave.pow(2).mean() / noise.pow(2).mean()) == pytest.approx(snr, abs=0.1)


def tone(frequency: float, seconds: float = 1.0) -> torch.Tensor:
    return torch.sin(2 * math.pi * frequency * torch.arange(int(seconds * s.RATE)) / s.RATE)


def test_a_higher_tone_lands_in_a_higher_band():
    bands = [int(s.mel(tone(f)).mean(dim=1).argmax()) for f in (200, 500, 1000, 2000, 4000)]
    assert bands == sorted(set(bands))
    picture = s.mel(tone(440))
    assert picture.shape == (80, 101)
    assert float(picture.mean()) == pytest.approx(0, abs=1e-5)
    assert float(picture.std()) == pytest.approx(1, abs=1e-5)


def test_the_network_halves_the_time_axis():
    model = s.Listener(size=16)
    for frames in (50, 51):
        assert model(torch.zeros(2, 80, frames)).shape == (2, (frames + 1) // 2, len(s.LETTERS))


def test_the_mask_hides_whole_rows_and_columns():
    torch.manual_seed(0)
    x = torch.ones(80, 200)
    hidden = s._masked(x) == 0
    rows, columns = hidden.all(dim=1), hidden.all(dim=0)
    assert torch.equal(hidden, rows[:, None] | columns[None])
    assert np.isclose(float(x.min()), 1)


def test_letters_in_a_picture_keep_their_order_and_do_not_overlap():
    places = s.spread([1.0, 1.02, 1.04, 3.0], 0.1)
    assert places == pytest.approx([0.92, 1.02, 1.12, 3.0])
