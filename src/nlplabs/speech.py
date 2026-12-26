"""From a recording to text: mel spectrogram, a network trained with CTC, and the error rates WER and CER."""

from __future__ import annotations

import string
import tarfile
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
from sklearn.isotonic import IsotonicRegression
from torch import nn

from nlplabs.report import CACHE

RATE = 16000
SOURCE = "https://www.openslr.org/resources/31/"  # Mini LibriSpeech, CC BY 4.0

LETTERS = ["", "'", " ", *string.ascii_lowercase]  # number 0 is the CTC blank
NUMBER = {letter: i for i, letter in enumerate(LETTERS)}


def corpus(part: str) -> list[tuple[Path, str]]:
    """Recordings and transcripts of one part of Mini LibriSpeech, downloaded once."""
    folder = CACHE / "LibriSpeech" / part
    if not folder.exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=CACHE) as unfinished:  # after a break nothing half unpacked is left
            archive = Path(unfinished) / "recordings.tar.gz"
            urllib.request.urlretrieve(f"{SOURCE}{part}.tar.gz", archive)
            with tarfile.open(archive) as tar:
                tar.extractall(unfinished, filter="data")
            (Path(unfinished) / "LibriSpeech" / part).rename(folder)
    found = []
    for listing in sorted(folder.rglob("*.trans.txt")):
        for line in listing.read_text().splitlines():
            name, text = line.split(" ", 1)
            found.append((listing.parent / f"{name}.flac", text.lower()))
    return found


def load(path: Path) -> torch.Tensor:
    """One channel, 16 kHz."""
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    wave = torch.from_numpy(samples).mean(dim=1)
    return wave if rate == RATE else AF.resample(wave, rate, RATE)


def mel(wave: torch.Tensor, bands: int = 80) -> torch.Tensor:
    """Logarithmic mel spectrogram, bands x frames of 10 ms, with mean 0 and deviation 1."""
    power = torch.stft(wave, 400, 160, window=torch.hann_window(400), return_complex=True).abs() ** 2
    filters = AF.melscale_fbanks(201, 0.0, RATE / 2, bands, RATE, norm="slaney", mel_scale="slaney")
    logs = torch.log(filters.T @ power + 1e-6)
    return (logs - logs.mean()) / logs.std()


def add_noise(wave: torch.Tensor, snr: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """White noise with a chosen signal-to-noise ratio in decibels."""
    power = wave.pow(2).mean() / 10 ** (snr / 10)
    return wave + torch.randn(wave.shape, generator=generator) * power.sqrt()


def encode(text: str) -> torch.Tensor:
    return torch.tensor([NUMBER[letter] for letter in text if letter in NUMBER])


def collapse(best: list[int]) -> str:
    """CTC reading: repeated letters are one letter unless a blank stands between them, blanks disappear."""
    kept = [now for before, now in zip([0, *best], best, strict=False) if now not in (0, before)]
    return "".join(LETTERS[i] for i in kept)


def spread(seconds: list[float], gap: float) -> np.ndarray:
    """Places of letters in a picture: at least gap apart, in the same order, as near to their moments as possible."""
    steps = np.arange(len(seconds)) * gap
    return IsotonicRegression().fit_transform(np.arange(len(seconds)), np.array(seconds) - steps) + steps


class Listener(nn.Module):
    """Two convolutions halve the time axis, then a bidirectional GRU reads the recording in both directions."""

    def __init__(self, bands: int = 80, size: int = 256, layers: int = 2, dropout: float = 0.25):
        super().__init__()
        self.front = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.GELU(), nn.Conv2d(32, 32, 3, padding=1), nn.GELU()
        )
        self.narrow = nn.Linear(32 * (bands // 2), size)
        self.reader = nn.GRU(size, size, layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.output = nn.Sequential(nn.LayerNorm(2 * size), nn.Dropout(dropout), nn.Linear(2 * size, len(LETTERS)))

    def forward(self, spectrograms: torch.Tensor) -> torch.Tensor:
        """Batch x bands x frames in, batch x half of the frames x letters out."""
        x = self.front(spectrograms.unsqueeze(1))
        x = self.narrow(x.flatten(1, 2).transpose(1, 2))
        return self.output(self.reader(x)[0])

    @torch.no_grad()
    def read(self, spectrogram: torch.Tensor) -> str:
        self.eval()
        return collapse(self(spectrogram[None])[0].argmax(dim=-1).tolist())


class Ready:
    """wav2vec 2.0, a large pretrained network that also ends with letters and CTC."""

    def __init__(self, name: str = "facebook/wav2vec2-base-960h"):
        from transformers import AutoModelForCTC, AutoProcessor  # needed only here

        self.processor = AutoProcessor.from_pretrained(name)
        self.model = AutoModelForCTC.from_pretrained(name).eval()

    @torch.no_grad()
    def read(self, wave: torch.Tensor) -> str:
        inputs = self.processor(wave.numpy(), sampling_rate=RATE, return_tensors="pt").input_values
        return self.processor.batch_decode(self.model(inputs).logits.argmax(dim=-1))[0].lower()


def edits(guess: list | str, truth: list | str) -> int:
    """Smallest number of changed, missing and added items (Levenshtein distance)."""
    row = list(range(len(truth) + 1))
    for i, g in enumerate(guess, 1):
        before, row[0] = row[0], i
        for j, t in enumerate(truth, 1):
            before, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, before + (g != t))
    return row[-1]


class WordList:
    """Replaces a word that nobody used by the most similar known word, the more frequent one on a draw."""

    def __init__(self, texts: list[str]):
        self.counts = Counter(word for text in texts for word in text.split())
        self.found: dict[str, str] = {}

    def correct(self, text: str) -> str:
        return " ".join(self.nearest(word) for word in text.split())

    def nearest(self, word: str) -> str:
        if word in self.counts:
            return word
        if word not in self.found:
            similar = [known for known in self.counts if abs(len(known) - len(word)) <= 2]
            self.found[word] = min(similar, key=lambda known: (edits(word, known), -self.counts[known]), default=word)
        return self.found[word]


def error_rates(guesses: list[str], truths: list[str]) -> dict[str, float]:
    """WER counts words, CER counts characters, both divided by the length of the truth."""
    pairs = list(zip(guesses, truths, strict=True))
    words = sum(edits(g.split(), t.split()) for g, t in pairs) / sum(len(t.split()) for t in truths)
    letters = sum(edits(g, t) for g, t in pairs) / sum(map(len, truths))
    return {"wer": words, "cer": letters}


def train(model: Listener, data: list[tuple[torch.Tensor, str]], epochs: int, after_epoch, size: int = 8) -> list:
    """AdamW with a rising and falling rate. Recordings of similar length share a batch, parts of them are hidden."""
    order = sorted(range(len(data)), key=lambda i: data[i][0].shape[1])
    groups = [order[i : i + size] for i in range(0, len(order), size)]
    optimizer = torch.optim.AdamW(model.parameters(), 1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1e-3, epochs=epochs, steps_per_epoch=len(groups))
    history = []
    for _ in range(epochs):
        model.train()
        total = 0.0
        for g in torch.randperm(len(groups)).tolist():
            chosen = [data[i] for i in groups[g]]
            frames = torch.tensor([x.shape[1] for x, _ in chosen])
            batch = torch.zeros(len(chosen), chosen[0][0].shape[0], int(frames.max()))
            for row, (x, _) in enumerate(chosen):
                batch[row, :, : x.shape[1]] = _masked(x)
            targets = [encode(text) for _, text in chosen]
            scores = model(batch).log_softmax(dim=-1).transpose(0, 1)
            loss = nn.functional.ctc_loss(
                scores, torch.cat(targets), (frames + 1) // 2, torch.tensor(list(map(len, targets))), zero_infinity=True
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            schedule.step()
            total += loss.item()
        history.append({"training_error": total / len(groups), **after_epoch(model)})
        print(history[-1], flush=True)
    return history


def _masked(x: torch.Tensor, times: int = 2, bands: int = 15, frames: int = 40) -> torch.Tensor:
    """SpecAugment: random stretches of bands and of time are covered, which makes learning by heart harder."""
    x = x.clone()
    for axis, longest in ((0, bands), (1, frames)) * times:
        width = int(torch.randint(0, longest + 1, ()))
        start = int(torch.randint(0, max(1, x.shape[axis] - width), ()))
        x.narrow(axis, start, min(width, x.shape[axis] - start)).zero_()
    return x
