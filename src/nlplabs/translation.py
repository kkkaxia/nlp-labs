"""English to Polish with two recurrent networks, with and without attention, and the score chrF."""

from __future__ import annotations

import gzip
import re
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

TOKEN = re.compile(r"\w+(?:'\w+)?|[^\w\s]")
PAD, START, END, UNKNOWN = range(4)
SPECIAL = ["<pad>", "<s>", "</s>", "<unk>"]


def read(path: Path) -> list[tuple[str, str]]:
    """Pairs of sentences: English, Polish."""
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return [tuple(line.rstrip("\n").split("\t")) for line in file]


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def split(pairs: list[tuple[str, str]], held_out: int, seed: int = 0) -> tuple[list, list]:
    """Training and test pairs. A sentence with several translations goes to one part as a whole.

    Test sentences whose translation also occurs in training, under another English sentence, are left out.
    """
    english = sorted({tuple(tokenize(source)) for source, _ in pairs})
    order = torch.randperm(len(english), generator=torch.Generator().manual_seed(seed)).tolist()
    chosen = {english[i] for i in order[:held_out]}
    parts = ([], [])
    for pair in pairs:
        parts[tuple(tokenize(pair[0])) in chosen].append(pair)
    training, test = parts
    known = {tuple(tokenize(target)) for _, target in training}
    met = {tuple(tokenize(source)) for source, target in test if tuple(tokenize(target)) in known}
    return training, [pair for pair in test if tuple(tokenize(pair[0])) not in met]


class Vocabulary:
    """Words seen at least min_count times; the rest becomes <unk>."""

    def __init__(self, sentences: list[list[str]], min_count: int = 2):
        counts = Counter(word for sentence in sentences for word in sentence)
        self.words = SPECIAL + sorted(word for word, count in counts.items() if count >= min_count)
        self.ids = {word: i for i, word in enumerate(self.words)}

    def encode(self, sentence: list[str]) -> torch.Tensor:
        return torch.tensor([self.ids.get(word, UNKNOWN) for word in sentence] + [END])

    def __len__(self) -> int:
        return len(self.words)


class Translator(nn.Module):
    """The encoder reads the sentence in both directions, the decoder writes the translation word by word.

    Without attention the decoder knows only the last states of the encoder. With attention it looks at the
    states of all English words before every Polish word.
    """

    def __init__(self, source: int, target: int, size: int = 256, *, attention: bool, dropout: float = 0.3):
        super().__init__()
        self.source, self.target = (nn.Embedding(count, size, padding_idx=PAD) for count in (source, target))
        self.encoder = nn.LSTM(size, size // 2, batch_first=True, bidirectional=True)
        self.decoder = nn.LSTM(size, size, batch_first=True)
        self.attention = attention
        self.mix = nn.Linear(2 * size, size) if attention else nn.Identity()
        self.output = nn.Linear(size, target)
        self.dropout = nn.Dropout(dropout)

    def encode(self, source: torch.Tensor) -> tuple[torch.Tensor, tuple]:
        lengths = (source != PAD).sum(dim=1)
        packed = pack_padded_sequence(
            self.dropout(self.source(source)), lengths, batch_first=True, enforce_sorted=False
        )
        states, last = self.encoder(packed)
        memory = tuple(torch.cat([forward, backward], dim=-1)[None] for forward, backward in last)
        return nn.utils.rnn.pad_packed_sequence(states, batch_first=True)[0], memory

    def decode(self, target, states, mask, memory) -> tuple[torch.Tensor, tuple, torch.Tensor | None]:
        """Scores of the next word after every word of target, the memory, and the attention weights."""
        out, memory = self.decoder(self.dropout(self.target(target)), memory)
        weights = None
        if self.attention:
            scores = (out @ states.transpose(1, 2)).masked_fill(mask[:, None], -torch.inf)
            weights = scores.softmax(dim=-1)
            out = torch.tanh(self.mix(torch.cat([out, weights @ states], dim=-1)))
        return self.output(self.dropout(out)), memory, weights

    def forward(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        states, memory = self.encode(source)
        return self.decode(target, states, source == PAD, memory)[0]

    @torch.no_grad()
    def translate(self, source: torch.Tensor, longest: int = 20) -> torch.Tensor:
        """The most likely word at every step (greedy); returns ids, padded after the end."""
        self.eval()
        states, memory = self.encode(source)
        word = torch.full((len(source), 1), START)
        done = torch.zeros(len(source), dtype=torch.bool)
        words = []
        for _ in range(longest):
            scores, memory, _ = self.decode(word, states, source == PAD, memory)
            word = scores[:, -1].argmax(dim=-1, keepdim=True)
            words.append(word.squeeze(1).masked_fill(done, PAD))
            done |= word.squeeze(1) == END
            if done.all():
                break
        return torch.stack(words, dim=1)


def batches(pairs: list[tuple[torch.Tensor, torch.Tensor]], size: int):
    """Random batches of padded sentences."""
    order = torch.randperm(len(pairs)).tolist()
    for i in range(0, len(order), size):
        chosen = [pairs[j] for j in order[i : i + size]]
        yield tuple(pad_sequence(side, batch_first=True) for side in zip(*chosen, strict=True))


def train(model: Translator, pairs: list, epochs: int, size: int = 64, rate: float = 2e-3) -> list[float]:
    """Adam with a falling learning rate; returns the mean error of every epoch."""
    steps = epochs * -(-len(pairs) // size)
    optimizer = torch.optim.Adam(model.parameters(), rate)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, rate, total_steps=steps, pct_start=0.1)
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for source, target in batches(pairs, size):
            shifted = nn.functional.pad(target, (1, 0), value=START)[:, :-1]
            scores = model(source, shifted.masked_fill(shifted == END, PAD))
            loss = nn.functional.cross_entropy(scores.flatten(0, 1), target.flatten(), ignore_index=PAD)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item() * len(source)
        history.append(total / len(pairs))
        print(f"epoch {epoch + 1}: {history[-1]:.3f}", flush=True)
    return history


def to_text(ids: torch.Tensor, words: Vocabulary) -> list[str]:
    return [" ".join(words.words[i] for i in row if i not in (PAD, END)) for row in ids.tolist()]


def chrf(guess: str, references: list[str], order: int = 6, beta: float = 2.0) -> float:
    """chrF: F-score of character n-grams from 1 to 6, spaces removed, the best of the references; 0 to 1."""
    return max(_chrf(_grams(guess, order), _grams(reference, order), beta) for reference in references)


def _grams(text: str, order: int) -> list[Counter]:
    text = text.replace(" ", "")
    return [Counter(text[i : i + n] for i in range(len(text) - n + 1)) for n in range(1, order + 1)]


def _chrf(guess: list[Counter], truth: list[Counter], beta: float) -> float:
    used = [(sum((g & t).values()), sum(g.values()), sum(t.values())) for g, t in zip(guess, truth, strict=True)]
    used = [(same, mine, theirs) for same, mine, theirs in used if mine and theirs]
    if not used:
        return 0.0
    precision = sum(same / mine for same, mine, _ in used) / len(used)
    recall = sum(same / theirs for same, _, theirs in used) / len(used)
    if precision + recall == 0:
        return 0.0
    return (1 + beta**2) * precision * recall / (beta**2 * precision + recall)
