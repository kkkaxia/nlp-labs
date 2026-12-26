"""N-gram language models: counting, smoothing, and a small language whose probabilities are known."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

START, END = "<s>", "</s>"


class NGram:
    """Probability of the next word given the previous n - 1 words, with add-k smoothing."""

    def __init__(self, sentences: list[list[str]], n: int, k: float = 0.0):
        self.n, self.k = n, k
        self.words = sorted({word for sentence in sentences for word in sentence} | {END})
        self.counts, self.contexts = Counter(), Counter()
        for sentence in sentences:
            for *context, word in self.windows(sentence):
                self.counts[*context, word] += 1
                self.contexts[tuple(context)] += 1

    def windows(self, sentence: list[str]) -> list[tuple[str, ...]]:
        padded = [START] * (self.n - 1) + sentence + [END]
        return [tuple(padded[i : i + self.n]) for i in range(len(padded) - self.n + 1)]

    def probability(self, *window: str) -> float:
        """P(last word | the words before it)."""
        seen = self.contexts[window[:-1]]
        if seen + self.k == 0:
            return 0.0
        return (self.counts[window] + self.k) / (seen + self.k * len(self.words))

    def log2(self, sentence: list[str]) -> float:
        """log2 of the probability of a sentence, minus infinity when one n-gram is impossible."""
        values = [self.probability(*window) for window in self.windows(sentence)]
        return sum(map(math.log2, values)) if min(values) > 0 else -math.inf


def perplexity(model: NGram, sentences: list[list[str]]) -> float:
    """How many equally likely words the model hesitates between, on average; lower is better."""
    total = sum(model.log2(sentence) for sentence in sentences)
    return 2 ** (-total / sum(len(sentence) + 1 for sentence in sentences))


class Mixture:
    """Weighted mean of models with different context lengths. The weights are learned on separate sentences (EM)."""

    def __init__(self, models: list[NGram], sentences: list[list[str]], rounds: int = 200):
        self.models = models
        self.weights = np.full(len(models), 1 / len(models))
        table = self._table(sentences)
        for _ in range(rounds):
            shares = table * self.weights
            self.weights = (shares / shares.sum(axis=1, keepdims=True)).mean(axis=0)

    def _table(self, sentences: list[list[str]]) -> np.ndarray:
        """Probability of every word (rows) in every model (columns)."""
        return np.array(
            [
                [model.probability(*window) for model, window in zip(self.models, windows, strict=True)]
                for sentence in sentences
                for windows in zip(*(model.windows(sentence) for model in self.models), strict=True)
            ]
        )

    def perplexity(self, sentences: list[list[str]]) -> float:
        return float(2 ** -np.log2(self._table(sentences) @ self.weights).mean())


class KnownLanguage:
    """A tiny language with fixed probabilities of every next word, used as the known answer."""

    def __init__(self, table: dict[str, dict[str, float]]):
        self.table = table

    def sentence(self, rng: np.random.Generator) -> list[str]:
        words, current = [], START
        while True:
            following = self.table[current]
            current = str(rng.choice(list(following), p=list(following.values())))
            if current == END:
                return words
            words.append(current)

    def sample(self, count: int, rng: np.random.Generator) -> list[list[str]]:
        return [self.sentence(rng) for _ in range(count)]

    def perplexity(self, sentences: list[list[str]]) -> float:
        """Perplexity of the true probabilities, the best value any model can reach."""
        total = sum(math.log2(self.table[a][b]) for s in sentences for a, b in zip([START, *s], [*s, END], strict=True))
        return 2 ** (-total / sum(len(s) + 1 for s in sentences))
