"""Opinions: a naive Bayes classifier and the nearest neighbours in TF-IDF space, both without a library."""

from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

import numpy as np

WORD = re.compile(r"[a-z]+(?:'[a-z]+)?|[.,;:!?]")
NEGATION = {"not", "no", "never", "nothing", "cannot", "without"}


def read(path: Path) -> dict[str, list[tuple[str, int]]]:
    """Sentences and labels (1 is positive) for every site."""
    sites: dict[str, list[tuple[str, int]]] = {}
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE):
            sites.setdefault(row["site"], []).append((row["text"], int(row["positive"])))
    return sites


def words(text: str, *, mark_negation: bool = False) -> list[str]:
    """Lower-case words. With mark_negation the words after "not" up to the next mark become "not_word"."""
    found, negated = [], False
    for word in WORD.findall(text.lower()):
        if not word[0].isalpha():
            negated = False
        elif word in NEGATION or word.endswith("n't"):
            negated = True
            found.append(word)
        else:
            found.append(f"not_{word}" if negated and mark_negation else word)
    return found


class NaiveBayes:
    """Counts words in both classes and adds one to every count, so that no word is impossible."""

    def __init__(self, texts: list[list[str]], labels: list[int]):
        self.classes = sorted(set(labels))
        self.known = {word for text in texts for word in text}
        self.prior, self.weight = {}, {}
        for c in self.classes:
            counts = Counter(word for text, label in zip(texts, labels, strict=True) if label == c for word in text)
            total = sum(counts.values()) + len(self.known)
            self.prior[c] = np.log(labels.count(c) / len(labels))
            self.weight[c] = {word: np.log((counts[word] + 1) / total) for word in self.known}

    def scores(self, text: list[str]) -> list[float]:
        """Logarithm of P(class) P(words | class) for every class; unknown words are skipped."""
        return [self.prior[c] + sum(self.weight[c][w] for w in text if w in self.known) for c in self.classes]

    def predict(self, texts: list[list[str]]) -> list[int]:
        return [self.classes[int(np.argmax(self.scores(text)))] for text in texts]

    def strongest(self, count: int) -> dict[int, list[str]]:
        """Words that move the decision most towards each of the two classes."""
        lean = {word: self.weight[1][word] - self.weight[0][word] for word in self.known}
        order = sorted(lean, key=lambda word: (lean[word], word))
        return {0: order[:count], 1: order[::-1][:count]}


class NearestNeighbours:
    """The label of the k most similar texts; similarity is the cosine between TF-IDF vectors."""

    def __init__(self, texts: list[list[str]], labels: list[int], k: int = 1):
        self.k, self.labels = k, np.array(labels)
        self.column = {word: i for i, word in enumerate(sorted({word for text in texts for word in text}))}
        counts = self._count(texts)
        self.idf = np.log((1 + len(texts)) / (1 + (counts > 0).sum(axis=0))) + 1
        self.vectors = _unit(counts * self.idf)

    def _count(self, texts: list[list[str]]) -> np.ndarray:
        table = np.zeros((len(texts), len(self.column)))
        for row, text in enumerate(texts):
            for word in text:
                if word in self.column:
                    table[row, self.column[word]] += 1
        return table

    def similarity(self, texts: list[list[str]]) -> np.ndarray:
        return _unit(self._count(texts) * self.idf) @ self.vectors.T

    def predict(self, texts: list[list[str]]) -> list[int]:
        """Majority of the k neighbours; k should be odd, because there are two classes."""
        nearest = np.argsort(-self.similarity(texts), axis=1, kind="stable")[:, : self.k]
        return (self.labels[nearest].mean(axis=1) > 0.5).astype(int).tolist()


def _unit(table: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(table, axis=1, keepdims=True)
    return table / np.where(length == 0, 1, length)


def folds(count: int, parts: int, seed: int = 0) -> list[np.ndarray]:
    """Random split into test parts; every text is tested exactly once."""
    return np.array_split(np.random.default_rng(seed).permutation(count), parts)


def interval(right: np.ndarray, seed: int = 0, repeats: int = 2000) -> tuple[float, float]:
    """95% bootstrap interval of a mean, for accuracy or for a paired difference."""
    rng = np.random.default_rng(seed)
    means = rng.choice(right, (repeats, len(right))).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)
