"""Splitting text into tokens: whole words, and byte pair encoding."""

from __future__ import annotations

import re
from collections import Counter

UNKNOWN = "<unk>"
WORDS = re.compile(r"\w+|[^\w\s]")
CHUNKS = re.compile(r"\s?\w+|\s?[^\w\s]+|\s+")  # a space belongs to the word after it, so joining gives the text back


class WordTokenizer:
    """One token for every word seen in the training text, one common token for all the others."""

    def __init__(self, text: str):
        self.words = [UNKNOWN, *sorted(set(WORDS.findall(text)))]
        self.ids = {word: i for i, word in enumerate(self.words)}

    def encode(self, text: str) -> list[int]:
        return [self.ids.get(word, 0) for word in WORDS.findall(text)]

    def decode(self, ids: list[int]) -> str:
        """Words joined with spaces; the original spacing is not stored anywhere."""
        return re.sub(r"\s+([,.;:?!)])", r"\1", " ".join(self.words[i] for i in ids))


class BytePairEncoder:
    """Byte pair encoding: the most frequent pair of neighbouring tokens is joined, again and again."""

    def __init__(self, text: str, merges: int):
        words = {tuple(bytes([b]) for b in chunk.encode()): n for chunk, n in Counter(CHUNKS.findall(text)).items()}
        self.merges: list[tuple[bytes, bytes]] = []
        while len(self.merges) < merges:
            pairs = Counter()
            for word, count in words.items():
                for pair in zip(word, word[1:], strict=False):
                    pairs[pair] += count
            if not pairs:
                break
            best = min(pairs, key=lambda pair: (-pairs[pair], pair))  # ties are broken alphabetically
            words = {join(word, best): count for word, count in words.items()}
            self.merges.append(best)
        self.tokens = [bytes([b]) for b in range(256)] + [a + b for a, b in self.merges]
        self.ids = {token: i for i, token in reversed(list(enumerate(self.tokens)))}

    def split(self, text: str) -> list[bytes]:
        """Tokens of a text as bytes; every text can be split, because every byte is a token."""
        found = []
        for chunk in CHUNKS.findall(text):
            word = tuple(bytes([b]) for b in chunk.encode())
            for pair in self.merges:
                if len(word) == 1:
                    break
                word = join(word, pair)
            found += word
        return found

    def encode(self, text: str) -> list[int]:
        return [self.ids[token] for token in self.split(text)]

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.tokens[i] for i in ids).decode()


def join(word: tuple[bytes, ...], pair: tuple[bytes, bytes]) -> tuple[bytes, ...]:
    """Replace every occurrence of the pair in a word by one token, from left to right."""
    joined, i = [], 0
    while i < len(word):
        if word[i : i + 2] == pair:
            joined.append(pair[0] + pair[1])
            i += 2
        else:
            joined.append(word[i])
            i += 1
    return tuple(joined)
