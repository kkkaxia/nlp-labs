"""Lab 1: splitting text into tokens.

python labs/01_tokens/run.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import tiktoken
from matplotlib.patches import Rectangle

from nlplabs import report
from nlplabs import style as kz
from nlplabs.tokens import WORDS, BytePairEncoder, WordTokenizer

HERE = Path(__file__).parent
HELD_OUT = 6  # the last articles of the declaration are not used for training
MERGES = 600
READY = {"gpt2": "GPT-2, 2019", "cl100k_base": "cl100k, 2022", "o200k_base": "o200k, 2024"}
WORD = "przedstawicieli"


def main() -> None:
    kz.use()
    articles = json.loads((report.DATA / "udhr.json").read_text(encoding="utf-8"))
    training = {name: " ".join(texts[:-HELD_OUT]) for name, texts in articles.items()}
    test = {name: texts[-HELD_OUT:] for name, texts in articles.items()}

    words = {name: WordTokenizer(text) for name, text in training.items()}
    pairs = {name: BytePairEncoder(text, MERGES) for name, text in training.items()}
    recovered = {
        "words": {name: _share(words[name].decode(words[name].encode(t)) == t for t in test[name]) for name in test},
        "byte_pairs": {
            name: _share(pairs[name].decode(pairs[name].encode(t)) == t for t in test[name]) for name in test
        },
    }
    unknown = {
        name: _share(word not in words[name].ids for t in texts for word in WORDS.findall(t) if word[0].isalnum())
        for name, texts in test.items()
    }

    own = {
        f"trained_on_{learned}": {name: sum(len(pairs[learned].encode(t)) for t in test[name]) for name in test}
        for learned in pairs
    }
    ready = {
        name: {
            language: sum(len(tiktoken.get_encoding(name).encode(t)) for t in texts)
            for language, texts in articles.items()
        }
        for name in READY
    }

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12.5, 4.6), gridspec_kw={"wspace": 0.12, "width_ratios": [1, 1.15]}
    )
    _bars(left, {READY[name]: row["pl"] / row["en"] for name, row in ready.items()}, own)
    pieces = {READY[name]: _pieces(tiktoken.get_encoding(name), WORD) for name in READY}
    pieces["own, English"] = [piece.decode() for piece in pairs["en"].split(WORD)]
    pieces["own, Polish"] = [piece.decode() for piece in pairs["pl"].split(WORD)]
    _split(right, pieces)
    kz.heading(
        fig,
        "One text takes 1.8 to 3 times more tokens in Polish than in English",
        "Universal Declaration of Human Rights. An encoder trained here on the Polish version turns the ratio around.",
        x=left.get_position().x0,
        y=0.97,
    )
    kz.save(fig, HERE / "figure.png")

    report.save(
        HERE,
        {
            "articles": {name: len(texts) for name, texts in articles.items()},
            "characters": {name: sum(map(len, texts)) for name, texts in articles.items()},
            "vocabulary_of_words": {name: len(w.words) for name, w in words.items()},
            "unknown_words_in_new_articles": unknown,
            "articles_recovered_exactly": recovered,
            "tokens_of_all_articles": ready,
            "polish_to_english": {name: row["pl"] / row["en"] for name, row in ready.items()},
            "own_encoder_tokens_of_new_articles": own,
            "first_merges": {
                name: [(a + b).decode(errors="replace") for a, b in p.merges[:8]] for name, p in pairs.items()
            },
        },
    )


def _share(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def _pieces(encoder, word: str) -> list[str]:
    return [encoder.decode([i]) for i in encoder.encode(word)]


def _bars(ax, ratios: dict[str, float], own: dict[str, dict[str, int]]) -> None:
    names = {**ratios, "own, English": _ratio(own["trained_on_en"]), "own, Polish": _ratio(own["trained_on_pl"])}
    kz.hbar(ax, names, list(names.values()), highlight=[max(names, key=names.get)], fmt="{:.2f}")
    ax.axvline(1, color=kz.INK, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.set_title("tokens in Polish for one token in English", loc="left", fontsize=11, color=kz.MUTED)


def _ratio(row: dict[str, int]) -> float:
    return row["pl"] / row["en"]


def _split(ax, pieces: dict[str, list[str]]) -> None:
    """One word cut into pieces, one row for every encoder."""
    for y, (name, parts) in enumerate(pieces.items()):
        x = 0
        for k, part in enumerate(parts):
            color = (kz.INK, kz.SERIES[0])[k % 2]
            ax.add_patch(Rectangle((x + 0.04, y - 0.3), len(part) - 0.08, 0.6, color=color))
            for j, letter in enumerate(part):
                ax.text(
                    x + j + 0.5,
                    y,
                    letter,
                    color=kz.PAPER,
                    family=kz.MONO,
                    ha="center",
                    va="center_baseline",
                    fontsize=13,
                )
            x += len(part)
        ax.text(x + 0.4, y, str(len(parts)), va="center_baseline", family=kz.MONO, fontsize=11)
        ax.text(-0.4, y, name, ha="right", va="center_baseline", color=kz.INK)
    ax.set(xlim=(-5.4, len(WORD) + 1.5), ylim=(len(pieces) - 0.5, -0.5))
    ax.set_axis_off()
    ax.set_title(f"one word, “{WORD}”, and the number of its tokens", loc="left", x=0.24, fontsize=11, color=kz.MUTED)


if __name__ == "__main__":
    main()
