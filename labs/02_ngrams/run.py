"""Lab 2: n-gram language models and smoothing.

python labs/02_ngrams/run.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from nlplabs import report
from nlplabs import style as kz
from nlplabs.ngrams import END, START, KnownLanguage, Mixture, NGram, perplexity
from nlplabs.translation import read, tokenize

HERE = Path(__file__).parent

LANGUAGE = KnownLanguage(
    {
        START: {"the": 0.7, "my": 0.3},
        "the": {"cat": 0.5, "dog": 0.4, "old": 0.1},
        "my": {"cat": 0.3, "dog": 0.3, "old": 0.4},
        "old": {"cat": 0.5, "dog": 0.5},
        "cat": {"sleeps": 0.6, "sees": 0.4},
        "dog": {"sleeps": 0.3, "sees": 0.68, "sings": 0.02},
        "sees": {"the": 0.8, "my": 0.2},
        "sleeps": {END: 1.0},
        "sings": {END: 1.0},
    }
)
SIZES = (10, 30, 100, 300, 1000, 3000, 10000)
SMOOTHING = {"k = 1": 1.0, "k = 0.01": 0.01}
STRENGTHS = (1.0, 0.1, 0.01, 0.001)


def main() -> None:
    kz.use()
    known, best = small_language()
    real = real_sentences()

    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"wspace": 0.24})
    for (name, row), color, place in zip(known.items(), kz.SERIES, (0, 1), strict=False):
        left.plot(SIZES, row, "o-", color=color)
        left.annotate(name, (SIZES[place], row[place]), xytext=(11, 5), textcoords="offset points", color=kz.INK)
    left.axhline(best, color=kz.INK, linewidth=0.9, linestyle=(0, (4, 3)))
    left.text(SIZES[-1], best - 0.02, "true probabilities", ha="right", va="top")
    left.set(xscale="log", ylim=(1.75, 3.3), xlabel="sentences in training", ylabel="perplexity (lower is better)")
    left.set_xticks(SIZES, [f"{n:,}".replace(",", " ") for n in SIZES])
    left.minorticks_off()
    kz.title(left, "Small language with known probabilities")

    for (name, row), color in zip(real["perplexity"].items(), kz.SERIES, strict=False):
        right.plot(range(len(STRENGTHS)), row, "o-", color=color)
        right.annotate(
            name, (len(STRENGTHS) - 1, row[-1]), xytext=(9, 0), textcoords="offset points", va="center_baseline"
        )
    mixture = real["mixture"]["perplexity"]
    right.axhline(mixture, color=kz.INK, linewidth=0.9, linestyle=(0, (4, 3)))
    right.text(0, mixture * 0.96, f"mixture of the three: {mixture:.0f}", va="top")
    right.set(xlabel="added to every count (k)", ylabel="perplexity", xlim=(-0.2, len(STRENGTHS) - 0.35), yscale="log")
    right.set_ylim(36, 1100)
    right.set_xticks(range(len(STRENGTHS)), [f"{k:g}" for k in STRENGTHS])
    right.set_yticks([50, 100, 200, 500, 1000], ["50", "100", "200", "500", "1000"])
    right.minorticks_off()
    kz.title(right, "English sentences from Tatoeba")
    for ax in (left, right):
        ax.grid(axis="y")
    kz.heading(
        fig,
        "Adding one to every count is far too much for a longer context",
        "Left: a bigram model approaches the best possible value. Right: with k = 1 the trigram model is the worst.",
        x=left.get_position().x0,
        y=1.02,
    )
    kz.save(fig, HERE / "figure.png")
    report.save(HERE, {"known_language": {"best_possible": best, "sentences": SIZES, **known}, "tatoeba": real})


def small_language() -> tuple[dict[str, list[float]], float]:
    """Perplexity of bigram models on 5000 new sentences, for a growing training set; mean of ten draws."""
    test = LANGUAGE.sample(5000, np.random.default_rng(0))
    curves = {name: [] for name in SMOOTHING}
    for size in SIZES:
        draws = [LANGUAGE.sample(size, np.random.default_rng(100 + i)) for i in range(10)]
        for name, k in SMOOTHING.items():
            curves[name].append(float(np.mean([_on_known_words(draw, k, test) for draw in draws])))
    return curves, LANGUAGE.perplexity(test)


def _on_known_words(training: list[list[str]], k: float, test: list[list[str]]) -> float:
    """Every word of the language is in the vocabulary, also when the training set does not have it."""
    model = NGram(training, 2, k)
    model.words = sorted({word for row in LANGUAGE.table.values() for word in row})
    return perplexity(model, test)


def real_sentences() -> dict:
    """1, 2 and 3-gram models of English sentences; rare words are one word, so that every test word is known."""
    english = [tokenize(source) for source, _ in read(report.DATA / "tatoeba_en_pl.tsv.gz")]
    english = sorted({tuple(sentence) for sentence in english})
    order = np.random.default_rng(0).permutation(len(english))
    test, training = ([list(english[i]) for i in part] for part in (order[:2000], order[2000:]))
    counts: dict[str, int] = {}
    for sentence in training:
        for word in sentence:
            counts[word] = counts.get(word, 0) + 1
    keep = {word for word, count in counts.items() if count > 1}
    training, test = ([[w if w in keep else "<rare>" for w in s] for s in part] for part in (training, test))

    curves, impossible = {}, {}
    for n in (1, 2, 3):
        model = NGram(training, n)
        impossible[f"{n}-gram"] = float(np.mean([model.log2(sentence) == -np.inf for sentence in test]))
        curves[f"{n}-gram"] = []
        for model.k in STRENGTHS:
            curves[f"{n}-gram"].append(perplexity(model, test))
    # weights are learned on sentences that no other part uses
    mixture = Mixture([NGram(training[2000:], n, k) for n, k in ((1, 0.01), (2, 0), (3, 0))], training[:2000])
    return {
        "training_sentences": len(training),
        "test_sentences": len(test),
        "vocabulary": len(keep) + 2,
        "k": STRENGTHS,
        "perplexity": curves,
        "impossible_without_smoothing": impossible,
        "mixture": {"weights": mixture.weights.tolist(), "perplexity": mixture.perplexity(test)},
    }


if __name__ == "__main__":
    main()
