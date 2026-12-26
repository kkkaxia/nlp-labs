"""Lab 4: positive or negative? Naive Bayes and nearest neighbours.

python labs/04_sentiment/run.py
"""

from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from nlplabs import report
from nlplabs import style as kz
from nlplabs.sentiment import NaiveBayes, NearestNeighbours, folds, interval, read, words

HERE = Path(__file__).parent
FOLDS = 10
NEIGHBOURS = (1, 3, 5, 9, 15, 25)


def main() -> None:
    kz.use()
    sites = read(report.DATA / "sentiment.tsv")
    texts = [text for rows in sites.values() for text, _ in rows]
    labels = [label for rows in sites.values() for _, label in rows]
    plain = [words(text) for text in texts]
    marked = [words(text, mark_negation=True) for text in texts]

    right = {
        "bayes": cross_validate(plain, labels, NaiveBayes),
        "bayes, not_ marked": cross_validate(marked, labels, NaiveBayes),
        **{
            f"neighbours, k = {k}": cross_validate(plain, labels, lambda x, y, k=k: NearestNeighbours(x, y, k))
            for k in NEIGHBOURS
        },
    }
    methods = {name: {"accuracy": hits.mean(), "interval": interval(hits)} for name, hits in right.items()}
    gain = right["bayes, not_ marked"].astype(float) - right["bayes"]
    transfer = {
        source: {target: across(sites[source], sites[target], source == target) for target in sites} for source in sites
    }

    fig, (left, middle) = plt.subplots(
        1, 2, figsize=(12.5, 4.6), gridspec_kw={"wspace": 0.42, "width_ratios": [1.3, 1]}
    )
    _table(left, transfer)
    shown = {
        "Bayes": "bayes",
        "Bayes, negation": "bayes, not_ marked",
        "1 neighbour": "neighbours, k = 1",
        "9 neighbours": "neighbours, k = 9",
        "25 neighbours": "neighbours, k = 25",
    }
    for y, name in enumerate(shown.values()):
        low, high = methods[name]["interval"]
        middle.plot([low * 100, high * 100], [y, y], color=kz.QUIET, linewidth=6, solid_capstyle="butt")
        middle.plot(methods[name]["accuracy"] * 100, y, "o", color=kz.SERIES[0], markersize=10)
        middle.text(
            high * 100 + 0.35, y, f"{methods[name]['accuracy']:.1%}", va="center_baseline", family=kz.MONO, fontsize=10
        )
    middle.set_yticks(range(len(shown)), list(shown), color=kz.INK, va="center_baseline")
    middle.set(ylim=(len(shown) - 0.5, -0.5), xlabel="accuracy on new sentences, %, with a 95% interval")
    middle.spines["left"].set_visible(False)
    middle.margins(x=0.14)
    middle.set_title("all three sites together", loc="left", fontsize=11, color=kz.MUTED)
    kz.heading(
        fig,
        "Sentences from another site cost 6 to 15 points of accuracy",
        "3000 sentences from three sites, half of them positive. The diagonal comes from ten-fold cross-validation.",
        x=left.get_position().x0,
        y=0.97,
    )
    kz.save(fig, HERE / "figure.png")

    report.save(
        HERE,
        {
            "sentences": len(texts),
            "methods": methods,
            "gain_from_marking_negation": {"mean": gain.mean(), "interval": interval(gain)},
            "trained_on_row_tested_on_column": transfer,
            "strongest_words": {str(c): w for c, w in NaiveBayes(plain, labels).strongest(10).items()},
        },
    )


def cross_validate(texts: list[list[str]], labels: list[int], build) -> np.ndarray:
    """For every text: was the answer right when the text was left out of training?"""
    right = np.zeros(len(texts), dtype=bool)
    for test in folds(len(texts), FOLDS):
        training = np.setdiff1d(np.arange(len(texts)), test)
        model = build([texts[i] for i in training], [labels[i] for i in training])
        right[test] = np.array(model.predict([texts[i] for i in test])) == np.array([labels[i] for i in test])
    return right


def across(source: list, target: list, same: bool) -> float:
    """Accuracy of naive Bayes trained on one site and tested on another, or cross-validated on the same one."""
    texts, labels = [words(text) for text, _ in source], [label for _, label in source]
    if same:
        return cross_validate(texts, labels, NaiveBayes).mean()
    found = NaiveBayes(texts, labels).predict([words(text) for text, _ in target])
    return float(np.mean([a == b for a, (_, b) in zip(found, target, strict=True)]))


def _table(ax, transfer: dict[str, dict[str, float]]) -> None:
    names = list(transfer)
    grid = np.array([[transfer[a][b] for b in names] for a in names]) * 100
    ax.imshow(grid, cmap=kz.SEQUENTIAL, vmin=50, vmax=95, aspect="auto")
    for i, j in product(range(len(names)), repeat=2):
        ax.text(
            j,
            i,
            f"{grid[i, j]:.0f}%",
            ha="center",
            va="center",
            fontsize=15,
            color=kz.PAPER if grid[i, j] > 70 else kz.INK,
        )
    ax.set_xticks(range(len(names)), [f"tested on {name}" for name in names], color=kz.INK)
    ax.set_yticks(range(len(names)), [f"trained on\n{name}" for name in names], color=kz.INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("accuracy of naive Bayes", loc="left", fontsize=11, color=kz.MUTED)


if __name__ == "__main__":
    main()
