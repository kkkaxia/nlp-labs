"""Draws the pictures for the table in the main README: one per lab, all of the same size.

python labs/cards.py
"""

import re
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tiktoken
from matplotlib.patches import Rectangle

from nlplabs import entities, report
from nlplabs import style as kz
from nlplabs.speech import corpus, load, mel, spread

LABS = Path(__file__).parent
OUT = LABS.parent / "docs" / "cards"
WIDTH, HEIGHT = 900, 600


def card(name: str, draw, **margins: float) -> None:
    fig, ax = plt.subplots(figsize=(WIDTH / 150, HEIGHT / 150))
    draw(ax)
    fig.subplots_adjust(**{"left": 0.05, "right": 0.95, "top": 0.93, "bottom": 0.07, **margins})
    fig.savefig(OUT / f"{name}.jpg", dpi=150, pil_kwargs={"quality": 92})
    plt.close(fig)


def tokens(ax) -> None:
    word = "przedstawicieli"
    for y, (name, title) in enumerate((("gpt2", "GPT-2"), ("o200k_base", "o200k"))):
        encoder = tiktoken.get_encoding(name)
        pieces = [encoder.decode([i]) for i in encoder.encode(word)]
        x = 0
        for i, piece in enumerate(pieces):
            ax.add_patch(Rectangle((x + 0.05, y), len(piece) - 0.1, 0.5, color=(kz.INK, kz.SERIES[1])[i % 2]))
            for j, letter in enumerate(piece):
                ax.text(
                    x + j + 0.5, y + 0.25, letter, color=kz.PAPER, family=kz.MONO, fontsize=17, ha="center", va="center"
                )
            x += len(piece)
        ax.text(0, y - 0.07, f"{title}: {len(pieces)} tokens", fontsize=15)
    ax.set(xlim=(0, len(word)), ylim=(1.6, -0.3))
    ax.set_axis_off()


def ngrams(ax) -> None:
    saved = report.load(LABS / "02_ngrams")["tatoeba"]
    values = {name: min(row) for name, row in saved["perplexity"].items()}
    values["mixture"] = saved["mixture"]["perplexity"]
    kz.hbar(ax, values, list(values.values()), highlight=["mixture"])
    ax.set_title("perplexity, lower is better", loc="left", fontsize=11, color=kz.MUTED)


def tickets(ax) -> None:
    """A generated letter in which the private words are covered."""
    ticket = entities.tickets("letter", 7, seed=3, unseen=True)[6]
    text = re.sub(r"\[hidden\]", lambda _: "\u2588" * 13, entities.hide(ticket, ticket.private))
    lines = textwrap.wrap(text, 27)
    ax.text(0, 0.5, "\n".join(lines), family=kz.MONO, fontsize=22, va="center", linespacing=1.55)
    ax.set_axis_off()


def sentiment(ax) -> None:
    grid = report.load(LABS / "04_sentiment")["trained_on_row_tested_on_column"]
    names = list(grid)
    values = np.array([[grid[a][b] for b in names] for a in names]) * 100
    ax.imshow(values, cmap=kz.SEQUENTIAL, vmin=50, vmax=95, aspect="auto")
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, f"{value:.0f}%", ha="center", va="center", fontsize=20, color=kz.PAPER if value > 70 else kz.INK)
    ax.set_xticks(range(3), names, color=kz.INK, fontsize=12)
    ax.set_yticks(range(3), names, color=kz.INK, fontsize=12, rotation=90, va="center")
    for spine in ax.spines.values():
        spine.set_visible(False)


def translation(ax) -> None:
    seen = report.load(LABS / "05_translation")["attention"]
    ax.imshow(np.array(seen["weights"]), cmap=kz.SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(seen["english"])), seen["english"], color=kz.INK, fontsize=12)
    ax.set_yticks(range(len(seen["polish"])), seen["polish"], color=kz.INK, fontsize=12)
    for spine in ax.spines.values():
        spine.set_visible(False)


def finetuning(ax) -> None:
    saved = report.load(LABS / "06_finetuning")
    names = {
        "instruction": "instruction",
        "examples": "3 examples",
        "lora": "LoRA",
        "lora_times": "LoRA, more\nways to write\nthe time",
    }
    shares = [saved[name]["new_layout"]["all_fields_right"] * 100 for name in names]
    kz.hbar(ax, names.values(), shares, highlight=[names["lora_times"]], fmt="{:.0f}%")
    ax.set_title("log entries in a new layout, all fields right", loc="left", fontsize=11, color=kz.MUTED)


def speech(ax) -> None:
    shown = report.load(LABS / "07_speech_to_text")["shown"]
    picture = mel(load(corpus("dev-clean-2")[shown["number"]][0]))
    ax.imshow(picture, origin="lower", aspect="auto", cmap="magma", extent=(0, picture.shape[1] / 100, 0, 80))
    end = 2.55  # the first half of the sentence is enough for a small picture
    seconds, letters = zip(*((second, letter) for second, letter in shown["letters"] if second < end), strict=True)
    for second, place, letter in zip(seconds, spread(seconds, 0.068), letters, strict=True):
        if letter != " ":
            ax.plot([second, place], [81, 85], color=kz.MUTED, linewidth=1, clip_on=False)
            ax.text(place, 86, letter, family=kz.MONO, fontsize=17, ha="center", va="bottom")
    ax.set(xlim=(0, end), ylim=(0, 80))
    ax.set_axis_off()


def voice(ax) -> None:
    saved = report.load(LABS / "08_text_to_speech")["melodies"]
    for (kind, track), color in zip(list(saved.items())[:2], kz.SERIES, strict=False):
        track = np.array([np.nan if value is None else value for value in track])
        times = np.arange(len(track)) * 0.0116
        ax.plot(times, track, ".", color=color, markersize=7)
        last = np.flatnonzero(~np.isnan(track))[-1]
        ax.annotate(
            kind, (times[last], track[last]), xytext=(8, 0), textcoords="offset points", fontsize=13, va="center"
        )
    ax.set(xticks=[], yticks=[], xlabel="time", ylabel="pitch")
    ax.margins(x=0.26, y=0.12)


CARDS = {
    "01_tokens": (tokens, {}),
    "02_ngrams": (ngrams, {"left": 0.17, "right": 0.97, "top": 0.88}),
    "03_entities": (tickets, {"left": 0.06, "top": 0.9}),
    "04_sentiment": (sentiment, {"left": 0.08, "right": 0.98, "top": 0.97, "bottom": 0.1}),
    "05_translation": (translation, {"left": 0.2, "right": 0.98, "top": 0.97, "bottom": 0.1}),
    "06_finetuning": (finetuning, {"left": 0.23, "right": 0.97, "top": 0.88}),
    "07_speech_to_text": (speech, {"left": 0.0, "right": 1.0, "top": 0.84, "bottom": 0.0}),
    "08_text_to_speech": (voice, {"left": 0.08, "right": 0.97, "top": 0.96, "bottom": 0.09}),
}


def main() -> None:
    kz.use()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (draw, margins) in CARDS.items():
        card(name, draw, **margins)


if __name__ == "__main__":
    main()
