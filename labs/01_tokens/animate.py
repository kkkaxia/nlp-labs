"""Animation for the README: byte pair encoding joins letters into longer and longer tokens.

python labs/01_tokens/animate.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

from nlplabs import report
from nlplabs import style as kz
from nlplabs.tokens import BytePairEncoder

HERE = Path(__file__).parent
STEPS = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 600]
TEXT = "Wszyscy ludzie rodzą się wolni i równi pod względem swej godności i swych praw."
BREAK = TEXT.index("pod")  # the second row starts here


def main() -> None:
    kz.use()
    articles = json.loads((report.DATA / "udhr.json").read_text(encoding="utf-8"))
    encoder = BytePairEncoder(" ".join(articles["pl"][1:]), STEPS[-1])  # the sentence comes from the first article
    merges = encoder.merges
    frames = []
    for step in STEPS:
        encoder.merges = merges[:step]
        frames.append(frame(encoder.split(TEXT), step))
    times = [1200] + [450] * (len(frames) - 2) + [3500]
    palette = frames[-1].quantize(64, dither=Image.Dither.NONE)
    frames = [picture.quantize(palette=palette, dither=Image.Dither.NONE) for picture in frames]
    frames[0].save(HERE / "merges.gif", save_all=True, append_images=frames[1:], duration=times, loop=0, optimize=True)


def frame(tokens: list[bytes], step: int) -> Image.Image:
    """Tokens as boxes of alternating colours; a letter of two bytes counts when its last byte is shown."""
    fig = plt.figure(figsize=(9, 2.9), dpi=110)
    ax = fig.add_axes((0.03, 0.04, 0.94, 0.7))
    place, shown = 0, b""
    for i, token in enumerate(tokens):
        shown += token
        try:
            text, shown = shown.decode(), b""
        except UnicodeDecodeError:
            continue  # half of a letter: drawn together with its other half
        for letter in text:
            x, y = (place, 0) if place < BREAK else (place - BREAK, 1)
            ax.add_patch(Rectangle((x, y + 0.08), 1.0, 0.84, color=(kz.INK, kz.SERIES[0])[i % 2], linewidth=0))
            ax.text(x + 0.5, y + 0.5, letter, color=kz.PAPER, family=kz.MONO, fontsize=15, ha="center", va="center")
            place += 1
    ax.set(xlim=(0, len(TEXT) - BREAK), ylim=(2, 0))
    ax.set_axis_off()
    fig.text(0.03, 0.84, f"{step} pairs joined", fontsize=17, fontweight="semibold")
    fig.text(0.97, 0.84, f"{len(tokens)} tokens", fontsize=17, family=kz.MONO, ha="right", color=kz.ACCENT)
    fig.canvas.draw()
    picture = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)
    return picture


if __name__ == "__main__":
    main()
