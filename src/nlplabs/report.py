"""Saves the numbers of a lab next to its script, so that a change in the results shows up in git."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
CACHE = Path.home() / ".cache" / "nlplabs"  # recordings and trained networks


def run(folder: Path, measure: Callable[[], dict], draw: Callable[[dict], None]) -> None:
    """Measure, save and draw. With the word "draw" after the name of the script only the figure is drawn again."""
    if "draw" not in sys.argv:
        save(folder, measure())
    draw(load(folder))


def save(folder: Path, results: dict) -> None:
    text = json.dumps(_rounded(results), indent=2, ensure_ascii=False)
    (folder / "results.json").write_text(text + "\n", encoding="utf-8")
    print(text)


def load(folder: Path) -> dict:
    return json.loads((folder / "results.json").read_text(encoding="utf-8"))


def _rounded(value, digits: int = 4):
    if isinstance(value, dict):
        return {str(k): _rounded(v, digits) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_rounded(v, digits) for v in value]
    if isinstance(value, bool | str | int) or value is None:
        return value
    return round(float(value), digits)
