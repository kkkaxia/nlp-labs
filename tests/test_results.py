"""The numbers in results.json, and therefore on the lab pages, must follow from the code."""

import runpy
from pathlib import Path

import pytest

from nlplabs import report

LABS = Path(__file__).parents[1] / "labs"
QUICK = ["01_tokens", "02_ngrams", "03_entities", "04_sentiment"]  # the others train networks or need large models


@pytest.mark.parametrize("lab", QUICK)
def test_running_a_lab_again_gives_the_saved_numbers(lab, tmp_path):
    copy = tmp_path / "run.py"
    copy.write_text((LABS / lab / "run.py").read_text(encoding="utf-8"), encoding="utf-8")
    runpy.run_path(str(copy), run_name="__main__")
    assert (tmp_path / "figure.png").stat().st_size > 10_000
    saved, found = flat(report.load(LABS / lab)), flat(report.load(tmp_path))
    assert saved.keys() == found.keys()
    assert {name: (saved[name], found[name]) for name in saved if not same(saved[name], found[name])} == {}


@pytest.mark.parametrize("lab", QUICK)
def test_the_comparison_notices_every_changed_number(lab):
    for name, value in flat(report.load(LABS / lab)).items():
        if not isinstance(value, str):
            changed = value + 1 if isinstance(value, int) else value * 1.01 + 0.004
            assert not same(value, changed), name


def same(saved, found) -> bool:
    """Counts and texts must be equal. Decimals may differ by 0.003 or, when they are large, by 0.3%."""
    if type(saved) is not type(found):
        return False
    if isinstance(saved, float):
        return found == pytest.approx(saved, rel=0.003, abs=0.003)
    return saved == found


def flat(value, name="") -> dict:
    if isinstance(value, dict):
        return {k: v for key, item in value.items() for k, v in flat(item, f"{name}/{key}").items()}
    if isinstance(value, list):
        return {k: v for i, item in enumerate(value) for k, v in flat(item, f"{name}/{i}").items()}
    return {name: value}
