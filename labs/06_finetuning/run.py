"""Lab 6: a small language model learns to turn log entries into JSON.

python labs/06_finetuning/run.py         # downloads a model (1 GB), about 35 minutes on two processor cores
python labs/06_finetuning/run.py draw    # only the figure, from the saved numbers
"""

import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nlplabs import finetuning as ft
from nlplabs import report
from nlplabs import style as kz

HERE = Path(__file__).parent
KNOWN = [name for name in ft.LAYOUTS if name != "tagged"]
TRAINING, TEST, EPOCHS = 160, 60, 2
TRAININGS = {"lora": False, "lora_times": True}  # are the times written in three ways?
METHODS = {
    "instruction": "instruction only",
    "examples": "instruction and 3 examples",
    "lora": "LoRA",
    "lora_times": "LoRA, time written in 3 ways",
}


def measure() -> dict:
    tokenizer = AutoTokenizer.from_pretrained(ft.MODEL, revision=ft.REVISION)
    model = AutoModelForCausalLM.from_pretrained(ft.MODEL, revision=ft.REVISION, dtype=torch.float32)
    tests = {"known_layouts": ft.entries(KNOWN, TEST, seed=2), "new_layout": ft.entries(["tagged"], TEST, seed=3)}
    results = {}

    examples = ft.entries(KNOWN, 3, seed=4, services=ft.TRAINING_SERVICES)
    for name, shown in {"instruction": None, "examples": examples}.items():
        results[name] = {part: test(model, tokenizer, sample, shown) for part, sample in tests.items()}

    ft.add_lora(model)
    trained, every = ft.trainable(model)
    for name, vary_time in TRAININGS.items():
        torch.manual_seed(1)
        ft.forget(model)
        training = ft.entries(KNOWN, TRAINING, seed=1, services=ft.TRAINING_SERVICES, vary_time=vary_time)
        history = ft.train(model, tokenizer, training, EPOCHS)
        results[name] = {part: test(model, tokenizer, sample) for part, sample in tests.items()}
        results[name]["training_error"] = history
    return {
        "model": f"{ft.MODEL} at {ft.REVISION[:7]}",
        "trained_parameters": trained,
        "all_parameters": every,
        "training_entries": TRAINING,
        "test_entries_of_each_kind": TEST,
        **results,
    }


def test(model, tokenizer, sample: list, shown: list | None = None) -> dict:
    """Share of entries with every field right, share of valid JSON, the same for single fields, and the mistakes."""
    replies = ft.answer(model, tokenizer, [text for text, _ in sample], shown)
    marks = [ft.right_fields(reply, truth) for reply, (_, truth) in zip(replies, sample, strict=True)]
    mistakes = Counter(
        (field, kind(truth[field]), kind((ft.read_json(reply) or {}).get(field)))
        for reply, mark, (_, truth) in zip(replies, marks, sample, strict=True)
        for field in ft.FIELDS
        if not mark[field]
    )
    return {
        "valid_json": sum(ft.read_json(reply) is not None for reply in replies) / len(replies),
        "all_fields_right": sum(all(mark.values()) for mark in marks) / len(marks),
        "right": {field: sum(mark[field] for mark in marks) / len(marks) for field in ft.FIELDS},
        "mistakes": [[*what, count] for what, count in mistakes.most_common(8)],
        "examples": [[text, reply] for (text, _), reply in list(zip(sample, replies, strict=True))[:3]],
    }


def kind(value) -> str:
    """The value with every digit replaced by 0, so that mistakes of one kind are counted together."""
    return re.sub(r"\d", "0", str(value))


def draw(saved: dict) -> None:
    kz.use()
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), gridspec_kw={"wspace": 0.12, "width_ratios": [1, 1, 1.1]})
    parts = {"known_layouts": "layouts from training", "new_layout": "a new layout"}
    for ax, (part, title) in zip(axes, parts.items(), strict=False):
        shares = [saved[name][part]["all_fields_right"] * 100 for name in METHODS]
        kz.hbar(ax, METHODS.values(), shares, highlight=[METHODS["lora_times"]], fmt="{:.0f}")
        ax.set_xlim(0, 118)
        ax.set_title(f"{saved['test_entries_of_each_kind']} entries, {title}", loc="left", fontsize=11, color=kz.MUTED)
    axes[1].set_yticks([])

    for name, color, shift in zip(TRAININGS, (kz.QUIET, kz.SERIES[1]), (-0.2, 0.2), strict=True):
        shares = [saved[name]["new_layout"]["right"][field] * 100 for field in ft.FIELDS]
        places = [y + shift for y in range(len(shares))]
        axes[2].barh(places, shares, height=0.34, color=color)
        for y, share in zip(places, shares, strict=True):
            axes[2].text(share + 1.5, y, f"{share:.0f}", va="center_baseline", family=kz.MONO, fontsize=9)
    axes[2].set_yticks(range(len(ft.FIELDS)), ft.FIELDS, color=kz.INK)
    axes[2].invert_yaxis()
    axes[2].set(xlim=(0, 118), xticks=[])
    for side in ("left", "bottom"):
        axes[2].spines[side].set_visible(False)
    axes[2].set_title("a new layout, single fields after both trainings", loc="left", fontsize=11, color=kz.MUTED)
    kz.heading(
        fig,
        "Training with three ways of writing the time: 83% of a new layout right, not 0%",
        "Log entries turned into JSON with all five fields right, %. Generated entries, so the answers are known.",
        x=axes[0].get_position().x0,
        y=1.0,
    )
    kz.save(fig, HERE / "figure.png")


if __name__ == "__main__":
    report.run(HERE, measure, draw)
