"""LoRA without a library, and a task with known answers: turning a log entry into JSON."""

from __future__ import annotations

import json
import re

import numpy as np
import torch
from torch import nn

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"  # Apache-2.0
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"

FIELDS = ("time", "level", "service", "code", "seconds")
PROMPT = (
    "Turn the log entry into one JSON object with the keys time (YYYY-MM-DD HH:MM), level (error, warning or info), "
    "service, code (a number or null) and seconds (a number or null). Reply with the JSON only.\n\nLog: {entry}"
)
LEVELS = {
    "error": ("ERROR", "ERR", "błąd", "[E]"),
    "warning": ("WARNING", "WARN", "ostrzeżenie", "[W]"),
    "info": ("INFO", "info", "informacja", "[I]"),
}
SERVICES = "orders, payments, loyalty, menu-api, printer, stock, reports, login".split(", ")
TRAINING_SERVICES = [  # 40 other names, so that the model has to copy a name and cannot remember it
    name + ending
    for name in "auth, mail, cache, search, users, tables, coupons, gateway, invoices, backup".split(", ")
    for ending in ("", "-api", "-worker", "-2")
]
MESSAGES = (
    "timeout, connection lost, retry scheduled, card terminal not found, slow answer, queue is full, certificate "
    "expired, saved without changes"
).split(", ")
LAYOUTS = {
    "plain": "{iso} {level} {service}: {message}{code}{seconds}",
    "bars": "{service} | {level} | {dotted} | {message}{code}{seconds}",
    "sentence": "{dotted}, {service}, {level}: {message}{code}{seconds}",
    "tagged": "level={level} svc={service} ts={iso_t} msg='{message}'{code}{seconds}",  # used only in the test
}


TIMES = {
    "iso": "{year}-{month:02d}-{day:02d} {clock}",
    "dotted": "{day:02d}.{month:02d}.{year} {clock}",
    "iso_t": "{year}-{month:02d}-{day:02d}T{clock}",
}


def entry(layout: str, rng: np.random.Generator, services: list[str], way: str | None = None) -> tuple[str, dict]:
    """A random log entry and the JSON that should come out of it.

    Every layout writes the time in its own way, unless another way is given.
    """
    date = {"year": 2026, "month": int(rng.integers(1, 13)), "day": int(rng.integers(1, 29))}
    date["clock"] = f"{rng.integers(0, 24):02d}:{rng.integers(0, 60):02d}"
    times = {name: TIMES[way or name].format(**date) for name in TIMES}
    level = str(rng.choice(list(LEVELS)))
    code = int(rng.integers(100, 9999)) if rng.random() < 0.7 else None
    seconds = round(float(rng.uniform(0.1, 60)), 1) if rng.random() < 0.5 else None
    answer = {
        "time": TIMES["iso"].format(**date),
        "level": level,
        "service": str(rng.choice(services)),
        "code": code,
        "seconds": seconds,
    }
    text = LAYOUTS[layout].format(
        **times,
        level=rng.choice(LEVELS[level]),
        service=answer["service"],
        message=rng.choice(MESSAGES),
        code="" if code is None else rng.choice([f" (code {code})", f" E{code}", f" kod {code}"]),
        seconds="" if seconds is None else rng.choice([f" after {seconds} s", f", {seconds}s", f" po {seconds} s"]),
    )
    return text, answer


def entries(
    layouts: list[str], count: int, seed: int, services: list[str] = SERVICES, *, vary_time: bool = False
) -> list[tuple[str, dict]]:
    """The layouts in turn. With vary_time all of them write the time in three ways, everything else stays the same."""
    rng = np.random.default_rng(seed)
    ways = list(TIMES) if vary_time else [None]
    return [entry(layouts[i % len(layouts)], rng, services, ways[i // len(layouts) % len(ways)]) for i in range(count)]


def read_json(reply: str) -> dict | None:
    """The first JSON object in a reply, also when the model wrapped it in a code block or a sentence."""
    match = re.search(r"\{.*?\}", reply, re.DOTALL)
    try:
        found = json.loads(match.group()) if match else None
    except json.JSONDecodeError:
        return None
    return found if isinstance(found, dict) else None


def right_fields(reply: str, answer: dict) -> dict[str, bool]:
    """Which fields agree with the known answer, in value and in type."""
    found = read_json(reply) or {}
    return {
        name: name in found and type(found[name]) is type(answer[name]) and found[name] == answer[name]
        for name in FIELDS
    }


class LoRA(nn.Module):
    """A frozen linear layer plus a trained correction B A, where A and B are narrow matrices."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: int = 16):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.a = nn.Parameter(torch.empty(rank, base.in_features))
        self.b = nn.Parameter(torch.empty(base.out_features, rank))
        self.scale = alpha / rank
        self.forget()

    def forget(self) -> None:
        """Start again: B is zero, so the layer works as it did before any training."""
        nn.init.kaiming_uniform_(self.a, a=5**0.5)  # small numbers, as in the original LoRA code
        nn.init.zeros_(self.b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * (x @ self.a.T @ self.b.T)


def add_lora(model: nn.Module, names: tuple[str, ...] = ("q_proj", "v_proj"), rank: int = 8) -> nn.Module:
    """Freeze the model and put LoRA on the chosen layers; only the corrections are trained."""
    model.requires_grad_(False)
    for parent in list(model.modules()):
        for name, layer in list(parent.named_children()):
            if name in names and isinstance(layer, nn.Linear):
                setattr(parent, name, LoRA(layer, rank))
    return model


def forget(model: nn.Module) -> None:
    """Remove everything that was trained; the downloaded weights were never changed."""
    for layer in model.modules():
        if isinstance(layer, LoRA):
            layer.forget()


def trainable(model: nn.Module) -> tuple[int, int]:
    """Number of trained parameters and of all parameters."""
    sizes = [(p.numel(), p.requires_grad) for p in model.parameters()]
    return sum(n for n, on in sizes if on), sum(n for n, _ in sizes)


def chat(tokenizer, text: str, examples: list[tuple[str, dict]] | None = None) -> str:
    """The question for the model; examples are earlier questions with the right answers."""
    messages = []
    for shown, right in examples or []:
        messages += [
            {"role": "user", "content": PROMPT.format(entry=shown)},
            {"role": "assistant", "content": json.dumps(right)},
        ]
    messages.append({"role": "user", "content": PROMPT.format(entry=text)})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def train(model, tokenizer, examples: list, epochs: int, *, size: int = 4, rate: float = 1e-3) -> list[float]:
    """The error counts only the answer, not the prompt; returns the error of every step.

    The rate grows during the first tenth of the steps and then falls to zero.
    """
    rows = []
    for text, answer in examples:
        prompt = tokenizer(chat(tokenizer, text), add_special_tokens=False).input_ids
        reply = tokenizer(json.dumps(answer) + tokenizer.eos_token, add_special_tokens=False).input_ids
        rows.append((prompt + reply, [-100] * len(prompt) + reply))
    corrections = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(corrections, rate)
    steps = epochs * -(-len(rows) // size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, rate, total_steps=steps, pct_start=0.1)
    history = []
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(rows)).tolist()
        for i in range(0, len(order), size):
            chosen = [rows[j] for j in order[i : i + size]]
            ids, labels = (
                nn.utils.rnn.pad_sequence([torch.tensor(row[k]) for row in chosen], batch_first=True, padding_value=pad)
                for k, pad in ((0, tokenizer.pad_token_id), (1, -100))
            )
            mask = (torch.arange(ids.shape[1]) < torch.tensor([[len(row[0])] for row in chosen])).long()
            states = model.model(input_ids=ids, attention_mask=mask).last_hidden_state
            counted = labels[:, 1:] != -100  # only the answer needs the scores of all 150 000 tokens, this saves memory
            loss = nn.functional.cross_entropy(model.lm_head(states[:, :-1][counted]), labels[:, 1:][counted])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(corrections, 1.0)
            optimizer.step()
            schedule.step()
            history.append(loss.item())
            print(f"step {len(history)}: {history[-1]:.3f}", flush=True)
    model.eval()
    return history


@torch.no_grad()
def answer(
    model, tokenizer, texts: list[str], examples: list | None = None, size: int = 10, longest: int = 90
) -> list[str]:
    """Replies without randomness, a few entries at a time."""
    tokenizer.padding_side = "left"
    replies = []
    for i in range(0, len(texts), size):
        prompts = [chat(tokenizer, text, examples) for text in texts[i : i + size]]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        out = model.generate(
            **inputs,
            max_new_tokens=longest,
            do_sample=False,
            repetition_penalty=1.0,  # the model comes with 1.1, which makes copying from the question harder
            pad_token_id=tokenizer.pad_token_id,
        )
        replies += tokenizer.batch_decode(out[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)
    return replies
