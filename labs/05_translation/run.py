"""Lab 5: English to Polish with recurrent networks, with and without attention.

python labs/05_translation/run.py    # trains two networks, about 15 minutes on two processor cores

The trained networks are kept in ~/.cache/nlplabs, so the next run only measures and draws.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from nlplabs import report
from nlplabs import style as kz
from nlplabs.translation import PAD, START, Translator, Vocabulary, chrf, read, split, to_text, tokenize, train

HERE = Path(__file__).parent
HELD_OUT, EPOCHS = 1500, 12
NETWORKS = {"without attention": False, "with attention": True}
LENGTHS = {"up to 4": (1, 4), "5 to 7": (5, 7), "8 and more": (8, 99)}
SHOWN = "I really want to go home now."  # one of the new sentences that were translated exactly right


def measure() -> dict:
    training, test = split(read(report.DATA / "tatoeba_en_pl.tsv.gz"), HELD_OUT)
    english, polish = (Vocabulary([tokenize(pair[side]) for pair in training]) for side in (0, 1))
    # as many sentences from training as from the test, to see how much was learned by heart
    samples = {"seen": grouped(training)[:HELD_OUT], "new": grouped(test)}

    models, results = {}, {}
    for name, attention in NETWORKS.items():
        models[name], history = trained(name, attention, training, english, polish)
        results[name.replace(" ", "_")] = {
            "parameters": sum(p.numel() for p in models[name].parameters()),
            "training_error": history,
            **{part: evaluate(models[name], sample, english, polish) for part, sample in samples.items()},
        }
    return {
        "training_pairs": len(training),
        "new_sentences": len(samples["new"]),
        "vocabulary": {"english": len(english), "polish": len(polish)},
        **results,
        "attention": look(models["with attention"], SHOWN, english, polish),
        "words_written_looking_at_the_end_mark": looks_at_the_end(models["with attention"], test, english, polish),
    }


def trained(name: str, attention: bool, pairs: list, english: Vocabulary, polish: Vocabulary):
    """The network and the error of every epoch, from the last run or from a new training."""
    torch.manual_seed(1)
    model = Translator(len(english), len(polish), attention=attention)
    file = report.CACHE / f"translator_{name.replace(' ', '_')}.pt"
    if not file.exists():
        encoded = [(english.encode(tokenize(a)), polish.encode(tokenize(b))) for a, b in pairs]
        history = train(model, encoded, EPOCHS)
        file.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"weights": model.state_dict(), "history": history}, file)
    kept = torch.load(file)
    model.load_state_dict(kept["weights"])
    return model.eval(), kept["history"]


def grouped(pairs: list[tuple[str, str]]) -> list[tuple[str, list[str]]]:
    """Every English sentence with all its Polish translations."""
    groups: dict[str, list[str]] = {}
    for source, target in pairs:
        groups.setdefault(source, []).append(target)
    return list(groups.items())


def evaluate(model: Translator, sample: list, english: Vocabulary, polish: Vocabulary) -> dict:
    guesses = []
    for i in range(0, len(sample), 100):
        ids = [english.encode(tokenize(source)) for source, _ in sample[i : i + 100]]
        batch = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=PAD)
        guesses += to_text(model.translate(batch), polish)
    truths = [[" ".join(tokenize(target)) for target in targets] for _, targets in sample]
    scores = np.array([chrf(guess, truth) for guess, truth in zip(guesses, truths, strict=True)])
    lengths = np.array([sum(word[0].isalnum() for word in tokenize(source)) for source, _ in sample])
    groups = {name: (lengths >= low) & (lengths <= high) for name, (low, high) in LENGTHS.items()}
    return {
        "chrf": scores.mean(),
        "exactly_right": float(np.mean([guess in truth for guess, truth in zip(guesses, truths, strict=True)])),
        "with_an_unknown_word": float(np.mean(["<unk>" in guess for guess in guesses])),
        "chrf_by_length": {name: scores[chosen].mean() for name, chosen in groups.items()},
        "sentences_by_length": {name: int(chosen.sum()) for name, chosen in groups.items()},
        "examples": [[sample[i][0], guesses[i], truths[i][0]] for i in range(0, 100, 10)],
    }


@torch.no_grad()
def look(model: Translator, sentence: str, english: Vocabulary, polish: Vocabulary) -> dict:
    """Which English words the network looks at before every Polish word."""
    words = tokenize(sentence)
    source = english.encode(words)[None]
    target = model.translate(source)
    states, memory = model.encode(source)
    shifted = torch.cat([torch.tensor([[START]]), target[:, :-1]], dim=1)
    weights = model.decode(shifted, states, source == PAD, memory)[2][0]
    return {
        "english": [*words, "end"],
        "polish": [*to_text(target, polish)[0].split(), "end"],
        "weights": weights.tolist(),
    }


def looks_at_the_end(model: Translator, pairs: list, english: Vocabulary, polish: Vocabulary) -> float:
    """Share of the Polish words, without punctuation, for which the end mark has the largest weight."""
    found = []
    for sentence, _ in grouped(pairs):
        seen = look(model, sentence, english, polish)
        for word, row in zip(seen["polish"][:-1], seen["weights"], strict=False):
            if word[0].isalnum() or word == "<unk>":
                found.append(int(np.argmax(row)) == len(row) - 1)
    return float(np.mean(found))


def draw(saved: dict) -> None:
    kz.use()
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 5), gridspec_kw={"wspace": 0.3, "width_ratios": [1, 1.1]})
    for name, color in zip(NETWORKS, kz.SERIES, strict=False):
        for part, style in (("seen", (0, (4, 3))), ("new", "-")):
            row = saved[name.replace(" ", "_")][part]["chrf_by_length"]
            values = [row[label] * 100 for label in LENGTHS]
            left.plot(range(len(LENGTHS)), values, marker="o", linestyle=style, color=color)
            left.annotate(
                f"{name}, {part}",
                (len(LENGTHS) - 1, values[-1]),
                xytext=(10, 0),
                textcoords="offset points",
                va="center_baseline",
                fontsize=10,
            )
    left.set_xticks(range(len(LENGTHS)), LENGTHS, color=kz.INK)
    left.set(xlabel="English words in the sentence", ylabel="chrF, 0 to 100 (higher is better)", xlim=(-0.15, 3.1))
    left.grid(axis="y")

    seen = saved["attention"]
    right.imshow(np.array(seen["weights"]), cmap=kz.SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
    right.set_xticks(range(len(seen["english"])), seen["english"], color=kz.INK, fontsize=10)
    right.set_yticks(range(len(seen["polish"])), seen["polish"], color=kz.INK)
    for spine in right.spines.values():
        spine.set_visible(False)
    right.set_title("where the network looks before every Polish word (rows)", loc="left", fontsize=11, color=kz.MUTED)
    kz.heading(
        fig,
        "Attention adds 8 points, a sentence seen in training over 20",
        f"30 000 sentence pairs from Tatoeba. New: {saved['new_sentences']} English sentences not used in training.",
        x=left.get_position().x0,
        y=0.95,
    )
    kz.save(fig, HERE / "figure.png")


if __name__ == "__main__":
    report.run(HERE, measure, draw)
