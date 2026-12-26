"""Lab 7: recognising speech with a small network and CTC.

python labs/07_speech_to_text/run.py         # downloads 0.5 GB, trains for about 90 minutes on two processor cores
python labs/07_speech_to_text/run.py draw    # only the figure, from the saved numbers and one recording

The trained network is kept in ~/.cache/nlplabs, so the next run only measures and draws.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch

from nlplabs import report
from nlplabs import style as kz
from nlplabs.speech import (
    LETTERS,
    Listener,
    Ready,
    WordList,
    add_noise,
    corpus,
    error_rates,
    load,
    mel,
    spread,
    train,
)

HERE = Path(__file__).parent
EPOCHS = 20
NOISE = {"none": None, "20 dB": 20, "10 dB": 10, "5 dB": 5, "0 dB": 0}
SECONDS = 4  # length of the recording shown in the figure


def measure() -> dict:
    test = [(load(path), text) for path, text in corpus("dev-clean-2")]
    model, history = trained(test[::8])
    truths = [text for _, text in test]
    guesses = [model.read(mel(wave)) for wave, _ in test]
    known = WordList([text for _, text in corpus("train-clean-5")])

    readers = {"own": lambda wave: model.read(mel(wave)), "wav2vec": Ready().read}
    noise = {name: {} for name in readers}
    for label, snr in NOISE.items():
        generator = torch.Generator().manual_seed(0)
        waves = [wave if snr is None else add_noise(wave, snr, generator) for wave, _ in test[::5]]
        for name, read in readers.items():
            noise[name][label] = error_rates([read(wave) for wave in waves], truths[::5])

    shown = min(range(len(test)), key=lambda i: abs(len(test[i][0]) - SECONDS * 16000))
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "training": history,
        "test_recordings": len(test),
        "all_test_recordings": error_rates(guesses, truths),
        "with_a_word_list": {"words": len(known.counts), **error_rates([known.correct(g) for g in guesses], truths)},
        "noise_on_every_fifth_recording": noise,
        "examples": [[truths[i], guesses[i], known.correct(guesses[i])] for i in range(0, 1000, 200)],
        "shown": {"number": shown, "truth": truths[shown], "letters": letters(model, test[shown][0])},
    }


def trained(watched: list[tuple[torch.Tensor, str]]) -> tuple[Listener, list[dict]]:
    """The network and its history, from the last run or from a new training with recordings read after every epoch."""
    torch.manual_seed(1)
    model, file = Listener(), report.CACHE / "listener.pt"
    if not file.exists():
        torch.set_flush_denormal(True)  # very small numbers make the GRU several times slower on a processor
        data = [(mel(load(path)), text) for path, text in corpus("train-clean-5")]
        spectrograms, truths = [mel(wave) for wave, _ in watched], [text for _, text in watched]
        history = train(model, data, EPOCHS, lambda m: error_rates([m.read(x) for x in spectrograms], truths))
        torch.save({"weights": model.state_dict(), "history": history}, file)
    kept = torch.load(file)
    model.load_state_dict(kept["weights"])
    return model.eval(), kept["history"]


@torch.no_grad()
def letters(model: Listener, wave: torch.Tensor) -> list[list]:
    """Recognised letters with the second in which each of them appears; one step of the network is 20 ms."""
    best = model(mel(wave)[None])[0].argmax(dim=-1).tolist()
    return [
        [i / 50, LETTERS[now]]
        for i, (before, now) in enumerate(zip([0, *best], best, strict=False))
        if now not in (0, before)
    ]


def draw(saved: dict) -> None:
    kz.use()
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"wspace": 0.2, "width_ratios": [1.4, 1]})
    picture = mel(load(corpus("dev-clean-2")[saved["shown"]["number"]][0]))
    left.imshow(picture, origin="lower", aspect="auto", cmap="magma", extent=(0, picture.shape[1] / 100, 0, 80))
    seconds, found = zip(*saved["shown"]["letters"], strict=True)
    for second, place, letter in zip(seconds, spread(seconds, 0.075), found, strict=True):
        if letter != " ":
            left.plot([second, place], [80.7, 84], color=kz.MUTED, linewidth=0.7, clip_on=False)
            left.text(place, 84.6, letter, family=kz.MONO, fontsize=10.5, ha="center", va="bottom")
    left.set(xlabel=f"seconds; the speaker says: {saved['shown']['truth']}", yticks=[], ylim=(0, 80))
    for spine in left.spines.values():
        spine.set_visible(False)

    labels = {"own": ("own network, 5 hours", (-46, -27)), "wav2vec": ("wav2vec 2.0, 960 hours", (12, -14))}
    for (name, row), color in zip(saved["noise_on_every_fifth_recording"].items(), kz.SERIES, strict=False):
        values = [rates["wer"] * 100 for rates in row.values()]
        right.plot(range(len(NOISE)), values, "o-", color=color)
        label, offset = labels[name]
        right.annotate(label, (2, values[2]), xytext=offset, textcoords="offset points")
    right.set_xticks(range(len(NOISE)), NOISE, color=kz.INK)
    right.set(xlabel="white noise, signal to noise ratio", ylabel="wrong words (WER), %", ylim=(0, 108))
    right.grid(axis="y")
    wrong = {name: round(share * 100) for name, share in saved["all_test_recordings"].items()}
    kz.heading(
        fig,
        f"Five hours of recordings: {wrong['cer']}% of the characters are wrong and {wrong['wer']}% of the words",
        "Left: letters and the moments in which the network heard them. Right: speakers that were not in training.",
        x=left.get_position().x0,
        y=0.98,
    )
    kz.save(fig, HERE / "figure.png")


if __name__ == "__main__":
    report.run(HERE, measure, draw)
