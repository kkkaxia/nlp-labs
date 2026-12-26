"""Lab 8: from a spectrogram back to sound, and what a question mark does to the voice.

python labs/08_text_to_speech/run.py         # needs pip install -e ".[voice]", about 15 minutes on two processor cores
python labs/08_text_to_speech/run.py draw    # only the figure, from the saved numbers
"""

import contextlib
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from nlplabs import report
from nlplabs import style as kz
from nlplabs.speech import Ready, corpus, error_rates, load
from nlplabs.voice import griffin_lim, melody, mismatch, rise_at_the_end, spectrum, through_mel

HERE = Path(__file__).parent
RECORDINGS = 100
ROUNDS = (0, 1, 4, 16, 64)
BANDS = (80, 40, 20, 10, 5)
VOICE = "tts_models/pl/mai_female/vits"
SENTENCES = (
    "Idziemy dzisiaj do kina",
    "Film zaczyna się o ósmej",
    "Kawa jest już gotowa",
    "Tom kupił bilety na koncert",
)
ENDINGS = {"statement": ".", "question": "?", "both marks": "?!"}
DRAWS = 8


def measure() -> dict:
    recordings = corpus("dev-clean-2")
    sample = recordings[:: len(recordings) // RECORDINGS][:RECORDINGS]
    waves, truths = [load(path) for path, _ in sample], [text for _, text in sample]
    read = Ready().read
    rises, tracks = intonation()
    return {
        "recordings": len(waves),
        "original": error_rates([read(wave) for wave in waves], truths),
        "griffin_lim_rounds": {str(n): rebuilt(waves, truths, read, rounds=n) for n in ROUNDS},
        "mel_bands_with_32_rounds": {str(n): rebuilt(waves, truths, read, bands=n) for n in BANDS},
        "rise_at_the_end_in_semitones": rises,
        "melodies": tracks,
    }


def rebuilt(waves: list, truths: list[str], read, *, rounds: int = 32, bands: int | None = None) -> dict[str, float]:
    """Throw the phase away, optionally squeeze the spectrogram, make sound again and read it."""
    texts, distances = [], []
    for wave in waves:
        magnitude = spectrum(wave).abs()
        wanted = through_mel(magnitude, bands) if bands else magnitude
        sound = griffin_lim(wanted, rounds, len(wave))
        distances.append(mismatch(sound, wanted))
        texts.append(read(sound))
    return {**error_rates(texts, truths), "mismatch_db": float(np.mean(distances))}


def intonation() -> tuple[dict, dict]:
    """The same words with three endings; the voice draws a new melody every time."""
    from TTS.api import TTS

    with contextlib.redirect_stdout(io.StringIO()):
        voice = TTS(model_name=VOICE, progress_bar=False)
    rate = voice.synthesizer.output_sample_rate
    rises, tracks = {}, {}
    for kind, ending in ENDINGS.items():
        found = []
        for sentence in SENTENCES:
            for draw_number in range(DRAWS):
                torch.manual_seed(draw_number)
                with contextlib.redirect_stdout(io.StringIO()):
                    wave = np.array(voice.tts(sentence + ending), dtype=np.float32)
                track = melody(wave, rate)
                found.append(rise_at_the_end(track))
                tracks.setdefault(kind, [None if np.isnan(value) else float(value) for value in track])
        rises[kind] = {
            "mean": float(np.mean(found)),
            "went_up": sum(x > 0 for x in found),
            "of": len(found),
            "by_sentence": np.reshape(found, (len(SENTENCES), DRAWS)).mean(axis=1).tolist(),
        }
    return rises, tracks


def draw(saved: dict) -> None:
    kz.use()
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(12.5, 4.2), gridspec_kw={"wspace": 0.34})
    for ax, key, title in (
        (left, "griffin_lim_rounds", "rounds of Griffin-Lim"),
        (middle, "mel_bands_with_32_rounds", "mel bands kept"),
    ):
        row = saved[key]
        ax.plot(range(len(row)), [rates["wer"] * 100 for rates in row.values()], "o-", color=kz.SERIES[0])
        ax.axhline(saved["original"]["wer"] * 100, color=kz.INK, linewidth=0.9, linestyle=(0, (4, 3)))
        ax.set_xticks(range(len(row)), row, color=kz.INK)
        ax.set(xlabel=title, ylabel="wrong words, %", ylim=(0, None))
        ax.grid(axis="y")
    for (kind, track), color in list(zip(saved["melodies"].items(), kz.SERIES, strict=False))[:2]:
        track = np.array([np.nan if value is None else value for value in track])
        times = np.arange(len(track)) * 0.0116
        right.plot(times - times[~np.isnan(track)].max(), track, ".", color=color, markersize=5, label=kind)
    right.set(xlabel="seconds before the end", ylabel="pitch, semitones above 100 Hz", xlim=(-1.3, 0.05))
    right.legend(loc="lower left", handletextpad=0.1)
    kz.heading(
        fig,
        "Words stay readable with a guessed phase and 20 mel bands, not with 5",
        "Words are read back by wav2vec 2.0. Dashed line: the original sound. Right: one Polish sentence, two endings.",
        x=left.get_position().x0,
        y=0.96,
    )
    kz.save(fig, HERE / "figure.png")


if __name__ == "__main__":
    report.run(HERE, measure, draw)
