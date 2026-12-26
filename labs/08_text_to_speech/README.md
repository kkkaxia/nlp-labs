# Lab 8: speech synthesis

From a spectrogram back to sound, and what a question mark does to a synthetic voice.

![Wrong words after rebuilding the sound with more rounds of Griffin-Lim and with fewer mel bands, and the pitch of one Polish sentence with two endings](figure.png)

## What came out

A spectrogram says how loud every frequency is, but not how its waves are shifted (the phase). A synthesiser that produces a spectrogram has
to guess the phase before anyone can hear it. Here the phase of 100 recordings was thrown away, the sound was rebuilt, and wav2vec 2.0 read
the words back.

| Sound | Wrong words |
|---|---:|
| original | 3.6% |
| random phase | 7.0% |
| Griffin-Lim, 1 round | 5.3% |
| Griffin-Lim, 16 rounds | 4.5% |
| Griffin-Lim, 64 rounds | 4.5% |
| 80 mel bands, 32 rounds | 4.4% |
| 20 mel bands, 32 rounds | 5.4% |
| 10 mel bands, 32 rounds | 8.7% |
| 5 mel bands, 32 rounds | 39.0% |

- Even with a random phase 93% of the words can be read. After 16 rounds of Griffin-Lim the words get no better, although the spectrogram
  still comes closer to the wanted one.
- Twenty mel bands in place of 513 frequencies cost one word in a hundred compared with eighty bands. With five bands 39% of the words are
  wrong.

Four Polish sentences were spoken by a ready voice with three endings, eight times each. The change is the mean pitch of the last quarter of a
second of voice minus the half second before it.

| Ending | Change of pitch, semitones | Went up |
|---|---:|---:|
| `.` | -2.7 | 0 of 32 |
| `?` | 0.0 | 16 of 32 |
| `?!` | -2.3 | 0 of 32 |

- At the end of a statement the pitch falls by 2.7 semitones. At the end of a question it stays level on average, because half of the questions
  rise and half fall. The picture shows the first sentence, which rises as a question.
- With `?!` the pitch falls almost as in a statement, so the end no longer marks a question.

## Code

[`src/nlplabs/voice.py`](../../src/nlplabs/voice.py), run with `python labs/08_text_to_speech/run.py` after `pip install -e ".[voice]"`. It takes
about 15 minutes on two processor cores.

The voice is `mai_female/vits` from Coqui TTS. The tests rebuild a tone from its full spectrum exactly, check that more rounds find a better
phase, and measure a rise of known size.
