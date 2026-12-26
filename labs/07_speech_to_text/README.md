# Lab 7: speech recognition

A small network trained on five hours of recordings, compared with wav2vec 2.0, which was trained on 960 hours. Both write letters with CTC.

![Spectrogram of a sentence with the letters heard by the network, and the wrong words of both networks with more and more noise](figure.png)

## What came out

All 1089 recordings of the test part were read. Their speakers do not occur in training.

| Reader | Wrong words (WER) | Wrong characters (CER) |
|---|---:|---:|
| own network | 77.2% | 31.7% |
| own network, unknown words replaced by known ones | 69.7% | 36.9% |

- One wrong letter spoils a word. "tom says thanks and looks at hilda and she blushes really" became "pomses fank a lutet helbhe and she bushe
  raly".
- The training texts have 7230 different words. When a word outside this list is replaced by the most similar one from it, fewer words are
  wrong, but more characters. The new words exist, but many are not the right ones: the same sentence begins with "horses bank a let here".

White noise was added to every fifth recording. The table shows wrong words.

| Signal to noise ratio | Own network | wav2vec 2.0 |
|---|---:|---:|
| no noise | 75.2% | 3.8% |
| 20 dB | 84.9% | 5.6% |
| 10 dB | 93.1% | 27.5% |
| 5 dB | 96.7% | 66.2% |
| 0 dB | 101.8% | 92.3% |

- wav2vec 2.0 hardly notices weak noise. When the noise is as loud as the voice (0 dB), it gets nearly every word wrong as well.
- More than 100% is possible, because words that nobody said count as mistakes too.

## Code

[`src/nlplabs/speech.py`](../../src/nlplabs/speech.py), run with `python labs/07_speech_to_text/run.py` after
`pip install -e ".[models]"`. It downloads Mini LibriSpeech (0.5 GB) and trains for about 90 minutes on two processor cores.

The network has 2.3 million parameters: two convolutions, a GRU that reads in both directions, and letters with CTC. During training random
stretches of every spectrogram are covered. The tests compare both error rates with `jiwer` and check the reading rules of CTC.

Every eighth test recording was also read after each epoch, only to watch the training. Nothing was chosen with these numbers.
