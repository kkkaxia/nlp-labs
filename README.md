<a id="readme-top"></a>

<p align="right"><b>English</b> | <a href="README.pl.md">Polski</a></p>

<img src="docs/banner.png" alt="Banner with the title and a spectrogram of speech with the recognised letters above it" width="100%">

[![CI](https://img.shields.io/github/actions/workflow/status/kkkaxia/nlp-labs/ci.yml?style=for-the-badge&label=tests&color=1e2648)](https://github.com/kkkaxia/nlp-labs/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11+-1e2648?style=for-the-badge)
[![License: MIT](https://img.shields.io/badge/license-MIT-b5470f?style=for-the-badge)](LICENSE)

# Natural language processing labs

Eight labs, from splitting a text into tokens to recognising and producing speech. Byte pair encoding, n-grams, naive Bayes, attention, LoRA, error
rates and the Griffin-Lim algorithm are part of this code. Every lab checks its result against a known answer: a language with known
probabilities, generated tickets and logs, labelled reviews, translations and transcripts.

[Labs](#labs) | [Personal data](#hiding-personal-data) | [Speech](#speech-from-five-hours-of-recordings) | [Tokens](#tokens-in-one-animation) | [Misleading results](#results-that-looked-better-than-they-were) | [Run it](#run-it) | [Structure](#structure)

## Labs

<table>
<tr>
<td width="50%"><a href="labs/01_tokens/README.md"><img src="docs/cards/01_tokens.jpg" alt="One Polish word cut into 7 tokens by GPT-2 and into 5 by o200k" width="100%"></a><br><b><a href="labs/01_tokens/README.md">1. Tokens</a></b><br>The Universal Declaration of Human Rights takes 3.1 times more tokens in Polish than in English with GPT-2, and 1.8 times more with o200k.</td>
<td width="50%"><a href="labs/02_ngrams/README.md"><img src="docs/cards/02_ngrams.jpg" alt="Bars with the perplexity of 1, 2 and 3-gram models and of their mixture" width="100%"></a><br><b><a href="labs/02_ngrams/README.md">2. N-grams</a></b><br>A mixture of three models has perplexity 47, the best single one 59. On a small language with known probabilities the model reaches the best possible value.</td>
</tr>
<tr>
<td><a href="labs/03_entities/README.md"><img src="docs/cards/03_entities.jpg" alt="Letter to a service desk with the name and the address covered" width="100%"></a><br><b><a href="labs/03_entities/README.md">3. Personal data</a></b><br>A regular expression is perfect on forms and useless on letters. A conditional random field leaks something in 4% of the tickets once its training shows every layout and every abbreviation.</td>
<td><a href="labs/04_sentiment/README.md"><img src="docs/cards/04_sentiment.jpg" alt="Table with the accuracy of a model trained on one kind of reviews and tested on another" width="100%"></a><br><b><a href="labs/04_sentiment/README.md">4. Sentiment</a></b><br>Naive Bayes is right in 82% of new sentences. On reviews from another site it loses 6 to 15 points.</td>
</tr>
<tr>
<td><a href="labs/05_translation/README.md"><img src="docs/cards/05_translation.jpg" alt="Map of attention: Polish words in rows, the English words that the network looks at in columns" width="100%"></a><br><b><a href="labs/05_translation/README.md">5. Translation</a></b><br>On new sentences a network with attention scores 38 points of chrF, without it 30. On sentences from training both get over 20 points more.</td>
<td><a href="labs/06_finetuning/README.md"><img src="docs/cards/06_finetuning.jpg" alt="Bars: log entries in a new layout with all fields right, 0% with an instruction, 2% with three examples, 0% after training and 83% after training with more ways of writing the time" width="100%"></a><br><b><a href="labs/06_finetuning/README.md">6. Fine-tuning</a></b><br>After training on 160 log entries a small model reads every entry in the same layouts and none in a new one. When the training shows more ways of writing the time, it reads 83%.</td>
</tr>
<tr>
<td><a href="labs/07_speech_to_text/README.md"><img src="docs/cards/07_speech_to_text.jpg" alt="Spectrogram of two and a half seconds of speech with the recognised letters above it" width="100%"></a><br><b><a href="labs/07_speech_to_text/README.md">7. Speech recognition</a></b><br>Five hours of recordings and 2.3 million parameters: 32% of the characters are wrong, but 77% of the words. wav2vec 2.0, trained on 960 hours, gets about 4% of the words wrong.</td>
<td><a href="labs/08_text_to_speech/README.md"><img src="docs/cards/08_text_to_speech.jpg" alt="Pitch of one Polish sentence spoken as a statement and as a question" width="100%"></a><br><b><a href="labs/08_text_to_speech/README.md">8. Speech synthesis</a></b><br>Words stay readable when the phase is guessed and only 20 mel bands are left: 5.4% of them are read wrongly, 3.6% in the original. At the end of a statement the voice falls by 2.7 semitones, at the end of a question it stays level on average.</td>
</tr>
</table>

## Hiding personal data

Service tickets contain names and addresses. Before anyone else reads them, these words should disappear. The tickets are generated in three
layouts, so for every word it is known whether it is private.

<img src="labs/03_entities/figure.png" alt="Share of tickets without a leak for six methods on forms, letters and notes. The conditional random field trained on every layout and every abbreviation is the best: 100.0%, 95.3% and 91.3%" width="100%">

Trained on forms, a conditional random field (CRF) leaves nothing private in 77% of the letters. This does not look bad until the words hidden
without need are counted: 28% of those that are not private. With three layouts in training no word is hidden without need, but 45% of the letters
still leak something. The model mostly missed "al." and "pl.", avenue and square, because every street in training began with "ul.". With these
added, 40 of the 900 test tickets leak. What is left are first names and surnames that were not in training.

The notebook [`notebooks/tour.ipynb`](notebooks/tour.ipynb) goes through the same steps on single tickets.

## Speech from five hours of recordings

<img src="labs/07_speech_to_text/figure.png" alt="Spectrogram of a sentence with the letters heard by the network, and two lines: wrong words of this network and of wav2vec 2.0 with more and more noise" width="100%">

A network with 2.3 million parameters was trained for an hour and a half on two processor cores. In recordings of people whom it has never heard
32% of the characters are wrong, and 77% of the words, because one wrong letter spoils a word. In the picture the speaker says "there's a knocker
if none of em haven't twisted it off".

Both networks were compared on every fifth recording. wav2vec 2.0, trained on 960 hours instead of five, gets 4% of the words wrong there, and this
network 75%. When white noise is as loud as the voice, wav2vec 2.0 gets 92% of them wrong.

## Tokens in one animation

<img src="labs/01_tokens/merges.gif" alt="Animation: a Polish sentence cut into 84 tokens, the most frequent pairs of neighbours are joined and after 600 pairs 27 tokens are left" width="100%">

Byte pair encoding starts from single bytes and joins the most frequent pair of neighbours again and again. Article 1 of the declaration
begins with this sentence. At first it has 84 tokens. After 600 joined pairs, counted in the other 29 articles, 27 are left. Joining the tokens
gives the text back exactly, because nothing is thrown away.

## Results that looked better than they were

Several labs first gave a result that looked fine. A second measurement showed what it left out.

| Lab | What looked fine | What the second measurement showed |
|---|---|---|
| 2 | trigrams with add-one smoothing, the version from textbooks, run without any error | perplexity 795, and 200 for a model that ignores the context |
| 3 | 77% of letters without a leak | 28% of ordinary words hidden as well |
| 4 | 82% of sentences from the same sites judged correctly | 67% to 75% on another site |
| 5 | chrF 61 for sentences from training | 38 for new ones |
| 6 | after training all 60 log entries are read correctly | none of 60 in a new layout: every time keeps its letter T |
| 7 | a list of known words lowers the share of wrong words from 77% to 70% | wrong characters rise from 32% to 37%: the new words exist, but many are not the right ones |

## Run it

```bash
git clone https://github.com/kkkaxia/nlp-labs.git
cd nlp-labs
python3 -m venv .venv && source .venv/bin/activate   # Windows: py -m venv .venv, .venv\Scripts\activate
pip install -e ".[dev]"
python labs/03_entities/run.py
```

Every lab has its own `run.py`, which writes `figure.png` and `results.json` next to itself. Labs 1 to 4 take less than half a minute each. Labs 5
to 8 train networks or use large ones and took 15, 35, 100 and 15 minutes on two processor cores. Labs 6 and 7 need `pip install -e ".[models]"`,
lab 8 needs `pip install -e ".[voice]"`. With the word `draw` after the name of the script labs 5 to 8 only draw the figure again from the
saved numbers. The picture of lab 7 also needs a recording, so the first time it downloads a set of 120 MB.

Python 3.11 to 3.14 works, on a Mac only with Apple silicon, because PyTorch has no new builds for Intel. On Linux without a graphics card
`export PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu` before the installation gives a much smaller PyTorch.

Tests: `pytest`. They run labs 1 to 4 again, compare the numbers with the saved ones, and check the numbers in this file and on the lab pages.
`pytest --nbmake notebooks` runs the notebook.

## Structure

```text
labs/              one folder per lab: page, script, figure, numbers
notebooks/         tour.ipynb, personal data in single tickets step by step
src/nlplabs/
  tokens.py        list of whole words, byte pair encoding
  ngrams.py        smoothing, perplexity, mixture of models
  entities.py      generated tickets, regular expression, logistic regression, CRF
  sentiment.py     naive Bayes, nearest neighbours, cross-validation
  translation.py   LSTM with and without attention, chrF
  finetuning.py    generated log entries, LoRA
  speech.py        mel spectrogram, GRU with CTC, word and character error rates
  voice.py         Griffin-Lim, mel bands, melody of a sentence
data/              declaration, reviews, sentence pairs, sources and licences
tests/             texts, layers and sounds with known answers, numbers in the texts
```

## Limitations

- The networks in labs 5 and 7 are small and were trained on a processor. They show how a method works, not how well it can work.
- The tickets in lab 3 and the log entries in lab 6 are generated. Real ones have more layouts and more mistakes.
- In lab 8 a network reads the words back. A person may hear differences that it ignores.

## About

Coursework from Natural Language Processing (Przetwarzanie języka naturalnego) at Lublin University of Technology, autumn 2026. The notebooks prepared
for the course are in Polish and are not part of this repository. Texts, recordings and their licences are listed in
[`data/README.md`](data/README.md).

Contact: [mail@kkkaxia.com](mailto:mail@kkkaxia.com), [LinkedIn](https://www.linkedin.com/in/kateryna-zinchuk-951a0134a)

<p align="right">(<a href="#readme-top">back to top</a>)</p>
