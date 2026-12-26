# Lab 1: tokens

Splitting a text into whole words, byte pair encoding without a library, and three encoders used by large models.

![Bars with the number of Polish tokens for one English token in five encoders, and one Polish word cut into tokens by each of them](figure.png)

## What came out

- A list of whole words cannot give a new text back. In six articles that were not used to build it, 29% of the English words and 43% of the
  Polish ones are unknown. Byte pair encoding returns every text exactly, because every single byte is a token too.
- The declaration takes about 1520 tokens in English with each of the three ready encoders. In Polish it takes 4642 with GPT-2, 3204 with
  cl100k and 2673 with o200k.
- The training text decides, not the language. An encoder trained here on the Polish articles needs 911 tokens for the six new Polish
  articles. One trained on the English articles needs 896 for the English ones and 2098 for the Polish ones.

## Code

[`src/nlplabs/tokens.py`](../../src/nlplabs/tokens.py), run with `python labs/01_tokens/run.py`. The first run downloads the three ready
encoders (5 MB).

`BytePairEncoder` starts from bytes and joins the most frequent pair of neighbours, 600 times here. A space belongs to the word after it, so
joining the tokens gives the text back without any rules for spaces.
