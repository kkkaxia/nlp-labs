# Lab 2: n-grams

Probability of the next word, counted from sentences. First on a small language whose probabilities are known, then on English.

![Perplexity of bigram models falling to the best possible value, and perplexity of 1, 2 and 3-gram models of English for four strengths of smoothing](figure.png)

Perplexity says between how many equally likely words a model hesitates. Lower is better.

## What came out

- The small language has nine rows of fixed probabilities, so the best possible perplexity is known: 1.90. With k = 0.01 thirty sentences
  are enough to reach 1.95. With k = 1 it takes three hundred.
- Without smoothing one unseen pair of words makes a whole sentence impossible. This happens to 59% of new English sentences in the bigram
  model and to 89% in the trigram model.
- Adding one to every count, the version from textbooks, works badly for longer contexts. The trigram model then has perplexity 795, while
  a model that ignores the context has 200.
- A weighted mean of the three models reaches 47, better than any of them alone. The weights, 21%, 55% and 24%, are learned on 2000 separate
  sentences.

| k | 1-gram | 2-gram | 3-gram |
|---:|---:|---:|---:|
| 1 | 200 | 183 | 795 |
| 0.1 | 199 | 82 | 326 |
| 0.01 | 199 | 59 | 166 |
| 0.001 | 199 | 63 | 135 |

## Code

[`src/nlplabs/ngrams.py`](../../src/nlplabs/ngrams.py), run with `python labs/02_ngrams/run.py`.

The strength k was compared on the test sentences, so the best value in the table is slightly optimistic. The mixture does not use them.
Words seen only once in training count as one common word.
