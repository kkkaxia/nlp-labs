# Lab 5: translation

English to Polish with two recurrent networks, with and without attention, trained on 28 384 pairs of sentences from Tatoeba.

![Quality of the translation for short and long sentences, seen in training and new, and a map of attention for one sentence](figure.png)

## What came out

| Network | chrF, new sentences | chrF, sentences from training | New ones exactly right |
|---|---:|---:|---:|
| without attention | 30.2 | 53.6 | 3.5% |
| with attention | 37.7 | 61.4 | 7.0% |

chrF compares pieces of one to six letters with a correct translation, from 0 to 100. A right word with a wrong ending gets most of the points,
which suits Polish.

- Attention adds 7.5 points on new sentences.
- Sentences that the network saw in training score 23.7 points higher. A test on such sentences measures memory, not translation. A sentence
  is new only if none of its translations occurs in training either.
- Longer sentences are harder for both networks: from up to 4 words to 8 and more the score falls by 5.1 points with attention and by 4.3
  without it. Attention does not help more with the longer ones here.
- The map shows a new sentence that was translated exactly right. In Polish "teraz" (now) stands before "iść do domu" (go home). The network
  looks at "now", the last word, and then goes back to "home". For "iść" and "do" it looks mostly at the end mark, a place where the whole
  sentence has already been read. This happens for 41% of the words in new translations.
- 47% of the new translations contain `<unk>`, which stands for every word met fewer than two times in training. Without attention it is 58%.

## Code

[`src/nlplabs/translation.py`](../../src/nlplabs/translation.py), run with `python labs/05_translation/run.py`. Training takes about 15 minutes
on two processor cores.

An LSTM reads the English sentence in both directions, a second one writes the Polish words one by one. With attention it also gets a weighted
mean of the states of all English words. The tests compare chrF with `sacrebleu` and check that a small network can learn five sentences by
heart, that padding changes nothing, and that the network does not see the words it has not written yet.
