# Lab 4: sentiment

Is a sentence from a review positive or negative? Naive Bayes and nearest neighbours, both written without a library, on 3000 labelled
sentences about products, films and restaurants.

![Accuracy of naive Bayes trained on one site and tested on another, and accuracy of five methods with intervals](figure.png)

## What came out

| Method | Accuracy | 95% interval |
|---|---:|---:|
| naive Bayes | 82.0% | 80.6 to 83.3 |
| naive Bayes, words after "not" marked | 82.5% | 81.2 to 83.9 |
| 1 neighbour | 75.5% | 74.0 to 77.0 |
| 9 neighbours | 78.7% | 77.1 to 80.1 |
| 15 neighbours | 79.1% | 77.6 to 80.5 |
| 25 neighbours | 78.7% | 77.2 to 80.2 |

- Marking the words after "not" changes accuracy by 0.5 points, with an interval from -0.8 to 1.8. This is within noise.
- A model from another site is 6 to 15 points worse than one trained on the tested site. Film reviews are the hardest target: 69% after training on products, 67% after
  training on restaurants, 83% after training on other film reviews.
- The strongest words are easy to read: poor, bad, horrible, slow, worst on one side, excellent, wonderful, delicious, loved, awesome on
  the other.

## Code

[`src/nlplabs/sentiment.py`](../../src/nlplabs/sentiment.py), run with `python labs/04_sentiment/run.py`.

The methods in the table and the diagonal of the picture come from ten-fold cross-validation, the other six values from a model trained on
one whole site. The tests compare both methods with scikit-learn: the same answers of naive Bayes and
the same similarities between sentences.
