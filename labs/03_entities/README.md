# Lab 3: hiding personal data

Service tickets in Polish, from which names and addresses should disappear before anyone else reads them. The tickets are generated, so for
every word it is known whether it is private.

![Share of tickets without a leak for six methods, tested on forms, letters and notes](figure.png)

## What came out

Tickets with no private word left. First names, surnames, streets, cities and brands in the test were not used in training.

| Method | Trained on | Form | Letter | Note |
|---|---|---:|---:|---:|
| regular expression | | 100.0% | 0.0% | 0.0% |
| logistic regression | forms | 42.7% | 0.0% | 9.0% |
| logistic regression | 3 layouts, al. and pl. | 78.0% | 56.7% | 64.0% |
| CRF | forms | 100.0% | 76.7% | 12.0% |
| CRF | 3 layouts | 100.0% | 55.0% | 87.3% |
| CRF | 3 layouts, al. and pl. | 100.0% | 95.3% | 91.3% |

- The regular expression knows where a form keeps the name. In a letter it finds nothing.
- Logistic regression and the CRF (conditional random field) get the same features. The CRF chooses the labels of a whole sentence together.
  On forms this is enough to hide every address as a whole.
- 76.7% on letters does not look bad, but that model also hides 27.7% of the words that are not private. A leak rate alone would not show it.
- With three layouts in training 45.0% of the letters still leaked something. Most of the missed words, checked on separate tickets, were the
  abbreviations "al." and "pl.": every street in training began with "ul.". Tickets with the other two cut this to 4.7%.
- 40 of the 900 test tickets still leak. What is left on separate tickets are first names and surnames, most often Stępień. No surname from
  training has this ending.

Punctuation marks are not counted in any of these numbers.

## Code

[`src/nlplabs/entities.py`](../../src/nlplabs/entities.py), run with `python labs/03_entities/run.py`. The notebook
[`tour.ipynb`](../../notebooks/tour.ipynb) shows the same steps on single tickets.

## Limitations

Three layouts and short lists of names are much simpler than real letters. The result shows how the methods differ, not how safe they are.
