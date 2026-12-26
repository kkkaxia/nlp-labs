"""Probabilities counted by hand and a language whose probabilities are known."""

import math

import numpy as np
import pytest

from nlplabs.ngrams import END, START, KnownLanguage, Mixture, NGram, perplexity

SENTENCES = [["a", "b"], ["a", "c"], ["a", "b", "c"]]
COIN = KnownLanguage({START: {"x": 0.25, "y": 0.75}, "x": {"y": 0.5, END: 0.5}, "y": {END: 1.0}})


def test_probabilities_counted_by_hand():
    model = NGram(SENTENCES, 2)
    assert model.probability(START, "a") == 1
    assert model.probability("a", "b") == pytest.approx(2 / 3)
    assert model.probability("b", END) == pytest.approx(1 / 2)
    assert model.probability("c", "a") == 0
    assert model.log2(["a", "c"]) == pytest.approx(math.log2(1 / 3))
    assert model.log2(["b"]) == -math.inf


def test_smoothing_counted_by_hand():
    # after "a": b twice, c once, 4 words in the vocabulary (a, b, c, end)
    assert NGram(SENTENCES, 2, k=1).probability("a", "b") == pytest.approx(3 / 7)
    assert NGram(SENTENCES, 2, k=0.5).probability("a", "a") == pytest.approx(0.5 / 5)


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("k", [0.01, 1])
def test_probabilities_of_the_next_word_sum_to_one(n, k):
    model = NGram(SENTENCES, n, k)
    contexts = list(model.contexts) + [("never", "seen")[: n - 1]]
    for context in contexts:
        assert sum(model.probability(*context, word) for word in model.words) == pytest.approx(1)


def test_perplexity_of_a_fair_choice_is_the_number_of_options():
    model = NGram([["a"], ["b"], ["c"], ["d"]], 2)  # four equal first words, then always the end
    assert perplexity(model, [["a"], ["b"]]) == pytest.approx(math.sqrt(4))


def test_the_known_language_is_a_language():
    for following in COIN.table.values():
        assert sum(following.values()) == pytest.approx(1)


def test_counting_finds_the_known_probabilities():
    model = NGram(COIN.sample(20000, np.random.default_rng(0)), 2)
    for before, following in COIN.table.items():
        for word, truth in following.items():
            assert model.probability(before, word) == pytest.approx(truth, abs=0.01)


def test_no_model_beats_the_true_probabilities():
    test = COIN.sample(20000, np.random.default_rng(1))
    for size in (20, 200, 2000):
        assert perplexity(NGram(COIN.sample(size, np.random.default_rng(2)), 2, 0.1), test) > COIN.perplexity(test)


def test_a_mixture_is_not_worse_than_its_parts_on_the_sentences_it_was_tuned_on():
    rng = np.random.default_rng(3)
    training, tuning = COIN.sample(50, rng), COIN.sample(500, rng)
    parts = [NGram(training, n, 0.1) for n in (1, 2, 3)]
    mixture = Mixture(parts, tuning)
    assert mixture.weights.sum() == pytest.approx(1)
    assert mixture.perplexity(tuning) <= 1.005 * min(perplexity(part, tuning) for part in parts)
