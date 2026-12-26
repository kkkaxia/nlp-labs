"""Small examples worked out by hand and a comparison with scikit-learn."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from nlplabs.sentiment import NaiveBayes, NearestNeighbours, folds, interval, read, words

DATA = Path(__file__).parents[1] / "data" / "sentiment.tsv"


@pytest.fixture(scope="module")
def reviews():
    rows = [row for site in read(DATA).values() for row in site[::5]]
    return [words(text) for text, _ in rows], [label for _, label in rows]


def test_negation_ends_at_a_comma():
    assert words("Not good, but cheap", mark_negation=True) == ["not", "not_good", "but", "cheap"]
    assert words("It doesn't work.", mark_negation=True) == ["it", "doesn't", "not_work"]
    assert words("Not good, but cheap") == ["not", "good", "but", "cheap"]


def test_bayes_worked_out_by_hand():
    model = NaiveBayes([["good", "good"], ["bad"], ["good", "bad"]], [1, 0, 1])
    # class 1: good 3, bad 1, two words known, so P(good | 1) = (3 + 1) / (4 + 2)
    assert model.weight[1]["good"] == pytest.approx(np.log(4 / 6))
    assert model.weight[0]["good"] == pytest.approx(np.log(1 / 3))
    assert model.prior[1] == pytest.approx(np.log(2 / 3))
    assert model.predict([["good"], ["bad", "bad"], ["unknown"]]) == [1, 0, 1]


def test_bayes_agrees_with_scikit_learn(reviews):
    texts, labels = reviews
    counter = CountVectorizer(analyzer=lambda text: text)
    theirs = MultinomialNB().fit(counter.fit_transform(texts[::2]), labels[::2])
    ours = NaiveBayes(texts[::2], labels[::2])
    assert ours.predict(texts[1::2]) == theirs.predict(counter.transform(texts[1::2])).tolist()


def test_similarities_agree_with_scikit_learn(reviews):
    texts, labels = reviews
    vectors = TfidfVectorizer(analyzer=lambda text: text)
    training = vectors.fit_transform(texts[::2])
    theirs = (vectors.transform(texts[1::2]) @ training.T).toarray()
    np.testing.assert_allclose(NearestNeighbours(texts[::2], labels[::2]).similarity(texts[1::2]), theirs, atol=1e-12)


def test_the_nearest_neighbour_of_a_known_text_is_that_text():
    texts = [["good", "food"], ["bad", "food"], ["slow"]]
    model = NearestNeighbours(texts, [1, 0, 0])
    assert model.predict(texts) == [1, 0, 0]
    assert np.diag(model.similarity(texts)) == pytest.approx(1)


def test_every_text_is_tested_once():
    parts = folds(103, 10)
    assert sorted(np.concatenate(parts)) == list(range(103))


def test_the_interval_covers_the_truth_about_95_times_in_100():
    rng = np.random.default_rng(5)
    covered = 0
    for i in range(200):
        low, high = interval(rng.random(400) < 0.8, seed=i, repeats=400)
        covered += low <= 0.8 <= high
    assert 180 <= covered <= 198
