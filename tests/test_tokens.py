"""Merges that can be worked out on paper, and texts that must come back unchanged."""

import random

import pytest

from nlplabs.tokens import BytePairEncoder, WordTokenizer, join


def test_merges_worked_out_by_hand():
    # chunks: set x1, " new" x2, " renew" x2, " reset" x1; "ew" and "ne" occur 4 times, "ew" is first in the alphabet
    encoder = BytePairEncoder("set new new renew reset renew", 5)
    assert [(a + b).decode() for a, b in encoder.merges] == ["ew", "new", " r", " re", " new"]
    assert encoder.split("renew") == [b"r", b"e", b"new"]
    assert encoder.split(" renew") == [b" re", b"new"]


def test_pairs_are_joined_from_left_to_right():
    assert join((b"a", b"a", b"a"), (b"a", b"a")) == (b"aa", b"a")


@pytest.mark.parametrize("text", ["", "   two  spaces\n", "zażółć gęślą jaźń", "kawa ☕ i 茶", "a.b,c!?"])
def test_every_text_comes_back_unchanged(text):
    encoder = BytePairEncoder("the cat sat on the mat", 20)
    assert encoder.decode(encoder.encode(text)) == text


def test_random_texts_come_back_unchanged():
    rng = random.Random(0)
    encoder = BytePairEncoder("ala ma kota, a kot ma alę", 30)
    for _ in range(200):
        text = "".join(rng.choice("abc ążź.,\n1€") for _ in range(rng.randint(0, 40)))
        assert encoder.decode(encoder.encode(text)) == text


def test_more_merges_never_give_more_tokens():
    text = "the cat sat on the mat and the dog sat on the cat"
    lengths = [len(BytePairEncoder(text, merges).encode(text)) for merges in range(12)]
    assert lengths == sorted(lengths, reverse=True)


def test_training_stops_when_nothing_is_left_to_join():
    assert len(BytePairEncoder("ab ab", 100).merges) == 2  # "ab", " ab"


def test_unknown_words_share_one_token():
    tokenizer = WordTokenizer("the cat sat.")
    assert tokenizer.encode("the dog sat.") == [tokenizer.ids["the"], 0, tokenizer.ids["sat"], tokenizer.ids["."]]
    assert tokenizer.decode(tokenizer.encode("the dog sat.")) == "the <unk> sat."
