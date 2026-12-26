"""The score, the split and the networks on examples with known answers."""

import pytest
import torch

from nlplabs.translation import PAD, START, Translator, Vocabulary, chrf, split, to_text, tokenize, train


def test_chrf_of_equal_and_of_unrelated_sentences():
    assert chrf("kawa jest gorąca", ["kawa jest gorąca"]) == pytest.approx(1)
    assert chrf("abc", ["xyz"]) == 0
    assert chrf("", ["xyz"]) == 0


def test_chrf_worked_out_by_hand():
    # letters: 2 of 2 are right, 2 of 3 found; pairs: 1 of 1 is right, 1 of 2 found; the guess has no triples
    precision, recall = 1, (2 / 3 + 1 / 2) / 2
    assert chrf("ab", ["abc"]) == pytest.approx(5 * precision * recall / (4 * precision + recall))


def test_chrf_agrees_with_sacrebleu():
    sacrebleu = pytest.importorskip("sacrebleu")
    pairs = [
        ("tom lubi kawę .", "tom bardzo lubi kawę ."),
        ("nie wiem , gdzie jest dworzec .", "nie wiem , gdzie on mieszka ."),
        ("czy to twój pies ?", "to jest twój kot !"),
    ]
    for guess, truth in pairs:
        assert chrf(guess, [truth]) * 100 == pytest.approx(sacrebleu.sentence_chrf(guess, [truth]).score, abs=0.01)


def test_the_best_reference_counts():
    assert chrf("cześć", ["dzień dobry", "cześć"]) == pytest.approx(1)


def test_a_sentence_never_lands_in_both_parts():
    pairs = [(f"sentence {i // 3}", f"zdanie {i}") for i in range(300)]
    training, test = split(pairs, 20)
    assert not {a for a, _ in training} & {a for a, _ in test}
    assert len({a for a, _ in test}) == 20
    assert len(training) + len(test) == 300


def test_a_translation_met_in_training_is_not_tested():
    pairs = [(f"sentence {i}", "to samo zdanie" if i % 2 else f"zdanie {i}") for i in range(100)]
    training, test = split(pairs, 40)
    assert len(training) == 60
    assert test and not {b for _, b in training} & {b for _, b in test}


@pytest.fixture(params=[False, True], ids=["without attention", "with attention"])
def model(request):
    torch.manual_seed(0)
    return Translator(12, 10, size=16, attention=request.param).eval()


def test_padding_does_not_change_a_translation(model):
    short, long = torch.tensor([[5, 6, 2]]), torch.tensor([[7, 8, 9, 5, 6, 4, 2]])
    batch = torch.nn.utils.rnn.pad_sequence([short[0], long[0]], batch_first=True, padding_value=PAD)
    together, alone = model(batch, torch.tensor([[START, 4], [START, 5]])), model(short, torch.tensor([[START, 4]]))
    torch.testing.assert_close(together[0], alone[0])


def test_the_decoder_does_not_see_later_words(model):
    source = torch.tensor([[5, 6, 7, 2]])
    first, second = (model(source, torch.tensor([[START, 4, word]])) for word in (5, 9))
    torch.testing.assert_close(first[:, :2], second[:, :2])
    assert not torch.allclose(first[:, 2], second[:, 2])


@pytest.mark.parametrize("attention", [False, True])
def test_five_sentences_can_be_learned_by_heart(attention):
    pairs = [("i like tea", "lubię herbatę"), ("i like coffee", "lubię kawę"), ("tom sleeps", "tom śpi")]
    pairs += [("tom likes tea", "tom lubi herbatę"), ("good morning", "dzień dobry")]
    english, polish = (Vocabulary([tokenize(pair[k]) for pair in pairs], min_count=1) for k in (0, 1))
    encoded = [(english.encode(tokenize(a)), polish.encode(tokenize(b))) for a, b in pairs]
    torch.manual_seed(0)
    network = Translator(len(english), len(polish), size=32, attention=attention, dropout=0.0)
    train(network, encoded, epochs=60, size=5, rate=2e-2)
    for (source, _), (_, truth) in zip(encoded, pairs, strict=True):
        assert to_text(network.translate(source[None]), polish) == [truth]


def test_rare_words_become_unknown():
    words = Vocabulary([["a", "b"], ["a"]])
    assert words.encode(["a", "b"]).tolist() == [4, 3, 2]
