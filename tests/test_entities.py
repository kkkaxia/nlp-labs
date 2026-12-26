"""Tickets know which of their words are private, so every method can be marked."""

import pytest

from nlplabs import entities as e


@pytest.mark.parametrize("layout", e.LAYOUTS)
def test_names_and_addresses_are_private_and_devices_are_not(layout):
    for ticket in e.tickets(layout, 50, seed=0):
        private = {token for token, label in zip(ticket.tokens, ticket.private, strict=True) if label}
        public = {token for token, label in zip(ticket.tokens, ticket.private, strict=True) if not label}
        assert private & set(e.LAST)
        assert private & {word for city in e.CITIES for word in city.split()}
        assert not public & set(e.LAST)
        assert public & set(e.DEVICES)
        assert "[" not in ticket.text


def test_training_and_test_share_no_names_streets_cities_or_brands():
    def used(*, unseen):
        words = {word for layout in e.LAYOUTS for t in e.tickets(layout, 300, 1, unseen=unseen) for word in t.tokens}
        streets = {word for street in e.STREETS for word in street.split()[1:]}
        return words & (set(e.FIRST) | set(e.LAST) | streets | {w for c in e.CITIES for w in c.split()} | set(e.BRANDS))

    assert not used(unseen=False) & used(unseen=True)


def test_the_rule_reads_forms_and_nothing_else():
    assert e.score(e.Rule(), e.tickets("form", 100, 0)) == {
        "found": 1,
        "hidden_for_nothing": 0,
        "tickets_without_a_leak": 1,
    }
    assert e.score(e.Rule(), e.tickets("letter", 100, 0))["found"] == 0


def test_scores_of_two_careless_models():
    class Everything:
        def predict(self, ticket):
            return [True] * len(ticket.tokens)

    class Nothing:
        def predict(self, ticket):
            return [False] * len(ticket.tokens)

    sample = e.tickets("note", 30, 0)
    assert e.score(Everything(), sample) == {"found": 1, "hidden_for_nothing": 1, "tickets_without_a_leak": 1}
    assert e.score(Nothing(), sample) == {"found": 0, "hidden_for_nothing": 0, "tickets_without_a_leak": 0}
    assert sum(e.leaks(Nothing(), sample).values()) > 0
    assert e.leaks(Everything(), sample) == {}


def test_hiding_leaves_the_description_readable():
    ticket = e.tickets("form", 1, 0)[0]
    text = e.hide(ticket, ticket.private)
    assert text.count("[hidden]") == 1
    assert text.split("Urządzenie:")[1] == ticket.text.split("Urządzenie:")[1]


def test_the_prefix_of_a_street_varies_only_when_asked():
    plain = {t.text.split("ul.")[0] != t.text for t in e.tickets("form", 100, 0)}
    varied = " ".join(t.text for t in e.tickets("form", 100, 0, vary_prefix=True))
    assert plain == {True}
    assert "al. Polna" in varied or "pl. Polna" in varied
