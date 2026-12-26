"""Hiding personal data in service tickets: tickets with known answers and three ways of finding names and addresses."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn_crfsuite import CRF

TOKEN = re.compile(r"\w+|[^\w\s]")
RULE = re.compile(r"^Zgłoszenie \w+: (.+?)\. Urządzenie:")

FIRST = (
    "Anna Marek Katarzyna Piotr Maria Tomasz Ewa Jan Zofia Adam Olga Paweł Julia Michał Halina Kamil Irena Robert"
).split()
LAST = (
    "Nowak Kowalczyk Mazur Zieliński Wójcik Lewandowska Kamiński Dąbrowska Szymański Woźniak Kozłowska Jankowski "
    "Krawczyk Piotrowska Grabowski Pawlak Michalska Król Wieczorek Wróbel Stępień Majewska Olszewski Malinowska"
).split()
STREETS = (
    "ul. Polna, ul. Leśna, ul. Słoneczna, ul. Długa, ul. Ogrodowa, ul. Lipowa, ul. Szkolna, ul. Kwiatowa, al. "
    "Róż, ul. Jana Pawła II, pl. Wolności, al. Racławickie, ul. Krótka, ul. Sportowa, ul. Reymonta, pl. Litewski"
).split(", ")
CITIES = (
    "Lublin, Warszawa, Kraków, Gdańsk, Poznań, Łódź, Zamość, Chełm, Nowy Sącz, Zielona Góra, Biała Podlaska, Radom"
).split(", ")
DEVICES = "ekspres, młynek, lodówka, zmywarka, czajnik, piekarnik, toster, blender".split(", ")
BRANDS = "Zelmer, Bosch, Jura, Tefal, Gorenje, Philips, Beko, Amica, Miele, Kenwood, Faber, Whirlpool".split(", ")
MODELS = "X20, Serie 4, Magnifica, A4, PI 640, Easy, C3, Titanium, W7, Compact".split(", ")
FAULTS = (
    "nie włącza się po naciśnięciu przycisku, przecieka i zalewa blat, wyłącza się po 2 minutach, głośno pracuje, "
    "pokazuje błąd E24, nie grzeje, pachnie spalenizną, zostawia zacieki, nie domyka się, gubi wodę od wtorku"
).split(", ")

LAYOUTS = {
    "form": "Zgłoszenie {id}: [{person}, {street} {number}, {city}]. Urządzenie: {device} {brand} {model}. "
    "Opis: {fault}.",
    "letter": "Dzień dobry, nazywam się [{person}]. Piszę o usterce: {device} {brand} {model} {fault}. "
    "Adres: [{street} {number}, {city}].",
    "note": "{device} {brand} {model} {fault}, proszę oddzwonić. [{person}] ([{city}, {street} {number}]).",
}


@dataclass(frozen=True)
class Ticket:
    text: str
    tokens: list[str]
    private: list[bool]


def ticket(layout: str, rng: np.random.Generator, *, unseen: bool = False, vary_prefix: bool = False) -> Ticket:
    """One random ticket. Names, streets, cities and brands come in two halves; the second is used only in tests.

    All streets of the first half begin with "ul."; vary_prefix changes some of them to "al." or "pl.".
    """

    def pick(values: list[str]) -> str:
        half = len(values) // 2
        return str(rng.choice(values[half:] if unseen else values[:half]))

    street = pick(STREETS)
    if vary_prefix:
        street = re.sub(r"^\w+", str(rng.choice(["ul", "al", "pl"])), street)
    number = str(rng.integers(1, 99)) + (f"/{rng.integers(1, 40)}" if rng.random() < 0.5 else "")
    filled = LAYOUTS[layout].format(
        id=f"{rng.choice(list('ABCDEFGH'))}{rng.integers(100, 999)}",
        person=f"{pick(FIRST)} {pick(LAST)}",
        street=street,
        number=number,
        city=pick(CITIES),
        device=rng.choice(DEVICES),
        brand=pick(BRANDS),
        model=rng.choice(MODELS),
        fault=rng.choice(FAULTS),
    )
    text, tokens, private, hidden = "", [], [], False
    for part in re.split(r"([\[\]])", filled):
        if part in ("[", "]"):
            hidden = part == "["
            continue
        text += part
        found = TOKEN.findall(part)
        tokens += found
        private += [hidden] * len(found)
    return Ticket(text, tokens, private)


def tickets(layout: str, count: int, seed: int, **options: bool) -> list[Ticket]:
    rng = np.random.default_rng(seed)
    return [ticket(layout, rng, **options) for _ in range(count)]


def features(tokens: list[str], i: int) -> dict[str, str | bool | int]:
    """What a model may look at: the token, its shape and both neighbours."""
    word = tokens[i]
    seen = {
        "word": word.lower(),
        "title": word.istitle(),
        "upper": word.isupper(),
        "digit": word.isdigit(),
        "mark": not word[0].isalnum(),
        "start": word[:2],
        "end": word[-3:],
        "length": len(word),
    }
    for name, j in (("before", i - 1), ("after", i + 1)):
        inside = 0 <= j < len(tokens)
        seen[name] = tokens[j].lower() if inside else "<edge>"
        seen[f"{name} title"] = inside and tokens[j].istitle()
    return seen


class Rule:
    """A regular expression that knows where the form keeps the personal data."""

    def predict(self, ticket: Ticket) -> list[bool]:
        match = RULE.search(ticket.text)
        start, stop = match.span(1) if match else (0, 0)
        return [start <= m.start() < stop for m in TOKEN.finditer(ticket.text)]


class TokenByToken:
    """Logistic regression: every token is judged on its own."""

    def __init__(self, training: list[Ticket]):
        self.vectors = DictVectorizer()
        rows = [features(t.tokens, i) for t in training for i in range(len(t.tokens))]
        labels = [label for t in training for label in t.private]
        self.model = LogisticRegression(max_iter=2000).fit(self.vectors.fit_transform(rows), labels)

    def predict(self, ticket: Ticket) -> list[bool]:
        rows = [features(ticket.tokens, i) for i in range(len(ticket.tokens))]
        return self.model.predict(self.vectors.transform(rows)).tolist()


class WholeSentence:
    """Conditional random field: the same features, but the labels of neighbouring tokens are chosen together."""

    def __init__(self, training: list[Ticket]):
        self.model = CRF(algorithm="lbfgs", c1=0.1, c2=0.1, max_iterations=100, all_possible_transitions=True)
        rows = [[features(t.tokens, i) for i in range(len(t.tokens))] for t in training]
        self.model.fit(rows, [["private" if label else "public" for label in t.private] for t in training])

    def predict(self, ticket: Ticket) -> list[bool]:
        rows = [features(ticket.tokens, i) for i in range(len(ticket.tokens))]
        return [label == "private" for label in self.model.predict_single(rows)]


def score(model, sample: list[Ticket]) -> dict[str, float]:
    """Share of private words found, share of other words hidden for nothing, share of tickets without a leak.

    Punctuation marks are not counted: a comma that stays between two hidden words gives nothing away.
    """
    truth, found = [], []
    for ticket in sample:
        words = [is_word(token) for token in ticket.tokens]
        truth.append(np.array(ticket.private)[words])
        found.append(np.array(model.predict(ticket))[words])
    both = list(zip(truth, found, strict=True))
    return {
        "found": sum((a & b).sum() for a, b in both) / sum(a.sum() for a in truth),
        "hidden_for_nothing": sum((~a & b).sum() for a, b in both) / sum((~a).sum() for a in truth),
        "tickets_without_a_leak": sum(not (a & ~b).any() for a, b in both) / len(sample),
    }


def is_word(token: str) -> bool:
    """A word or a number, not a punctuation mark."""
    return token[0].isalnum()


def leaks(model, sample: list[Ticket], count: int | None = 5) -> dict[str, int]:
    """Private words that stayed in the text, the most frequent first."""
    missed = Counter(
        token
        for ticket in sample
        for token, private, found in zip(ticket.tokens, ticket.private, model.predict(ticket), strict=True)
        if private and not found and is_word(token)
    )
    return dict(missed.most_common(count))


def hide(ticket: Ticket, labels: list[bool]) -> str:
    """The text of a ticket with every hidden stretch replaced by one mark."""
    spans = [m.span() for m, label in zip(TOKEN.finditer(ticket.text), labels, strict=True) if label]
    text = ticket.text
    for start, stop in reversed(spans):
        text = f"{text[:start]}\0{text[stop:]}"
    return re.sub(r"\0(?:[\s./]*\0)*", "[hidden]", text)
