"""The numbers written in the two READMEs and on the lab pages must be the ones in results.json.

Every function below says what one lab has to say: pairs of phrases, English and Polish, for the two READMEs, and
phrases or ends of table rows for its own page.
"""

import json
import runpy
from pathlib import Path

import pytest
import tiktoken

from nlplabs import report
from nlplabs.entities import FIRST, LAST
from nlplabs.tokens import BytePairEncoder

ROOT = Path(__file__).parents[1]
FOLDERS = {int(folder.name[:2]): folder for folder in (ROOT / "labs").iterdir() if folder.is_dir()}
SAVED = {number: report.load(folder) for number, folder in FOLDERS.items()}


def percent(value: float, digits: int = 0) -> str:
    return f"{value * 100:.{digits}f}%"


def comma(text: str) -> str:
    """Polish decimal comma."""
    return text.replace(".", ",")


def spaced(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def text_of(path: Path) -> str:
    """Text without line breaks and bold type."""
    return " ".join(path.read_text(encoding="utf-8").replace("**", "").split())


def tokens() -> tuple[list[tuple[str, str]], list[str]]:
    saved = SAVED[1]
    old, new = (f"{saved['polish_to_english'][name]:.1f}" for name in ("gpt2", "o200k_base"))
    readme = [
        (f"{old} times more tokens", comma(f"{old} raza więcej tokenów")),
        (f"{new} times more", comma(f"{new} raza więcej, gdy o200k")),
    ]
    unknown, own = saved["unknown_words_in_new_articles"], saved["own_encoder_tokens_of_new_articles"]
    totals = {name: row["pl"] for name, row in saved["tokens_of_all_articles"].items()}
    page = [
        f"{percent(unknown['en'])} of the English words and {percent(unknown['pl'])} of the",
        f"takes {totals['gpt2']} with GPT-2, {totals['cl100k_base']} with cl100k and {totals['o200k_base']} with",
        f"needs {own['trained_on_pl']['pl']} tokens",
        f"needs {own['trained_on_en']['en']} for the English ones and {own['trained_on_en']['pl']} for the Polish",
    ]
    return readme, page


def ngrams() -> tuple[list[tuple[str, str]], list[str]]:
    saved, known = SAVED[2]["tatoeba"], SAVED[2]["known_language"]
    curves, mixture = saved["perplexity"], saved["mixture"]["perplexity"]
    single, trigrams, no_context = min(map(min, curves.values())), curves["3-gram"][0], curves["1-gram"][0]
    readme = [
        (f"has perplexity {mixture:.0f}", f"ma perpleksję {mixture:.0f}"),
        (f"the best single one {single:.0f}", f"najlepszy pojedynczy model {single:.0f}"),
        (f"perplexity {trigrams:.0f}, and {no_context:.0f}", f"perpleksja {trigrams:.0f}, a model"),
        (f"{no_context:.0f} for a model that ignores", f"pomijający kontekst ma {no_context:.0f}"),
    ]
    impossible = saved["impossible_without_smoothing"]
    first, second, third = map(percent, saved["mixture"]["weights"])
    page = [
        f"best possible perplexity is known: {known['best_possible']:.2f}",
        f"are enough to reach {known['k = 0.01'][known['sentences'].index(30)]:.2f}",
        f"{percent(impossible['2-gram'])} of new English sentences",
        f"to {percent(impossible['3-gram'])} in the trigram model",
        f"has perplexity {trigrams:.0f}, while a model that ignores the context has {no_context:.0f}.",
        f"reaches {mixture:.0f}, better than",
        f"The weights, {first}, {second} and {third},",
    ]
    for i, k in enumerate(saved["k"]):
        page.append(f"| {k:g} | " + " | ".join(f"{row[i]:.0f}" for row in curves.values()))
    return readme, page


def entities() -> tuple[list[tuple[str, str]], list[str]]:
    saved, left = SAVED[3]["results"], SAVED[3]["left_by_the_best_crf"]
    letters, best = saved["CRF, forms"]["letter"], saved["CRF, 3 layouts, al. and pl."]
    clean, hidden = (percent(letters[x]) for x in ("tickets_without_a_leak", "hidden_for_nothing"))
    layouts = saved["CRF, 3 layouts"]["letter"]
    leaking = 1 - layouts["tickets_without_a_leak"]
    assert layouts["hidden_for_nothing"] == saved["CRF, 3 layouts"]["note"]["hidden_for_nothing"] == 0
    count = SAVED[3]["test_tickets_of_every_layout"]
    tickets, leaks = count * len(best), sum(round((1 - x["tickets_without_a_leak"]) * count) for x in best.values())
    assert set(left) <= set(FIRST) | set(LAST) and max(left, key=left.get) == "Stępień"
    assert not any(name.endswith("ień") for name in LAST[: len(LAST) // 2])
    shares = [percent(row["tickets_without_a_leak"], 1) for row in best.values()]
    readme = [
        (
            f"in {percent(leaks / tickets)} of the tickets once",
            f"prywatnego w {percent(leaks / tickets)} zgłoszeń, jeśli",
        ),
        (f"nothing private in {clean} of the letters", f"nic prywatnego w {clean} listów"),
        (f"are counted: {hidden} of those", f"ukrywa też {hidden} słów"),
        (f"but {percent(leaking)} of the letters still", f"ale w {percent(leaking)} listów nadal"),
        (f"{leaks} of the {tickets} test tickets leak", f"w {leaks} z {tickets} zgłoszeń testowych"),
        (f"{clean} of letters without a leak | {hidden} of", f"{clean} listów bez wycieku | ukryte także {hidden}"),
        ("{}, {} and {}".format(*shares), comma("{}|{} i {}".format(*shares)).replace("|", ", ")),
    ]
    page = [" | ".join(percent(row[x]["tickets_without_a_leak"], 1) for x in row) for row in saved.values()]
    page += [
        f"{percent(letters['tickets_without_a_leak'], 1)} on letters does not look bad",
        f"hides {percent(letters['hidden_for_nothing'], 1)} of the words that are not private",
        f"in training {percent(leaking, 1)} of the letters still leaked",
        f"cut this to {percent(1 - best['letter']['tickets_without_a_leak'], 1)}.",
        f"{leaks} of the {tickets} test tickets still leak",
    ]
    return readme, page


def sentiment() -> tuple[list[tuple[str, str]], list[str]]:
    saved, grid = SAVED[4], SAVED[4]["trained_on_row_tested_on_column"]
    away = [grid[a][b] for a in grid for b in grid if a != b]
    losses = [grid[b][b] - grid[a][b] for a in grid for b in grid if a != b]
    bayes, low, high = percent(saved["methods"]["bayes"]["accuracy"]), percent(min(away)), percent(max(away))
    least, most = (f"{loss * 100:.0f}" for loss in (min(losses), max(losses)))
    readme = [
        (f"right in {bayes} of new sentences", f"ocenia {bayes} nowych zdań"),
        (f"loses {least} to {most} points", f"od {least} do {most} punktów"),
        (f"{bayes} of sentences from the same", f"{bayes} poprawnie ocenionych zdań z tych samych"),
        (f"{low} to {high} on another site", f"od {low} do {high} na innym serwisie"),
    ]
    gain = saved["gain_from_marking_negation"]
    page = [
        f"on {saved['sentences']} labelled sentences",
        f"is {least} to {most} points worse than one trained on the tested site",
        f"changes accuracy by {gain['mean'] * 100:.1f} points",
        " to ".join(f"{edge * 100:.1f}" for edge in gain["interval"]),
        f"{percent(grid['products']['films'])} after training on products",
        f"{percent(grid['restaurants']['films'])} after training on restaurants",
        f"{percent(grid['films']['films'])} after training on other film reviews",
    ]
    for name in ("bayes", "bayes, not_ marked", *(f"neighbours, k = {k}" for k in (1, 9, 15, 25))):
        row = saved["methods"][name]
        page.append(f"{percent(row['accuracy'], 1)} | " + " to ".join(f"{edge * 100:.1f}" for edge in row["interval"]))
    return readme, page


def translation() -> tuple[list[tuple[str, str]], list[str]]:
    plain, attention = (SAVED[5][name] for name in ("without_attention", "with_attention"))
    assert min(network["seen"]["chrf"] - network["new"]["chrf"] for network in (plain, attention)) > 0.2
    new, old, seen = (
        f"{x * 100:.0f}" for x in (attention["new"]["chrf"], plain["new"]["chrf"], attention["seen"]["chrf"])
    )
    readme = [
        (f"scores {new} points of chrF, without it {old}", f"dostaje {new} punktów chrF, bez niego {old}"),
        (f"chrF {seen} for sentences from training | {new}", f"chrF {seen} dla zdań z uczenia | {new}"),
    ]
    lengths = [network["new"]["chrf_by_length"] for network in (attention, plain)]
    falls = [row["up to 4"] - row["8 and more"] for row in lengths]
    page = [
        f"on {spaced(SAVED[5]['training_pairs'])} pairs of sentences",
        f"Attention adds {(attention['new']['chrf'] - plain['new']['chrf']) * 100:.1f} points",
        f"score {(attention['seen']['chrf'] - attention['new']['chrf']) * 100:.1f} points higher",
        f"falls by {falls[0] * 100:.1f} points with attention and by {falls[1] * 100:.1f} without",
        f"for {percent(SAVED[5]['words_written_looking_at_the_end_mark'])} of the words in new translations",
        f"{percent(attention['new']['with_an_unknown_word'])} of the new translations contain `<unk>`",
        f"Without attention it is {percent(plain['new']['with_an_unknown_word'])}.",
    ]
    for x in (plain, attention):
        scores = f"{x['new']['chrf'] * 100:.1f} | {x['seen']['chrf'] * 100:.1f}"
        page.append(f"{scores} | {percent(x['new']['exactly_right'], 1)}")
    return readme, page


def finetuning() -> tuple[list[tuple[str, str]], list[str]]:
    saved, parts = SAVED[6], ("known_layouts", "new_layout")
    methods = ("instruction", "examples", "lora", "lora_times")
    known, new = ({name: percent(saved[name][part]["all_fields_right"]) for name in methods} for part in parts)
    count, entries = saved["test_entries_of_each_kind"], saved["training_entries"]
    assert (known["lora"], new["lora"], known["lora_times"]) == ("100%", "0%", "100%")
    asked, shown, _, varied = new.values()
    readme = [
        (f"After training on {entries} log entries", f"Po nauce na {entries} wpisach z logów"),
        (f"ways of writing the time, it reads {varied}", f"na trzy sposoby, odczytuje {varied}"),
        (
            f"{asked} with an instruction, {shown} with three examples, 0% after training and {varied} after",
            f"{asked} po samym poleceniu, {shown} z trzema przykładami, 0% po uczeniu i {varied} po uczeniu",
        ),
        (f"all {count} log entries are read", f"wszystkie {count} wpisów z logów odczytane"),
        (f"none of {count} in a new layout", f"żaden z {count} w nowym układzie"),
    ]
    untrained = [saved[a][b] for a in methods[:2] for b in parts]
    assert all(x["valid_json"] == 1 for x in untrained)
    first, second = (saved[name]["new_layout"] for name in methods[2:])
    assert all(first["right"][field] == 1 for field in ("service", "code", "seconds"))
    assert first["mistakes"][0] == ["time", "0000-00-00 00:00", "0000-00-00T00:00", count]
    assert {mistake[0] for mistake in second["mistakes"]} == {"level"}
    share = percent(saved["trained_parameters"] / saved["all_parameters"], 1)
    page = [f"{known[name]} | {new[name]} |" for name in methods]
    page += [
        f"all {len(untrained) * count} replies contain proper JSON",
        f"the level is right in {percent(max(x['right']['level'] for x in untrained))} of the entries at most",
        f"trains {spaced(saved['trained_parameters'])} numbers, {share} of the model, on {entries} entries",
        f"The {sum(mistake[-1] for mistake in second['mistakes'])} mistakes left are levels",
    ]
    return readme, page


def speech() -> tuple[list[tuple[str, str]], list[str]]:
    saved, noise = SAVED[7], SAVED[7]["noise_on_every_fifth_recording"]
    own, listed = saved["all_test_recordings"], saved["with_a_word_list"]
    words, letters, fewer, more = map(percent, (own["wer"], own["cer"], listed["wer"], listed["cer"]))
    quiet, loud = (percent(noise["wav2vec"][level]["wer"]) for level in ("none", "0 dB"))
    same = percent(noise["own"]["none"]["wer"])
    size = f"{saved['parameters'] / 1e6:.1f}"
    readme = [
        (f"{size} million parameters: {letters} of the", f"{comma(size)} mln parametrów myli {letters} znaków"),
        (f"characters are wrong, but {words} of the words", f"znaków, ale aż {words} słów"),
        (f"960 hours, gets about {quiet} of the words wrong", f"po 960 godzinach myli około {quiet} słów"),
        (f"{letters} of the characters are wrong, and {words}", f"błędnych jest {letters} znaków i {words} słów"),
        (
            f"gets {quiet} of the words wrong there, and this network {same}",
            f"myli w nich {quiet} słów, a ta sieć {same}",
        ),
        (f"wav2vec 2.0 gets {loud} of them wrong", f"wav2vec 2.0 myli {loud} słów"),
        (f"wrong words from {words} to {fewer}", f"błędnych słów z {words} do {fewer}"),
        (f"characters rise from {letters} to {more}", f"przybywa, z {letters} do {more}"),
    ]
    page = [
        f"| own network | {percent(own['wer'], 1)} | {percent(own['cer'], 1)} |",
        f"replaced by known ones | {percent(listed['wer'], 1)} | {percent(listed['cer'], 1)} |",
        f"All {saved['test_recordings']} recordings",
        f"have {listed['words']} different words",
        f"{size} million parameters",
        *(text for example in saved["examples"][1:2] for text in example[:2]),
        " ".join(saved["examples"][1][2].split()[:5]),
    ]
    for level in noise["own"]:
        name = "no noise" if level == "none" else level
        page.append(f"| {name} | " + " | ".join(percent(noise[x][level]["wer"], 1) for x in ("own", "wav2vec")))
    return readme, page


def voice() -> tuple[list[tuple[str, str]], list[str]]:
    saved = SAVED[8]
    rounds, bands, rises = (
        saved[name] for name in ("griffin_lim_rounds", "mel_bands_with_32_rounds", "rise_at_the_end_in_semitones")
    )
    twenty, original = percent(bands["20"]["wer"], 1), percent(saved["original"]["wer"], 1)
    fall = f"{-rises['statement']['mean']:.1f}"
    assert abs(rises["question"]["mean"]) < 0.1 and rises["question"]["went_up"] * 2 == rises["question"]["of"]
    readme = [
        (
            f"20 mel bands are left: {twenty} of them are read wrongly, {original} in the original",
            f"tylko 20: błędnych jest {comma(twenty)}, w oryginale {comma(original)}",
        ),
        (f"the voice falls by {fall} semitones", f"głos opada o {comma(fall)} półtonu"),
    ]
    assert round((bands["20"]["wer"] - bands["80"]["wer"]) * 100) == 1  # "one word in a hundred"
    page = [
        f"of {saved['recordings']} recordings",
        f"a random phase {percent(1 - rounds['0']['wer'])} of the words",
        f"With five bands {percent(bands['5']['wer'])} of the words",
        f"the pitch falls by {fall} semitones",
        f"| original | {original} |",
        f"| random phase | {percent(rounds['0']['wer'], 1)} |",
        f"| Griffin-Lim, 1 round | {percent(rounds['1']['wer'], 1)} |",
    ]
    page += [f"| Griffin-Lim, {n} rounds | {percent(rounds[n]['wer'], 1)} |" for n in ("16", "64")]
    page += [f"| {n} mel bands, 32 rounds | {percent(bands[n]['wer'], 1)} |" for n in ("80", "20", "10", "5")]
    for ending, kind in ((".", "statement"), ("?", "question"), ("?!", "both marks")):
        page.append(f"| `{ending}` | {rises[kind]['mean']:.1f} | {rises[kind]['went_up']} of {rises[kind]['of']} |")
    return readme, page


LABS = dict(enumerate((tokens, ngrams, entities, sentiment, translation, finetuning, speech, voice), 1))
IN_README = [(lab, *pair) for lab, said in LABS.items() for pair in said()[0]]
ON_PAGES = [(lab, words) for lab, said in LABS.items() for words in said()[1]]


@pytest.mark.parametrize(("lab", "english", "polish"), IN_README)
def test_readme_numbers_are_the_saved_ones(lab, english, polish):
    assert english in text_of(ROOT / "README.md")
    assert polish in text_of(ROOT / "README.pl.md")


@pytest.mark.parametrize(("lab", "words"), ON_PAGES)
def test_numbers_on_the_lab_pages_are_the_saved_ones(lab, words):
    assert words in text_of(FOLDERS[lab] / "README.md")


def test_the_animation_shows_what_the_text_says():
    script = runpy.run_path(str(FOLDERS[1] / "animate.py"))
    first, *others = json.loads((report.DATA / "udhr.json").read_text(encoding="utf-8"))["pl"]
    assert script["TEXT"] in first
    pairs, before = script["STEPS"][-1], len(script["TEXT"].encode())
    after = len(BytePairEncoder(" ".join(others), pairs).split(script["TEXT"]))
    english, polish = text_of(ROOT / "README.md"), text_of(ROOT / "README.pl.md")
    assert f"it has {before} tokens. After {pairs} joined pairs, counted in the other {len(others)}" in english
    assert f"articles, {after} are left" in english
    assert f"cut into {before} tokens" in english and f"after {pairs} pairs {after} tokens are left" in english
    assert (
        f"{before} tokeny, a po połączeniu {pairs} par, policzonych w pozostałych {len(others)} artykułach, {after}."
        in polish
    )
    assert f"podzielone na {before} tokeny" in polish and f"po {pairs} parach zostaje {after} tokenów" in polish


def test_the_word_on_the_first_picture_has_as_many_tokens_as_its_description_says():
    old, new = (len(tiktoken.get_encoding(name).encode("przedstawicieli")) for name in ("gpt2", "o200k_base"))
    assert f"cut into {old} tokens by GPT-2 and into {new} by o200k" in text_of(ROOT / "README.md")
    assert f"podzielone na {old} tokenów przez GPT-2 i na {new} przez o200k" in text_of(ROOT / "README.pl.md")


@pytest.mark.parametrize("name", ["README.md", "README.pl.md"])
def test_the_table_leads_to_every_lab(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    for folder in FOLDERS.values():
        assert f'<a href="labs/{folder.name}/README.md"><img src="docs/cards/{folder.name}.jpg"' in text
