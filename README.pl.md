<a id="readme-top"></a>

<p align="right"><a href="README.md">English</a> | <b>Polski</b></p>

<img src="docs/banner.png" alt="Baner z tytułem i spektrogramem mowy, nad którym stoją rozpoznane litery" width="100%">

[![CI](https://img.shields.io/github/actions/workflow/status/kkkaxia/nlp-labs/ci.yml?style=for-the-badge&label=testy&color=1e2648)](https://github.com/kkkaxia/nlp-labs/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11+-1e2648?style=for-the-badge)
[![Licencja: MIT](https://img.shields.io/badge/licencja-MIT-b5470f?style=for-the-badge)](LICENSE)

# Laboratoria z przetwarzania języka naturalnego

Osiem laboratoriów, od podziału tekstu na tokeny do rozpoznawania i syntezy mowy. Kodowanie par bajtów, n-gramy, naiwny klasyfikator Bayesa,
mechanizm uwagi, LoRA, miary błędów i algorytm Griffina-Lima są częścią tego kodu. Każde laboratorium porównuje wynik ze znaną odpowiedzią:
językiem o znanych prawdopodobieństwach, wygenerowanymi zgłoszeniami i logami, oznaczonymi recenzjami, tłumaczeniami i zapisem nagrań.

[Laboratoria](#laboratoria) | [Dane osobowe](#ukrywanie-danych-osobowych) | [Mowa](#rozpoznawanie-mowy-po-pięciu-godzinach-nagrań) | [Tokeny](#tokeny-w-jednej-animacji) | [Mylące wyniki](#wyniki-które-wyglądały-zbyt-dobrze) | [Uruchomienie](#uruchomienie) | [Struktura](#struktura)

## Laboratoria

Opisy laboratoriów są po angielsku.

<table>
<tr>
<td width="50%"><a href="labs/01_tokens/README.md"><img src="docs/cards/01_tokens.jpg" alt="Jedno polskie słowo podzielone na 7 tokenów przez GPT-2 i na 5 przez o200k" width="100%"></a><br><b><a href="labs/01_tokens/README.md">1. Tokeny</a></b><br>Powszechna deklaracja praw człowieka ma po polsku 3,1 raza więcej tokenów niż po angielsku, gdy dzieli ją GPT-2, a 1,8 raza więcej, gdy o200k.</td>
<td width="50%"><a href="labs/02_ngrams/README.md"><img src="docs/cards/02_ngrams.jpg" alt="Słupki z perpleksją modeli 1-, 2- i 3-gramowych oraz ich mieszanki" width="100%"></a><br><b><a href="labs/02_ngrams/README.md">2. N-gramy</a></b><br>Mieszanka trzech modeli ma perpleksję 47, najlepszy pojedynczy model 59. W małym języku o znanych prawdopodobieństwach model osiąga najlepszą możliwą wartość.</td>
</tr>
<tr>
<td><a href="labs/03_entities/README.md"><img src="docs/cards/03_entities.jpg" alt="List do serwisu z zakrytym nazwiskiem i adresem" width="100%"></a><br><b><a href="labs/03_entities/README.md">3. Dane osobowe</a></b><br>Wyrażenie regularne jest bezbłędne w formularzach i bezużyteczne w listach. Warunkowe pole losowe pomija coś prywatnego w 4% zgłoszeń, jeśli w danych uczących był każdy układ i każdy skrót.</td>
<td><a href="labs/04_sentiment/README.md"><img src="docs/cards/04_sentiment.jpg" alt="Tabela z dokładnością modelu uczonego na recenzjach jednego rodzaju i sprawdzanego na innych" width="100%"></a><br><b><a href="labs/04_sentiment/README.md">4. Wydźwięk opinii</a></b><br>Naiwny Bayes poprawnie ocenia 82% nowych zdań. Na recenzjach z innego serwisu traci od 6 do 15 punktów.</td>
</tr>
<tr>
<td><a href="labs/05_translation/README.md"><img src="docs/cards/05_translation.jpg" alt="Mapa uwagi: w wierszach polskie słowa, w kolumnach angielskie, na które patrzy sieć" width="100%"></a><br><b><a href="labs/05_translation/README.md">5. Tłumaczenie</a></b><br>Na nowych zdaniach sieć z mechanizmem uwagi dostaje 38 punktów chrF, bez niego 30. Na zdaniach z uczenia obie mają o ponad 20 punktów więcej.</td>
<td><a href="labs/06_finetuning/README.md"><img src="docs/cards/06_finetuning.jpg" alt="Słupki: wpisy z logów w nowym układzie ze wszystkimi polami poprawnymi, 0% po samym poleceniu, 2% z trzema przykładami, 0% po uczeniu i 83% po uczeniu z czasem zapisanym na trzy sposoby" width="100%"></a><br><b><a href="labs/06_finetuning/README.md">6. Dostrajanie modelu</a></b><br>Po nauce na 160 wpisach z logów mały model odczytuje bezbłędnie każdy wpis w znanych układach i żadnego w nowym. Gdy w danych uczących czas jest zapisany na trzy sposoby, odczytuje 83%.</td>
</tr>
<tr>
<td><a href="labs/07_speech_to_text/README.md"><img src="docs/cards/07_speech_to_text.jpg" alt="Spektrogram dwóch i pół sekundy mowy z rozpoznanymi literami" width="100%"></a><br><b><a href="labs/07_speech_to_text/README.md">7. Rozpoznawanie mowy</a></b><br>Po pięciu godzinach nagrań sieć z 2,3 mln parametrów myli 32% znaków, ale aż 77% słów. wav2vec 2.0 po 960 godzinach myli około 4% słów.</td>
<td><a href="labs/08_text_to_speech/README.md"><img src="docs/cards/08_text_to_speech.jpg" alt="Wysokość głosu w jednym polskim zdaniu wypowiedzianym jako stwierdzenie i jako pytanie" width="100%"></a><br><b><a href="labs/08_text_to_speech/README.md">8. Synteza mowy</a></b><br>Słowa da się odczytać nawet wtedy, gdy fazę trzeba zgadnąć, a pasm melowych jest tylko 20: błędnych jest 5,4%, w oryginale 3,6%. Na końcu stwierdzenia głos opada o 2,7 półtonu, a na końcu pytania średnio zostaje na tej samej wysokości.</td>
</tr>
</table>

## Ukrywanie danych osobowych

W zgłoszeniach serwisowych są nazwiska i adresy, które powinny zniknąć, zanim przeczyta je ktoś spoza serwisu. Zgłoszenia zostały wygenerowane
w trzech układach, dlatego o każdym słowie wiadomo, czy jest prywatne.

<img src="labs/03_entities/figure.png" alt="Odsetek zgłoszeń bez wycieku dla sześciu metod w formularzach, listach i notatkach. Najlepsze jest warunkowe pole losowe uczone na każdym układzie i każdym skrócie: 100,0%, 95,3% i 91,3%" width="100%">

Warunkowe pole losowe (CRF) uczone na formularzach nie zostawia nic prywatnego w 77% listów. Nie wygląda to źle, dopóki nie policzy się słów
ukrytych niepotrzebnie: model ukrywa też 28% słów, które nie są prywatne. Po nauce na trzech układach model nie ukrywa już niczego bez potrzeby,
ale w 45% listów nadal zostaje coś prywatnego. Najczęściej pomijał skróty „al.” i „pl.”, bo w danych uczących każda ulica zaczynała się od „ul.”.
Po ich dodaniu dane wyciekają w 40 z 900 zgłoszeń testowych. Zostają w nich imiona i nazwiska, których nie było w danych uczących.

Notatnik [`notebooks/tour.ipynb`](notebooks/tour.ipynb) pokazuje te same kroki na pojedynczych zgłoszeniach.

## Rozpoznawanie mowy po pięciu godzinach nagrań

<img src="labs/07_speech_to_text/figure.png" alt="Spektrogram zdania z literami, które usłyszała sieć, oraz dwie linie: błędne słowa tej sieci i wav2vec 2.0 przy coraz silniejszym szumie" width="100%">

Sieć z 2,3 mln parametrów uczyła się półtorej godziny na dwóch rdzeniach procesora. W nagraniach osób, których nigdy nie słyszała, błędnych jest
32% znaków i 77% słów, bo jedna zła litera psuje całe słowo. W nagraniu z rysunku pada zdanie „there's a knocker if none of em haven't twisted it off”.

Obie sieci porównano na co piątym nagraniu. wav2vec 2.0, który uczył się na 960 godzinach zamiast pięciu, myli w nich 4% słów, a ta sieć 75%. Gdy
biały szum jest tak głośny jak głos, wav2vec 2.0 myli 92% słów.

## Tokeny w jednej animacji

<img src="labs/01_tokens/merges.gif" alt="Animacja: polskie zdanie podzielone na 84 tokeny, łączone są najczęstsze pary sąsiednich tokenów, po 600 parach zostaje 27 tokenów" width="100%">

Kodowanie par bajtów zaczyna od pojedynczych bajtów i raz za razem łączy najczęstszą parę sąsiednich tokenów. Tym zdaniem zaczyna się artykuł 1
deklaracji. Ma ono na początku 84 tokeny, a po połączeniu 600 par, policzonych w pozostałych 29 artykułach, 27. Z tokenów da się odtworzyć
dokładnie ten sam tekst, bo nic nie jest odrzucane.

## Wyniki, które wyglądały zbyt dobrze

W kilku laboratoriach pierwszy wynik wyglądał dobrze, a dopiero drugi pomiar pokazał, czego w nim brakowało.

| Lab | Co wyglądało dobrze | Co pokazał drugi pomiar |
|---|---|---|
| 2 | trigramy z dodawaniem jedynki, w wersji z podręczników, działają bez żadnego błędu | perpleksja 795, a model pomijający kontekst ma 200 |
| 3 | 77% listów bez wycieku | ukryte także 28% zwykłych słów |
| 4 | 82% poprawnie ocenionych zdań z tych samych serwisów | od 67% do 75% na innym serwisie |
| 5 | chrF 61 dla zdań z uczenia | 38 dla nowych |
| 6 | po uczeniu wszystkie 60 wpisów z logów odczytane poprawnie | żaden z 60 w nowym układzie: w każdym czasie zostaje litera T |
| 7 | lista znanych słów zmniejsza odsetek błędnych słów z 77% do 70% | błędnych znaków przybywa, z 32% do 37%: nowe słowa istnieją, ale często nie są to te, które padły w nagraniu |

## Uruchomienie

```bash
git clone https://github.com/kkkaxia/nlp-labs.git
cd nlp-labs
python3 -m venv .venv && source .venv/bin/activate   # Windows: py -m venv .venv, .venv\Scripts\activate
pip install -e ".[dev]"
python labs/03_entities/run.py
```

Każde laboratorium ma własny skrypt `run.py`, który zapisuje w tym samym folderze `figure.png` i `results.json`. Laboratoria 1-4 trwają krócej niż pół
minuty każde. Laboratoria 5-8 uczą sieci albo korzystają z dużych i na dwóch rdzeniach procesora zajęły 15, 35, 100 i 15 minut. Laboratoria 6 i 7
wymagają `pip install -e ".[models]"`, a laboratorium 8 `pip install -e ".[voice]"`. Ze słowem `draw` po nazwie skryptu laboratoria 5-8 tylko rysują
wykres od nowa z zapisanych liczb. Rysunek w laboratorium 7 potrzebuje też nagrania, więc za pierwszym razem pobiera zbiór o wielkości 120 MB.

Projekt działa z Pythonem od 3.11 do 3.14, a na Macu tylko z procesorem Apple, bo PyTorch nie ma nowych wersji dla procesorów Intela. Na Linuksie bez
karty graficznej polecenie `export PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu` przed instalacją daje znacznie mniejszy PyTorch.

Testy: `pytest`. Uruchamiają laboratoria 1-4 od nowa, porównują liczby z zapisanymi i sprawdzają liczby w tym pliku oraz na stronach laboratoriów.
Notatnik uruchamia `pytest --nbmake notebooks`.

## Struktura

```text
labs/              osobny folder na każde laboratorium: opis, skrypt, rysunek, liczby
notebooks/         tour.ipynb, dane osobowe w pojedynczych zgłoszeniach krok po kroku
src/nlplabs/
  tokens.py        lista całych słów, kodowanie par bajtów
  ngrams.py        wygładzanie, perpleksja, mieszanka modeli
  entities.py      wygenerowane zgłoszenia, wyrażenie regularne, regresja logistyczna, CRF
  sentiment.py     naiwny Bayes, najbliżsi sąsiedzi, walidacja krzyżowa
  translation.py   LSTM z mechanizmem uwagi i bez niego, chrF
  finetuning.py    wygenerowane wpisy z logów, LoRA
  speech.py        spektrogram melowy, GRU z CTC, odsetek błędnych słów i znaków
  voice.py         Griffin-Lim, pasma melowe, melodia zdania
data/              deklaracja, recenzje, pary zdań, źródła i licencje
tests/             teksty, warstwy i dźwięki ze znanymi odpowiedziami, liczby w tekstach
```

## Ograniczenia

- Sieci w laboratoriach 5 i 7 są małe i były uczone na procesorze. Pokazują, jak działa metoda, a nie jaki wynik można nią osiągnąć.
- Zgłoszenia w laboratorium 3 i logi w laboratorium 6 są wygenerowane. Prawdziwe mają więcej układów i więcej błędów.
- W laboratorium 8 słowa odczytuje sieć. Człowiek może usłyszeć różnice, które ona pomija.

## O projekcie

Zadania z przedmiotu Przetwarzanie języka naturalnego na Politechnice Lubelskiej, semestr zimowy 2026/2027. Notatniki przygotowane na zajęcia nie
wchodzą w skład tego repozytorium. Teksty, nagrania i ich licencje opisuje [`data/README.md`](data/README.md).

Kontakt: [mail@kkkaxia.com](mailto:mail@kkkaxia.com), [LinkedIn](https://www.linkedin.com/in/kateryna-zinchuk-951a0134a)

<p align="right">(<a href="#readme-top">do góry</a>)</p>
