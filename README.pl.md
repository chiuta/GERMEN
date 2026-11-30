# GERMEN

**Wytrenuj mały model językowy od zera, w czystym Ruście, na zwykłym procesorze.**

Bez Pythona, bez CUDA, bez łańcucha narzędzi C ani C++, bez konta, bez dostępu do sieci, bez telemetrii.
Jeden plik binarny, jeden plik tekstowy, jedno polecenie. Zbudowany na [Burn](https://burn.dev) 0.22 z jego czysto rustowym
backendem procesorowym `flex`.

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · [Українська](README.uk.md) · [Romani čhib](README.rmy.md) · [Türkçe](README.tr.md) · [Qırımtatarca](README.crh.md) · [Русский](README.ru.md) · [Српски](README.sr.md) · [Slovenčina](README.sk.md) · [Български](README.bg.md) · [Hrvatski](README.hr.md) · [Ελληνικά](README.el.md) · [ייִדיש](README.yi.md) · [Čeština](README.cs.md) · **Polski** · [Հայերեն](README.hy.md) · [Русиньскый язык](README.rue.md) · [Shqip](README.sq.md) · [Македонски](README.mk.md) · [Esperanto](README.eo.md) · [Latina](README.la.md)

🌐 **Strona:** <https://germen.chiuta.ro> · [demo Studia na żywo](https://germen.chiuta.ro/demo.html)

## Czym jest — a czym nie jest

GERMEN trenuje sieć w stylu GPT (RMSNorm, pozycje rotacyjne, warstwa w przód z kwadratowym ReLU, bez wyrazów wolnych)
na **tokenach**. Domyślnie token to **bajt**: słownik tworzy 256 wartości bajtu, więc dowolny
tekst — również z rumuńskimi znakami diakrytycznymi — działa bez żadnych przygotowań. Z opcją `--tokenizer bpe` GERMEN
najpierw uczy się z twojego własnego tekstu słownika BPE na poziomie bajtów (do 65 536 tokenów), dzięki czemu to samo
okno kontekstu mieści kilkakrotnie więcej tekstu (zwykle 3–4× dla zwykłej prozy). Tokenizer
jest zapisywany razem z modelem.

To **warsztat do nauki i eksperymentów** oraz baza do badań: w ciągu kilku minut możesz obserwować, jak
sieć przechodzi od losowego szumu do ortografii, interpunkcji i stylu twojego tekstu.
To **nie** jest fabryka chatbotów. Model o 1–25 milionach parametrów, wytrenowany na kilkuset
megabajtach, uczy się *formy* tekstu (słów, fragmentów gramatyki, układu), a nie wiedzy o świecie ani
rozmowy. Użyteczni asystenci wymagają o rzędy wielkości więcej mocy obliczeniowej, niż oferuje procesor stacjonarny.

## Szybki start

Potrzebujesz Rusta 1.95 lub nowszego ([rustup.rs](https://rustup.rs); w systemie Windows wymaga on też
Visual Studio Build Tools). Następnie:

```bash
cargo build --release
./target/release/germen bench                      # how fast is THIS computer?
./target/release/germen bench --scaling            # ...and how does it grow with the number of threads?
./target/release/germen train --demo --preset micro --steps 300
./target/release/germen generate                   # text from the model you just trained
```

W systemie Windows użyj `target\release\germen.exe`. Gotowe pliki binarne są dołączone do wydań.

Trenuj na własnym tekście — dowolny plik, dowolny język:

```bash
germen train --data my-corpus.txt --preset mini --tokenizer bpe --vocab 4096 --steps 5000 --out my-model
germen generate --model my-model --prompt "Era odată " --max-new 400
```

Naciśnij **Ctrl-C** podczas treningu: program dokończy bieżący krok, zapisze stan i zakończy działanie. Później kontynuuj
tym samym poleceniem plus `--resume`: wagi, licznik kroków i stan AdamW zostają przywrócone, więc
trening toczy się dalej bez skoku straty towarzyszącego zimnemu restartowi (losowe okna tekstu są losowane na nowo).

Ponowne uruchomienie tego samego polecenia `train` *bez* `--resume` jest odrzucane, aby nie mogło
przez pomyłkę zastąpić wytrenowanego modelu; dodaj `--overwrite`, aby celowo zacząć od nowa.

## Okno: GERMEN Studio

Wolisz okno od wiersza poleceń?

```bash
germen ui
```

otwiera **GERMEN Studio**: wybierz tekst, naciśnij **Start training** i patrz, jak model się uczy — krzywa
straty, szybkość i próbki tego, co sieć pisze w miarę poprawy. To samo okno generuje
tekst z twoich modeli, sprawdza i naprawia ich pliki oraz mierzy szybkość twojego komputera, tym
samym kodem co powyższe polecenia. Występuje w ośmiu językach, w wersji jasnej i ciemnej, mieści się w
oknie wielkości telefonu, jak i na szerokim ekranie, i jest zaprojektowane do obsługi z klawiatury oraz za pomocą czytnika
ekranu.

To jeden mały serwer, który nasłuchuje wyłącznie na `127.0.0.1`, i jedna strona, którą udostępnia: nic do
zainstalowania, nic do pobrania, nic nigdzie nie jest wysyłane. Adres, który wypisuje, zawiera sekret ważny
tylko dla tego uruchomienia, więc polecenia może mu wydawać tylko okno otwarte z tym adresem (lub ty). Modele i
teksty są przechowywane w `~/GERMEN` (`--workspace` to zmienia); `--no-open` tylko wypisuje adres. Jak
jest zabezpieczony i resztę: [docs/STUDIO.md](docs/STUDIO.md).

## Polecenia

| polecenie | co robi |
|---|---|
| `germen info` | wykryte procesory i poziom SIMD, rozmiary modeli i pamięć na wagi |
| `germen bench` | mierzy czas rzeczywistych kroków treningu dla każdego rozmiaru modelu i ekstrapoluje czas dla 100 M i 1 B tokenów; `--scaling` powtarza pomiar z 1, 2, 4, … wątkami i wypisuje krzywą przyspieszenia; `--json FILE` zapisuje liczby |
| `germen demo-corpus` | zapisuje syntetyczny rumuński korpus wygenerowany z małej gramatyki (`--size-mb`) |
| `germen train` | trenuje od zera (`--data FILE` lub `--demo`) albo kontynuuje z `--resume` |
| `germen generate` | próbkuje tekst z wytrenowanego modelu, z pamięcią podręczną klucz/wartość (`--temperature`, `--top-k`, `--prompt`) |
| `germen verify` | sprawdza punkt kontrolny: rozmiar i SHA-256 każdego pliku względem `meta.json` (to, co wypisuje `sha256sum`); `--recover` kończy przerwany zapis, nie potrzebując żadnego tekstu |
| `germen ui` | otwiera GERMEN Studio, interfejs graficzny: serwer wyłącznie na `127.0.0.1` i własne okno (`--workspace`, `--port`, `--no-open`); zob. [docs/STUDIO.md](docs/STUDIO.md) |

Opcje treningu warte poznania: `--tokenizer byte|bpe` i `--vocab N` (rozmiar BPE); `--batch` i
`--accum` (akumulacja gradientów: efektywna wsadowość to ich iloczyn, pamięć odpowiada samemu
`--batch`); `--replicas N` (kopie modelu, które dzielą każdą mikropartię między wątki; 0
= automatycznie, 1 = wyłączone; wybierz `--batch` co najmniej tak duży jak liczba wątków); `--grad-clip`
(globalna norma gradientu, domyślnie 1); `--lr`, `--warmup`, `--weight-decay`. `germen train --help` wypisuje
je wszystkie. Dodaj `--threads N` do dowolnego polecenia, aby ograniczyć liczbę wątków roboczych (domyślnie jest to
każdy procesor logiczny). Komunikaty wiersza poleceń są obecnie po rumuńsku.

## Rozmiary modeli

| ustawienie | parametry | warstwy × głowice × szerokość | wagi (f32) |
|---|---:|---|---:|
| `nano` | 0.85 M | 4 × 4 × 128 | 3 MiB |
| `micro` | 2.76 M | 6 × 6 × 192 | 11 MiB |
| `mini` | 10.82 M | 6 × 6 × 384 | 41 MiB |
| `small` | 25.44 M | 8 × 8 × 512 | 97 MiB |
| `base` | 85.35 M | 12 × 12 × 768 | 326 MiB |

Rozmiary dotyczą 256-tokenowego słownika bajtowego; słownik BPE o V tokenach dodaje
2·(V − 256)·width parametrów (osadzenie i głowica wyjściowa). Trening przechowuje też dwa momenty AdamW
(≈ 4× wagi) oraz aktywacje, które rosną wraz z `--batch` i `--seq`.

## Ile to trwa?

Koszt treningu to około **6 × parametry × tokeny** operacji zmiennoprzecinkowych (dla bajtów
1 MB tekstu = 1 M tokenów). Podziel przez to, co twój procesor naprawdę dostarcza, a otrzymasz czas.
`germen bench` mierzy dokładnie to na twoim komputerze.

Pomiar referencyjny — mała maszyna wirtualna z Linuksem z **2 rdzeniami** (AVX-512), partia 16 × 256,
słownik bajtowy, ustawienia domyślne (mediana pięciu przeplatanych uruchomień na hałaśliwej maszynie wirtualnej, więc ± 10 %):

| ustawienie | tokenów/s | efektywne GFLOPS | 100 M tokenów | 1 B tokenów |
|---|---:|---:|---:|---:|
| `nano` | 8,366 | 54 | 3.3 h | 1.4 d |
| `micro` | 3,981 | 79 | 7.0 h | 2.9 d |
| `mini` | 1,464 | 104 | 19.0 h | 7.9 d |
| `small` | 647 | 106 | 1.8 d | 18 d |

Przejście z 1 na 2 wątki przyspieszyło tu `mini` 2,04× (733 → 1494 tokenów/s; 1,41× z
`--replicas 1`), więc nie oczekuj, że 20 rdzeni da 20×. W obrębie jednego grafu iloczyny macierzy skalują się dobrze
(≈ 1,8× na dwóch wątkach), uwaga słabiej (≈ 1,2×), a RMSNorm, osadzenia rotacyjne i aktualizacja
AdamW prawie wcale; repliki z wersji 0.3 uruchamiają te części obok siebie, ale potrzebują
co najmniej tylu okien na partię, ile jest wątków. Jak daleko to sięga na wielu rdzeniach, nie zostało
zmierzone: do tego służy `germen bench --scaling` — wypisuje całą krzywą oraz
liczbę wątków, powyżej której nic się nie zyskuje. **Uruchom proszę na swoim komputerze `germen bench --scaling --json
bench.json`** — to jedyny sposób, by się dowiedzieć. Powszechna reguła kciuka dla
treningu optymalnego obliczeniowo to około 20 tokenów na parametr; małe modele trenuje się często na znacznie
większej liczbie.

Generowanie używa pamięci podręcznej klucz/wartość: 400 tokenów z `mini` zajmuje około 1 sekundy zamiast 15 na
tych samych dwóch rdzeniach.

## Jak to jest zbudowane

```
crates/germen-core   the library: config, model, tokenizer, bpe, data, train, gradients,
                     generate, checkpoint, bench
crates/germen-studio GERMEN Studio: the server and the page behind `germen ui` (standard library only)
crates/germen-cli    the `germen` command line (clap)
```

* **Backend** — `flex` z Burn: czysty Rust, iloczyny macierzy przez crate `gemm`, jądra SIMD
  (AVX2/AVX-512/SSE, NEON) wybierane **w czasie działania**, wielowątkowość z rayon. Ogólna
  kompilacja dla x86-64 nadal więc używa AVX2 na procesorze, który ją ma.
* **Model** — bloki z wstępną normalizacją, połączona projekcja QKV, uwaga przyczynowa, osadzenia rotacyjne,
  niewiązana głowica wyjściowa, inicjalizacja w stylu GPT-2 (projekcje wyjściowe skalowane przez `1/√(2·layers)`).
  Trening używa blokowej uwagi przyczynowej, która nigdy nie oblicza części powyżej przekątnej
  (całe kroki szybsze o 8–28 % na dwóch rdzeniach, zależnie od rozmiaru modelu; te same wartości i
  gradienty); ewaluacja używa połączonego jądra Burn, a generowanie pamięci podręcznej klucz/wartość.
* **Tokenizer** — bajty albo BPE na poziomie bajtów z pretokenizerem podobnym do GPT-2 (spacja przykleja się do
  następnego słowa, scalenia nigdy nie przekraczają granicy słowa). Trening słownika jest deterministyczny i
  używa wyłącznie części treningowej tekstu; kodowanie jest równoległe; każda sekwencja bajtów przechodzi tam i z powrotem bez strat.
* **Trening** — AdamW (β₂ = 0.95), liniowa rozgrzewka, potem zanik kosinusowy, obcinanie gradientu
  według normy globalnej, akumulacja gradientów, walidacja na stałych oknach (podawana w natach na token i
  bitach na bajt), atomowe punkty kontrolne, postęp przez wywołania zwrotne `Event`, aby graficzny interfejs
  mógł użyć tej samej pętli.
* **Wątki** — całe polecenie działa jako jeden robotnik własnej puli wątków, co uruchamia równoległe
  pętle bez przekazywania między wątkami (+ 7 % dla `mini` do + 25 % dla `nano` na dwóch rdzeniach). Ponadto
  każda mikropartia jest dzielona na **repliki równoległe względem danych**: kopie modelu, każda
  z własnym grafem autodiff, wykonują przebieg w przód i wstecz na różnych wątkach, a ich
  gradienty są dodawane w ustalonej kolejności, więc przebieg jest powtarzalny dla danej liczby wątków i
  replik (+ 23 % do + 44 % na dwóch rdzeniach, zależnie od modelu, z niższym szczytem pamięci;
  `--replicas 1` daje zwykły krok). Rozdzielanie mikropartii między wątki, które wszystkie dzieliły jeden
  graf, wypróbowano w 0.2 i odrzucono; zob. [docs/PLAN.md](docs/PLAN.md).
* **Punkt kontrolny** — folder z `config.json`, `weights.bpk` (burnpack z Burn, f32),
  `optimizer.bpk` (momenty AdamW), `tokenizer.json` i `meta.json`. Punkty kontrolne zapisane przez wersję
  0.1 nadal się wczytują. Od 0.4 `meta.json` zapisuje też rozmiar i SHA-256 pozostałych plików,
  sprawdzane przy każdym wczytaniu: uszkodzony, obcięty lub pomieszany plik jest wskazany w błędzie; starsze
  punkty kontrolne wczytują się bez sprawdzenia.
* **Studio** — `germen ui` uruchamia mały serwer HTTP napisany wyłącznie na bibliotece standardowej, powiązany
  z `127.0.0.1`, i udostępnia jedną samodzielną stronę (styl, skrypt i osiem języków w środku; niczego
  nie ładuje). Strona uruchamia ten sam kod treningu, generowania i pomiaru co wiersz
  poleceń i śledzi go przez zdarzenia. Kto może rozmawiać z serwerem: sekret w adresie (po
  `#`, którego przeglądarka nigdy nie wysyła), nagłówki `Host` i `Origin` oraz
  Content-Security-Policy, która pozwala uruchomić dokładnie jeden skrypt; każda z tych bram jest atakowana
  testami przez prawdziwe gniazdo i kolejno wyłączana przez 18 dowodów mutacyjnych, które testy muszą
  wykryć ([docs/STUDIO.md](docs/STUDIO.md)).
* **Testy** — 251 testów (testy jednostkowe biblioteki, wiersza poleceń i Studia oraz
  przebiegi end-to-end prawdziwego pliku binarnego i serwera przez gniazdo), wśród nich: uwaga jest
  przyczynowa, uwaga blokowa równa się uwadze Burn (wartości i gradienty), generowanie z pamięcią podręczną równa się
  pełnemu przebiegowi w przód, zakumulowane mikropartie równają się jednej dużej partii, repliki dają
  gradienty jednego wielkiego grafu, a przebieg jest powtarzalny co do bitu, krok optymalizatora po
  ponownym wczytaniu stanu AdamW równa się krokowi nieprzerwanego przebiegu, punkt kontrolny nigdy nie zostaje
  zapisany w połowie, a wagi nieskończone lub nienumeryczne nigdy nie są zapisywane, wrogie pliki tokenizera i konfiguracji są
  odrzucane, każda sekwencja bajtów przeżywa pełny obieg BPE. Przestawiony bit w pliku punktu kontrolnego jest
  wychwycony, a plik wskazany, zaś zapis przerwany w dowolnym momencie jest dokończony lub odrzucony. Audyt
  adwersarialny znajduje się w [docs/AUDIT.md](docs/AUDIT.md).
* **Sprawdzone względem niezależnych implementacji** (0.6) — sieć, krok AdamW i tokenizer BPE
  zostały napisane od nowa w NumPy i czystym Pythonie i porównane liczba po liczbie: logity, strata,
  gradient każdego parametru (różnicami skończonymi) i pięć kroków optymalizatora zgadzają się
  z dokładnością do zaokrągleń (błąd względny poniżej 10⁻⁴), a każde scalenie tokenizera jest identyczne. Na
  znakowej recepturze Szekspira z README nanoGPT model `nano` osiąga około 1,72 nata na
  bajt wobec 1,88 dokumentowanych przez nanoGPT (receptury się różnią: zob. część IV
  [docs/AUDIT.md](docs/AUDIT.md)). Zanik wag dotyczy tylko macierzy, a zatrzymany i wznowiony
  przebieg jest identyczny z nieprzerwanym. Szybkość względem innych frameworków oraz większe modele względem
  bazowego poziomu GPU nanoGPT nie były porównywane.

## Ograniczenia (wersja 0.6)

* Sumy kontrolne chronią przed przypadkami (przestawiony bit, obcięty plik, pliki z dwóch różnych
  zapisów), a nie przed kimś, kto potrafi edytować także `meta.json`; punktów kontrolnych zapisanych przed 0.4
  nie można zweryfikować.
* Cały korpus jest wczytywany do pamięci (jako 16-bitowe identyfikatory tokenów); korpusy mapowane w pamięci, większe niż
  RAM, są planowane.
* W obrębie jednego grafu kilka operacji kroku (RMSNorm, osadzenia rotacyjne, aktualizacja AdamW)
  nie wykorzystuje dobrze dodatkowych rdzeni; repliki to ukrywają, gdy `--batch` jest co najmniej równy liczbie wątków, ale
  jak daleko to sięga na wielu rdzeniach, nie zostało jeszcze zmierzone.
* Brak mieszanej precyzji i brak backendu GPU.
* Korpus `demo` jest syntetyczny i maleńki: dowodzi, że potok się uczy, nic więcej.
* Jeszcze niemierzone w systemach Windows, macOS ani na maszynie z wieloma rdzeniami — jak pomóc, zob. wyżej.
* GERMEN Studio uruchomiono w prawdziwej przeglądarce wyłącznie w systemie Linux i tylko w Chromium; w systemach Windows i
  macOS jego testy przechodzą w CI, ale nikt jeszcze nie używał tam jego okna ani nie używał go
  z czytnikiem ekranu.

Zob. [CHANGELOG.md](CHANGELOG.md), [docs/PLAN.md](docs/PLAN.md), [docs/AUDIT.md](docs/AUDIT.md) i
[docs/STUDIO.md](docs/STUDIO.md). Wkład jest mile widziany — otwarte zgłoszenia to dobry początek
([CONTRIBUTING.md](CONTRIBUTING.md)).

## Licencja

MIT — zob. [LICENSE](LICENSE). Copyright © 2026 Alexandru-Ionuț Chiuță (Alexio).
