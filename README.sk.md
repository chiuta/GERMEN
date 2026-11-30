# GERMEN

**Natrénujte malý jazykový model od nuly, v čistom Ruste, na obyčajnom procesore.**

Bez Pythonu, bez CUDA, bez nástrojov C alebo C++, bez účtu, bez prístupu k sieti, bez telemetrie.
Jeden binárny súbor, jeden textový súbor, jeden príkaz. Postavený na [Burn](https://burn.dev) 0.22 s jeho čisto rustovým
procesorovým backendom `flex`.

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · [Українська](README.uk.md) · [Romani čhib](README.rmy.md) · [Türkçe](README.tr.md) · [Qırımtatarca](README.crh.md) · [Русский](README.ru.md) · [Српски](README.sr.md) · **Slovenčina** · [Български](README.bg.md) · [Hrvatski](README.hr.md) · [Ελληνικά](README.el.md) · [ייִדיש](README.yi.md) · [Čeština](README.cs.md) · [Polski](README.pl.md) · [Հայերեն](README.hy.md) · [Русиньскый язык](README.rue.md) · [Shqip](README.sq.md) · [Македонски](README.mk.md) · [Esperanto](README.eo.md) · [Latina](README.la.md)

🌐 **Webová stránka:** <https://germen.chiuta.ro> · [živé demo Studia](https://germen.chiuta.ro/demo.html)

## Čo to je — a čo nie je

GERMEN trénuje sieť v štýle GPT (RMSNorm, rotačné pozície, ReLU na druhú vo feed-forward vrstve, bez biasov)
nad **tokenmi**. Štandardne je token jeden **bajt**: slovník tvorí 256 hodnôt bajtu, takže akýkoľvek
text — vrátane rumunských diakritických znamienok — funguje bez akejkoľvek prípravy. S `--tokenizer bpe` sa GERMEN
najprv z vášho vlastného textu naučí slovník BPE na úrovni bajtov (do 65 536 tokenov), takže rovnaké
kontextové okno pojme niekoľkonásobne viac textu (zvyčajne 3–4× pri bežnej próze). Tokenizér sa
ukladá spolu s modelom.

Je to **dielňa na učenie a experimentovanie** a základ pre výskum: v priebehu pár minút môžete sledovať,
ako sa sieť z náhodného šumu dostane k pravopisu, interpunkcii a štýlu vášho textu.
**Nie je** to továreň na chatboty. Model s 1–25 miliónmi parametrov natrénovaný na niekoľkých stovkách
megabajtov sa učí *tvar* textu (slová, zlomky gramatiky, usporiadanie), nie znalosti o svete ani
konverzáciu. Užitoční asistenti potrebujú o rády viac výpočtového výkonu, než ponúka stolný procesor.

## Rýchly štart

Potrebujete Rust 1.95 alebo novší ([rustup.rs](https://rustup.rs); vo Windowse si vyžiada aj
Visual Studio Build Tools). Potom:

```bash
cargo build --release
./target/release/germen bench                      # how fast is THIS computer?
./target/release/germen bench --scaling            # ...and how does it grow with the number of threads?
./target/release/germen train --demo --preset micro --steps 300
./target/release/germen generate                   # text from the model you just trained
```

Vo Windowse použite `target\release\germen.exe`. Vopred zostavené binárne súbory sú priložené k vydaniam.

Trénujte na vlastnom texte — ľubovoľný súbor, ľubovoľný jazyk:

```bash
germen train --data my-corpus.txt --preset mini --tokenizer bpe --vocab 4096 --steps 5000 --out my-model
germen generate --model my-model --prompt "Era odată " --max-new 400
```

Počas tréningu stlačte **Ctrl-C**: dokončí aktuálny krok, uloží a skončí. Neskôr pokračujte
rovnakým príkazom s pridaným `--resume`: obnovia sa váhy, počítadlo krokov a stav AdamW, takže
tréning pokračuje bez skoku straty, aký prináša studený reštart (náhodné okná textu sa losujú nanovo).

Opätovné spustenie rovnakého príkazu `train` *bez* `--resume` sa odmietne, aby sa natrénovaný model
nedal omylom nahradiť; pridajte `--overwrite`, ak chcete začať odznova zámerne.

## Okno: GERMEN Studio

Uprednostňujete okno pred príkazovým riadkom?

```bash
germen ui
```

otvorí **GERMEN Studio**: vyberte text, stlačte **Start training** a sledujte, ako sa model učí — krivku
straty, rýchlosť a vzorky toho, čo sieť píše, keď sa zlepšuje. To isté okno píše
text z vašich modelov, kontroluje a opravuje ich súbory a meria rýchlosť vášho počítača, pričom
používa rovnaký kód ako príkazy vyššie. Je dostupné v ôsmich jazykoch, svetlé aj tmavé, zmestí sa do
okna veľkosti telefónu rovnako ako na široký displej a je vytvorené na používanie klávesnicou aj
čítačkou obrazovky.

Je to jeden malý server, ktorý počúva iba na `127.0.0.1`, a jedna stránka, ktorú poskytuje: nič na
inštaláciu, nič na sťahovanie, nič sa nikam neodosiela. Adresa, ktorú vypíše, obsahuje tajomstvo, ktoré
platí iba pre tento beh, takže príkazy mu môže dávať len okno otvorené s ňou (alebo vy). Modely a
texty sa ukladajú v `~/GERMEN` (`--workspace` to mení); `--no-open` iba vypíše adresu. Ako je
zabezpečený a ostatné: [docs/STUDIO.md](docs/STUDIO.md).

## Príkazy

| príkaz | čo robí |
|---|---|
| `germen info` | zistené procesory a úroveň SIMD, veľkosti modelov a pamäť pre váhy |
| `germen bench` | meria čas skutočných tréningových krokov pre každú veľkosť modelu a extrapoluje čas pre 100 M a 1 B tokenov; `--scaling` zopakuje meranie s 1, 2, 4, … vláknami a vypíše krivku zrýchlenia; `--json FILE` uloží čísla |
| `germen demo-corpus` | zapíše syntetický rumunský korpus vygenerovaný z malej gramatiky (`--size-mb`) |
| `germen train` | trénuje od nuly (`--data FILE` alebo `--demo`), alebo pokračuje s `--resume` |
| `germen generate` | vzorkuje text z natrénovaného modelu s medzipamäťou kľúč/hodnota (`--temperature`, `--top-k`, `--prompt`) |
| `germen verify` | kontroluje kontrolný bod: veľkosť a SHA-256 každého súboru oproti `meta.json` (to, čo vypíše `sha256sum`); `--recover` dokončí prerušené ukladanie, bez potreby akéhokoľvek textu |
| `germen ui` | otvorí GERMEN Studio, grafické rozhranie: server iba na `127.0.0.1` a vlastné okno (`--workspace`, `--port`, `--no-open`); pozri [docs/STUDIO.md](docs/STUDIO.md) |

Možnosti tréningu, ktoré stojí za to poznať: `--tokenizer byte|bpe` a `--vocab N` (veľkosť BPE); `--batch` a
`--accum` (akumulácia gradientov: efektívny batch je ich súčin, pamäť je len tá
z `--batch`); `--replicas N` (kópie modelu, ktoré si medzi vlákna delia každý mikro-batch; 0
= automaticky, 1 = vypnuté; zvoľte `--batch` aspoň taký veľký, ako je počet vlákien); `--grad-clip`
(globálna norma gradientu, štandardne 1); `--lr`, `--warmup`, `--weight-decay`. `germen train --help` vypíše
všetky. Pridajte `--threads N` k ľubovoľnému príkazu na obmedzenie počtu pracovných vlákien (štandardne je to
každý logický procesor). Hlásenia príkazového riadka sú zatiaľ po rumunsky.

## Veľkosti modelov

| predvoľba | parametre | vrstvy × hlavy × šírka | váhy (f32) |
|---|---:|---|---:|
| `nano` | 0.85 M | 4 × 4 × 128 | 3 MiB |
| `micro` | 2.76 M | 6 × 6 × 192 | 11 MiB |
| `mini` | 10.82 M | 6 × 6 × 384 | 41 MiB |
| `small` | 25.44 M | 8 × 8 × 512 | 97 MiB |
| `base` | 85.35 M | 12 × 12 × 768 | 326 MiB |

Veľkosti platia pre bajtový slovník s 256 tokenmi; slovník BPE s V tokenmi pridá
2·(V − 256)·šírka parametrov (embedding a výstupná hlava). Tréning navyše uchováva dva momentové odhady
AdamW (≈ 4× váhy) plus aktivácie, ktoré rastú s `--batch` a `--seq`.

## Ako dlho to trvá?

Cena tréningu je približne **6 × parametre × tokeny** operácií s pohyblivou rádovou čiarkou (pri bajtoch
1 MB textu = 1 M tokenov). Vydeľte tým, čo váš procesor skutočne dodá, a máte čas.
`germen bench` presne toto meria na vašom stroji.

Referenčné meranie — malý virtuálny stroj s Linuxom s **2 jadrami** (AVX-512), batch 16 × 256,
bajtový slovník, predvolené nastavenia (medián piatich striedavých behov na rušnom VM, teda ± 10 %):

| predvoľba | tokenov/s | efektívne GFLOPS | 100 M tokenov | 1 B tokenov |
|---|---:|---:|---:|---:|
| `nano` | 8,366 | 54 | 3.3 h | 1.4 d |
| `micro` | 3,981 | 79 | 7.0 h | 2.9 d |
| `mini` | 1,464 | 104 | 19.0 h | 7.9 d |
| `small` | 647 | 106 | 1.8 d | 18 d |

Prechod z 1 na 2 vlákna tu zrýchlil `mini` 2,04× (733 → 1 494 tokenov/s; 1,41× s
`--replicas 1`), takže nečakajte, že 20 jadier dá 20×. V rámci jedného grafu sa násobenie matíc škáluje dobre
(≈ 1,8× na dvoch vláknach), pozornosť menej (≈ 1,2×) a RMSNorm, rotačné embeddingy a aktualizácia AdamW
takmer vôbec; repliky z verzie 0.3 tieto časti vykonávajú súbežne, ale potrebujú
aspoň toľko okien na batch, koľko je vlákien. Ako ďaleko to pokračuje na mnohých jadrách, sa
nezmeralo: na to slúži `germen bench --scaling` — vypíše celú krivku a
počet vlákien, nad ktorý sa už nič nezíska. **Spustite prosím `germen bench --scaling --json
bench.json` na svojom stroji** — je to jediný spôsob, ako to zistiť. Bežné pravidlo pre
výpočtovo optimálny tréning je približne 20 tokenov na parameter; malé modely sa často trénujú na oveľa
viac.

Generovanie používa medzipamäť kľúč/hodnota: 400 tokenov z `mini` trvá približne 1 sekundu namiesto 15 na
tých istých dvoch jadrách.

## Ako je postavený

```
crates/germen-core   the library: config, model, tokenizer, bpe, data, train, gradients,
                     generate, checkpoint, bench
crates/germen-studio GERMEN Studio: the server and the page behind `germen ui` (standard library only)
crates/germen-cli    the `germen` command line (clap)
```

* **Backend** — `flex` z Burnu: čistý Rust, násobenie matíc cez crate `gemm`, jadrá SIMD
  (AVX2/AVX-512/SSE, NEON) vyberané **za behu**, viacvláknové s rayonom. Generický zostavený x86-64
  binárny súbor teda stále používa AVX2 na procesore, ktorý ho má.
* **Model** — bloky s normalizáciou pred vrstvou, zlúčená projekcia QKV, kauzálna pozornosť, rotačné embeddingy,
  nezviazaná výstupná hlava, inicializácia v štýle GPT-2 (výstupné projekcie škálované `1/√(2·layers)`).
  Tréning používa blokovú kauzálnu pozornosť, ktorá nikdy nepočíta časť nad uhlopriečkou
  (celé kroky o 8–28 % rýchlejšie na dvoch jadrách, podľa veľkosti modelu; rovnaké hodnoty a
  gradienty); vyhodnotenie používa zlúčené jadro Burnu a generovanie medzipamäť kľúč/hodnota.
* **Tokenizér** — bajty, alebo BPE na úrovni bajtov s pretokenizérom podobným GPT-2 (medzera sa lepí na
  nasledujúce slovo, zlúčenia nikdy neprekračujú hranicu slova). Trénovanie slovníka je deterministické a
  používa iba trénovaciu časť textu; kódovanie je paralelné; každá postupnosť bajtov prejde spiatočnou cestou bez straty.
* **Tréning** — AdamW (β₂ = 0.95), lineárny rozbeh a potom kosínusový útlm, orezávanie gradientu podľa globálnej
  normy, akumulácia gradientov, validácia na pevných oknách (uvádzaná v natoch na token a
  bitoch na bajt), atómové kontrolné body, priebeh cez spätné volania `Event`, aby grafické
  rozhranie mohlo použiť tú istú slučku.
* **Vlákna** — celý príkaz beží ako jeden pracovník vlastného fondu vlákien, ktorý spúšťa paralelné
  slučky bez odovzdávania medzi vláknami (+ 7 % pri `mini` až + 25 % pri `nano` na dvoch jadrách). Navyše
  sa každý mikro-batch rozdelí na **dátovo paralelné repliky**: kópie modelu, každá
  s vlastným autodiff grafom, vykonávajú forward a backward na rôznych vláknach a ich
  gradienty sa sčítavajú v pevnom poradí, takže beh je reprodukovateľný pre daný počet vlákien a
  replík (+ 23 % až + 44 % na dvoch jadrách, podľa modelu, s nižším vrcholom pamäte;
  `--replicas 1` dá obyčajný krok). Rozdeľovanie mikro-batchov na vlákna, ktoré všetky zdieľali jeden
  graf, sa skúšalo vo verzii 0.2 a zamietlo; pozri [docs/PLAN.md](docs/PLAN.md).
* **Kontrolný bod** — priečinok s `config.json`, `weights.bpk` (burnpack z Burnu, f32),
  `optimizer.bpk` (momenty AdamW), `tokenizer.json` a `meta.json`. Kontrolné body zapísané verziou
  0.1 sa stále načítajú. Od 0.4 `meta.json` zaznamenáva aj veľkosť a SHA-256 ostatných súborov,
  kontrolované pri každom načítaní: poškodený, skrátený alebo zamiešaný súbor je pomenovaný v chybe;
  staršie kontrolné body sa načítajú bez kontroly.
* **Studio** — `germen ui` spúšťa malý HTTP server napísaný len so štandardnou knižnicou, viazaný
  na `127.0.0.1`, a poskytuje jednu samostatnú stránku (štýl, skript a osem jazykov vo vnútri; nič
  nenačítava). Stránka spúšťa ten istý kód tréningu, generovania a merania ako príkazový
  riadok a sleduje ho cez udalosti. Kto smie so serverom komunikovať: tajomstvo v adrese (za
  `#`, ktoré prehliadač nikdy neodosiela), hlavičky `Host` a `Origin` a
  Content-Security-Policy, ktorá umožní spustiť práve jeden skript; každú z týchto brán napádajú
  testy cez skutočný socket a postupne ju vypína 18 mutačných dôkazov, ktoré testy musia
  zaznamenať ([docs/STUDIO.md](docs/STUDIO.md)).
* **Testy** — 251 testov (jednotkové testy knižnice, príkazového riadka a Studia a
  end-to-end behy skutočného binárneho súboru a servera cez socket), medzi nimi: pozornosť je
  kauzálna, bloková pozornosť sa rovná pozornosti Burnu (hodnoty a gradienty), generovanie s medzipamäťou sa rovná
  úplnému prechodu dopredu, akumulované mikro-batche sa rovnajú jednému veľkému batchu, repliky dávajú
  gradienty jedného veľkého grafu a beh je reprodukovateľný bit po bite, krok optimalizátora po
  opätovnom načítaní stavu AdamW sa rovná kroku neprerušeného behu, kontrolný bod sa nikdy nenechá
  napoly zapísaný a nekonečné či nečíselné váhy sa nikdy neukladajú, nepriateľské súbory tokenizéra a konfigurácie sa
  odmietnu, každá postupnosť bajtov prežije spiatočnú cestu BPE. Prevrátený bit v súbore kontrolného bodu sa
  zachytí a súbor sa pomenuje a ukladanie prerušené v ktoromkoľvek okamihu sa dokončí alebo zahodí.
  Adverzárny audit je v [docs/AUDIT.md](docs/AUDIT.md).
* **Overené voči nezávislým implementáciám** (0.6) — sieť, krok AdamW a tokenizér
  BPE boli prepísané v NumPy a čistom Pythone a porovnané číslo po čísle: logity,
  strata, gradient každého parametra (konečnými diferenciami) a päť krokov optimalizátora
  sa zhodujú do zaokrúhlenia (relatívna chyba pod 10⁻⁴) a každé zlúčenie tokenizéra je identické.
  Na znakovom recepte so Shakespearom z README nanoGPT dosiahne model `nano` približne 1,72 nata na
  bajt oproti 1,88, ktoré dokumentuje nanoGPT (recepty sa líšia: pozri časť IV
  [docs/AUDIT.md](docs/AUDIT.md)). Váhový rozpad sa dostane iba k maticiam a zastavený a obnovený
  beh je identický s neprerušeným. Rýchlosť voči iným frameworkom a väčšie modely voči
  GPU základu nanoGPT sa neporovnávali.

## Obmedzenia (verzia 0.6)

* Kontrolné súčty chránia pred nehodami (prevrátený bit, skrátený súbor, súbory dvoch rôznych
  uložení), nie pred niekým, kto vie upraviť aj `meta.json`; kontrolné body zapísané pred 0.4
  nemožno overiť.
* Celý korpus sa načíta do pamäte (ako 16-bitové identifikátory tokenov); korpusy mapované do pamäte väčšie ako
  RAM sú plánované.
* V rámci jedného grafu viaceré operácie kroku (RMSNorm, rotačné embeddingy, aktualizácia AdamW)
  nevyužívajú ďalšie jadrá dobre; repliky to skrývajú, keď je `--batch` aspoň taký ako počet vlákien, ale
  ako ďaleko to pokračuje na mnohých jadrách, sa zatiaľ nezmeralo.
* Žiadna zmiešaná presnosť a žiadny backend pre GPU.
* Korpus `demo` je syntetický a drobný: dokazuje, že sa potrubie učí, nič viac.
* Zatiaľ nemerané vo Windowse, macOS ani na stroji s mnohými jadrami — pozri vyššie, ako pomôcť.
* GERMEN Studio sa spúšťalo v skutočnom prehliadači iba v Linuxe, a to iba v Chromiu; vo Windowse a
  macOS jeho testy v CI prechádzajú, ale jeho okno tam zatiaľ nikto nepoužil a nikto ho nepoužil
  s čítačkou obrazovky.

Pozri [CHANGELOG.md](CHANGELOG.md), [docs/PLAN.md](docs/PLAN.md), [docs/AUDIT.md](docs/AUDIT.md) a
[docs/STUDIO.md](docs/STUDIO.md). Príspevky sú vítané — otvorené issues sú dobrý začiatok
([CONTRIBUTING.md](CONTRIBUTING.md)).

## Licencia

MIT — pozri [LICENSE](LICENSE). Copyright © 2026 Alexandru-Ionuț Chiuță (Alexio).
