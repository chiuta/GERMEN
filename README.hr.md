# GERMEN

**Trenirajte mali jezični model od nule, u čistom Rustu, na običnom procesoru.**

Bez Pythona, bez CUDA-e, bez alata za C ili C++, bez računa, bez pristupa mreži, bez telemetrije.
Jedna izvršna datoteka, jedna tekstualna datoteka, jedna naredba. Izgrađen na [Burnu](https://burn.dev) 0.22 s njegovim čisto rustovskim
procesorskim pozadinskim sustavom `flex`.

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · [Українська](README.uk.md) · [Romani čhib](README.rmy.md) · [Türkçe](README.tr.md) · [Qırımtatarca](README.crh.md) · [Русский](README.ru.md) · [Српски](README.sr.md) · [Slovenčina](README.sk.md) · [Български](README.bg.md) · **Hrvatski** · [Ελληνικά](README.el.md) · [ייִדיש](README.yi.md) · [Čeština](README.cs.md) · [Polski](README.pl.md) · [Հայերեն](README.hy.md) · [Русиньскый язык](README.rue.md) · [Shqip](README.sq.md) · [Македонски](README.mk.md) · [Esperanto](README.eo.md) · [Latina](README.la.md)

🌐 **Web-stranica:** <https://germen.chiuta.ro> · [demo Studija uživo](https://germen.chiuta.ro/demo.html)

## Što je to — i što nije

GERMEN trenira mrežu u stilu GPT-a (RMSNorm, rotacijski položaji, kvadrirani ReLU u feed-forward dijelu, bez pomaka)
nad **tokenima**. Prema zadanim postavkama token je jedan **bajt**: rječnik čini 256 vrijednosti bajta, pa svaki
tekst — uključujući rumunjske dijakritičke znakove — radi bez ikakve pripreme. S `--tokenizer bpe` GERMEN
najprije iz vašeg vlastitog teksta nauči BPE rječnik na razini bajtova (do 65 536 tokena), tako da isti
kontekstni prozor sadrži nekoliko puta više teksta (obično 3–4× za običnu prozu). Tokenizator se
sprema zajedno s modelom.

To je **radionica za učenje i eksperimentiranje** i osnova za istraživanje: za nekoliko minuta možete gledati
kako mreža iz slučajnog šuma stiže do pravopisa, interpunkcije i stila vašeg teksta.
To **nije** tvornica chatbotova. Model od 1–25 milijuna parametara treniran na nekoliko stotina
megabajta uči *oblik* teksta (riječi, dijelove gramatike, raspored), a ne znanje o svijetu ni
razgovor. Korisni asistenti traže redove veličine više računalne snage nego što nudi stolno računalo.

## Brzi početak

Trebate Rust 1.95 ili noviji ([rustup.rs](https://rustup.rs); na Windowsima traži i
Visual Studio Build Tools). Zatim:

```bash
cargo build --release
./target/release/germen bench                      # how fast is THIS computer?
./target/release/germen bench --scaling            # ...and how does it grow with the number of threads?
./target/release/germen train --demo --preset micro --steps 300
./target/release/germen generate                   # text from the model you just trained
```

Na Windowsima koristite `target\release\germen.exe`. Unaprijed izgrađene izvršne datoteke priložene su izdanjima.

Trenirajte na vlastitom tekstu — bilo koja datoteka, bilo koji jezik:

```bash
germen train --data my-corpus.txt --preset mini --tokenizer bpe --vocab 4096 --steps 5000 --out my-model
germen generate --model my-model --prompt "Era odată " --max-new 400
```

Pritisnite **Ctrl-C** tijekom treniranja: dovršava trenutni korak, sprema i izlazi. Kasnije nastavite
istom naredbom uz `--resume`: vraćaju se težine, brojač koraka i stanje AdamW-a, pa
treniranje ide dalje bez skoka gubitka koji prati hladno ponovno pokretanje (nasumični prozori teksta izvlače se iznova).

Ponovno pokretanje iste naredbe `train` *bez* `--resume` se odbija, da se trenirani model ne bi
slučajno zamijenio; dodajte `--overwrite` da biste namjerno počeli ispočetka.

## Prozor: GERMEN Studio

Više volite prozor nego naredbeni redak?

```bash
germen ui
```

otvara **GERMEN Studio**: odaberite tekst, pritisnite **Start training** i gledajte kako model uči — krivulju
gubitka, brzinu i uzorke onoga što mreža piše kako napreduje. Isti prozor piše
tekst iz vaših modela, provjerava i popravlja njihove datoteke i mjeri brzinu vašeg računala, s
istim kodom kao naredbe iznad. Dostupan je na osam jezika, svijetao i taman, stane u
prozor veličine telefona kao i na širok zaslon, a napravljen je za uporabu tipkovnicom i
čitačem zaslona.

To je jedan mali poslužitelj koji sluša samo na `127.0.0.1` i jedna stranica koju poslužuje: ništa za
instalirati, ništa za preuzeti, ništa se nikamo ne šalje. Adresa koju ispisuje sadrži tajnu koja
vrijedi samo za ovo pokretanje, pa mu naredbe može davati samo prozor otvoren njome (ili vi). Modeli i
tekstovi čuvaju se u `~/GERMEN` (`--workspace` to mijenja); `--no-open` samo ispisuje adresu. Kako je
osiguran, i ostalo: [docs/STUDIO.md](docs/STUDIO.md).

## Naredbe

| naredba | što radi |
|---|---|
| `germen info` | otkriveni procesori i razina SIMD-a, veličine modela i memorija za težine |
| `germen bench` | mjeri vrijeme stvarnih koraka treniranja za svaku veličinu modela i ekstrapolira vrijeme za 100 M i 1 B tokena; `--scaling` ponavlja mjerenje s 1, 2, 4, … niti i ispisuje krivulju ubrzanja; `--json FILE` sprema brojeve |
| `germen demo-corpus` | zapisuje sintetički rumunjski korpus generiran iz male gramatike (`--size-mb`) |
| `germen train` | trenira od nule (`--data FILE` ili `--demo`), ili nastavlja s `--resume` |
| `germen generate` | uzorkuje tekst iz treniranog modela, s predmemorijom ključ/vrijednost (`--temperature`, `--top-k`, `--prompt`) |
| `germen verify` | provjerava kontrolnu točku: veličinu i SHA-256 svake datoteke prema `meta.json` (ono što ispisuje `sha256sum`); `--recover` dovršava prekinuto spremanje, bez potrebe za ikakvim tekstom |
| `germen ui` | otvara GERMEN Studio, grafičko sučelje: poslužitelj samo na `127.0.0.1` i vlastiti prozor (`--workspace`, `--port`, `--no-open`); vidi [docs/STUDIO.md](docs/STUDIO.md) |

Mogućnosti treniranja koje vrijedi znati: `--tokenizer byte|bpe` i `--vocab N` (veličina BPE-a); `--batch` i
`--accum` (akumulacija gradijenata: učinkovita serija je njihov umnožak, memorija je ona samo
od `--batch`); `--replicas N` (kopije modela koje dijele svaku mikroseriju među nitima; 0
= automatski, 1 = isključeno; odaberite `--batch` barem toliko velik koliko je niti); `--grad-clip`
(globalna norma gradijenta, zadano 1); `--lr`, `--warmup`, `--weight-decay`. `germen train --help` ih navodi
sve. Dodajte `--threads N` bilo kojoj naredbi da ograničite broj radnih niti (zadano je
svaki logički procesor). Poruke naredbenog retka za sada su na rumunjskom.

## Veličine modela

| predložak | parametri | slojevi × glave × širina | težine (f32) |
|---|---:|---|---:|
| `nano` | 0.85 M | 4 × 4 × 128 | 3 MiB |
| `micro` | 2.76 M | 6 × 6 × 192 | 11 MiB |
| `mini` | 10.82 M | 6 × 6 × 384 | 41 MiB |
| `small` | 25.44 M | 8 × 8 × 512 | 97 MiB |
| `base` | 85.35 M | 12 × 12 × 768 | 326 MiB |

Veličine vrijede za bajtni rječnik od 256 tokena; BPE rječnik od V tokena dodaje
2·(V − 256)·širina parametara (ugradnja i izlazna glava). Treniranje također čuva dvije procjene momenata
AdamW-a (≈ 4× težine) plus aktivacije, koje rastu s `--batch` i `--seq`.

## Koliko traje?

Cijena treniranja je oko **6 × parametri × tokeni** operacija s pomičnim zarezom (s bajtovima,
1 MB teksta = 1 M tokena). Podijelite onim što vaš procesor doista daje i dobivate vrijeme.
`germen bench` upravo to mjeri na vašem računalu.

Referentno mjerenje — mali virtualni stroj s Linuxom s **2 jezgre** (AVX-512), serija 16 × 256,
bajtni rječnik, zadane postavke (medijan pet izmjeničnih pokretanja na bučnom VM-u, dakle ± 10 %):

| predložak | tokena/s | učinkoviti GFLOPS | 100 M tokena | 1 B tokena |
|---|---:|---:|---:|---:|
| `nano` | 8,366 | 54 | 3.3 h | 1.4 d |
| `micro` | 3,981 | 79 | 7.0 h | 2.9 d |
| `mini` | 1,464 | 104 | 19.0 h | 7.9 d |
| `small` | 647 | 106 | 1.8 d | 18 d |

Prelazak s 1 na 2 niti ovdje je ubrzao `mini` 2,04× (733 → 1 494 tokena/s; 1,41× s
`--replicas 1`), pa nemojte očekivati da 20 jezgri daje 20×. Unutar jednog grafa množenja matrica dobro skaliraju
(≈ 1,8× na dvije niti), pažnja slabije (≈ 1,2×), a RMSNorm, rotacijske ugradnje i ažuriranje AdamW-a
jedva uopće; replike iz verzije 0.3 izvode te dijelove usporedno, ali trebaju
barem toliko prozora po seriji koliko ima niti. Dokle to doseže na mnogo jezgri nije
izmjereno: za to služi `germen bench --scaling` — ispisuje cijelu krivulju i
broj niti iznad kojeg se ništa ne dobiva. **Molimo vas da na svom računalu pokrenete `germen bench --scaling --json
bench.json`** — to je jedini način da se sazna. Uobičajeno pravilo za
računski optimalno treniranje je oko 20 tokena po parametru; mali modeli često se treniraju na mnogo
više.

Generiranje koristi predmemoriju ključ/vrijednost: 400 tokena iz `mini` traje oko 1 sekundu umjesto 15 na
istim dvjema jezgrama.

## Kako je izgrađen

```
crates/germen-core   the library: config, model, tokenizer, bpe, data, train, gradients,
                     generate, checkpoint, bench
crates/germen-studio GERMEN Studio: the server and the page behind `germen ui` (standard library only)
crates/germen-cli    the `germen` command line (clap)
```

* **Pozadinski sustav** — `flex` iz Burna: čisti Rust, množenja matrica preko paketa `gemm`, SIMD jezgre
  (AVX2/AVX-512/SSE, NEON) biraju se **tijekom izvođenja**, višenitno s rayonom. Generička x86-64
  izvedba stoga i dalje koristi AVX2 na procesoru koji ga ima.
* **Model** — blokovi s prethodnom normalizacijom, spojena QKV projekcija, kauzalna pažnja, rotacijske ugradnje,
  nevezana izlazna glava, inicijalizacija u stilu GPT-2 (izlazne projekcije skalirane s `1/√(2·layers)`).
  Treniranje koristi blokovsku kauzalnu pažnju koja nikad ne računa dio iznad dijagonale
  (cijeli koraci 8–28 % brži na dvije jezgre, ovisno o veličini modela; iste vrijednosti i
  gradijenti); evaluacija koristi Burnovu spojenu jezgru, a generiranje predmemoriju ključ/vrijednost.
* **Tokenizator** — bajtovi, ili BPE na razini bajtova s pretokenizatorom nalik GPT-2 (razmak se lijepi uz
  riječ koja slijedi, spajanja nikad ne prelaze riječ). Treniranje rječnika je determinističko i
  koristi samo trening dio teksta; kodiranje je paralelno; svaki niz bajtova vraća se bez gubitka.
* **Treniranje** — AdamW (β₂ = 0.95), linearno zagrijavanje pa kosinusno opadanje, ograničavanje gradijenta po globalnoj
  normi, akumulacija gradijenata, validacija na fiksnim prozorima (izvješćuje se u natima po tokenu i
  bitovima po bajtu), atomske kontrolne točke, napredak kroz povratne pozive `Event` da grafičko
  sučelje može ponovno koristiti istu petlju.
* **Niti** — cijela naredba radi kao jedan radnik vlastitog skupa niti, koji pokreće paralelne
  petlje bez predaje među nitima (+ 7 % za `mini` do + 25 % za `nano` na dvije jezgre). Povrh
  toga svaka se mikroserija dijeli na **podatkovno paralelne replike**: kopije modela, svaka
  sa svojim autodiff grafom, izvode forward i backward na različitim nitima, a njihovi
  se gradijenti zbrajaju utvrđenim redoslijedom, pa je pokretanje ponovljivo za zadani broj niti i
  replika (+ 23 % do + 44 % na dvije jezgre, ovisno o modelu, s nižim vrhom memorije;
  `--replicas 1` daje običan korak). Raspoređivanje mikroserija na niti koje sve dijele jedan
  graf isprobano je u 0.2 i odbačeno; vidi [docs/PLAN.md](docs/PLAN.md).
* **Kontrolna točka** — mapa s `config.json`, `weights.bpk` (Burnov burnpack, f32),
  `optimizer.bpk` (momenti AdamW-a), `tokenizer.json` i `meta.json`. Kontrolne točke zapisane verzijom
  0.1 i dalje se učitavaju. Od 0.4 `meta.json` bilježi i veličinu i SHA-256 ostalih datoteka,
  što se provjerava pri svakom učitavanju: oštećena, skraćena ili pomiješana datoteka imenuje se u pogrešci;
  starije kontrolne točke učitavaju se bez provjere.
* **Studio** — `germen ui` pokreće mali HTTP poslužitelj napisan samo standardnom bibliotekom, vezan
  uz `127.0.0.1`, i poslužuje jednu samostalnu stranicu (stil, skripta i osam jezika unutra; ne
  učitava ništa). Stranica pokreće isti kod za treniranje, generiranje i mjerenje kao naredbeni
  redak i prati ga kroz događaje. Tko smije razgovarati s poslužiteljem: tajna u adresi (nakon
  `#`, koji preglednik nikad ne šalje), zaglavlja `Host` i `Origin` te
  Content-Security-Policy koji dopušta izvođenje točno jedne skripte; svaka od ovih vrata napadnuta je
  testovima preko stvarnu utičnicu, a redom ih isključuje 18 mutacijskih dokaza, koje testovi moraju
  primijetiti ([docs/STUDIO.md](docs/STUDIO.md)).
* **Testovi** — 251 test (jedinični testovi biblioteke, naredbenog retka i Studija te
  end-to-end pokretanja stvarne izvršne datoteke i poslužitelja preko utičnice), među njima: pažnja je
  kauzalna, blokovska pažnja jednaka je Burnovoj pažnji (vrijednosti i gradijenti), generiranje s predmemorijom jednako je
  punom prolazu unaprijed, akumulirane mikroserije jednake su jednoj velikoj seriji, replike daju
  gradijente jednog velikog grafa i pokretanje je ponovljivo bit po bit, korak optimizatora nakon
  ponovnog učitavanja stanja AdamW-a jednak je koraku neprekinutog pokretanja, kontrolna točka nikad ne ostaje
  napola zapisana i nekonačne težine nikad se ne spremaju, neprijateljske datoteke tokenizatora i konfiguracije
  se odbijaju, svaki niz bajtova preživljava BPE kružni put. Preokrenuti bit u datoteci kontrolne točke
  se hvata i datoteka imenuje, a spremanje prekinuto u bilo kojem trenutku dovršava se ili odbacuje.
  Napadački audit je u [docs/AUDIT.md](docs/AUDIT.md).
* **Provjereno naspram neovisnih implementacija** (0.6) — mreža, korak AdamW-a i BPE
  tokenizator ponovno su napisani u NumPyju i običnom Pythonu i uspoređeni broj po broj: logiti,
  gubitak, gradijent svakog parametra (konačnim razlikama) i pet koraka optimizatora
  slažu se do zaokruživanja (relativna pogreška ispod 10⁻⁴), a svako spajanje tokenizatora je identično.
  Na receptu Shakespeare na razini znakova iz README-a nanoGPT-a model `nano` postiže oko 1,72 nata po
  bajtu naspram 1,88 koje nanoGPT dokumentira (recepti se razlikuju: vidi dio IV
  [docs/AUDIT.md](docs/AUDIT.md)). Opadanje težina dolazi samo do matrica, a zaustavljeno i nastavljeno
  pokretanje identično je neprekinutom. Brzina naspram drugih okvira i veći modeli naspram
  GPU osnovice nanoGPT-a nisu uspoređivani.

## Ograničenja (verzija 0.6)

* Kontrolni zbrojevi štite od nezgoda (preokrenuti bit, skraćena datoteka, datoteke dvaju različitih
  spremanja), a ne od nekoga tko može urediti i `meta.json`; kontrolne točke zapisane prije 0.4
  ne mogu se provjeriti.
* Cijeli se korpus učitava u memoriju (kao 16-bitni identifikatori tokena); korpusi mapirani u memoriju veći od
  RAM-a su planirani.
* Unutar jednog grafa nekoliko operacija koraka (RMSNorm, rotacijske ugradnje, ažuriranje AdamW-a)
  ne koristi dobro dodatne jezgre; replike to skrivaju kada je `--batch` barem koliko i niti, ali
  dokle to doseže na mnogo jezgri još nije izmjereno.
* Bez miješane preciznosti i bez GPU pozadinskog sustava.
* Korpus `demo` je sintetički i sićušan: dokazuje da cjevovod uči, i ništa više.
* Još nije mjereno na Windowsima, macOS-u ili računalu s mnogo jezgri — vidi gore kako pomoći.
* GERMEN Studio pokrenut je u pravom pregledniku samo na Linuxu i samo u Chromiumu; na Windowsima i
  macOS-u njegovi testovi prolaze u CI-ju, ali njegov prozor tamo još nitko nije koristio, i nitko ga nije koristio
  s čitačem zaslona.

Vidi [CHANGELOG.md](CHANGELOG.md), [docs/PLAN.md](docs/PLAN.md), [docs/AUDIT.md](docs/AUDIT.md) i
[docs/STUDIO.md](docs/STUDIO.md). Doprinosi su dobrodošli — otvoreni issuei dobar su početak
([CONTRIBUTING.md](CONTRIBUTING.md)).

## Licenca

MIT — vidi [LICENSE](LICENSE). Copyright © 2026 Alexandru-Ionuț Chiuță (Alexio).
