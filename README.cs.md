# GERMEN

**Natrénujte malý jazykový model od nuly, v čistém Rustu, na běžném procesoru.**

Žádný Python, žádné CUDA, žádný řetězec nástrojů C ani C++, žádný účet, žádný přístup k síti, žádná telemetrie.
Jeden binární soubor, jeden textový soubor, jeden příkaz. Postaveno na [Burn](https://burn.dev) 0.22 s jeho čistě rustovým
procesorovým backendem `flex`.

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · [Українська](README.uk.md) · [Romani čhib](README.rmy.md) · [Türkçe](README.tr.md) · [Qırımtatarca](README.crh.md) · [Русский](README.ru.md) · [Српски](README.sr.md) · [Slovenčina](README.sk.md) · [Български](README.bg.md) · [Hrvatski](README.hr.md) · [Ελληνικά](README.el.md) · [ייִדיש](README.yi.md) · **Čeština** · [Polski](README.pl.md) · [Հայերեն](README.hy.md) · [Русиньскый язык](README.rue.md) · [Shqip](README.sq.md) · [Македонски](README.mk.md) · [Esperanto](README.eo.md) · [Latina](README.la.md)

🌐 **Web:** <https://germen.chiuta.ro> · [živá ukázka Studia](https://germen.chiuta.ro/demo.html)

## Co to je — a co není

GERMEN trénuje síť ve stylu GPT (RMSNorm, rotační pozice, dopředná vrstva se čtvercovou funkcí ReLU, bez biasů)
nad **tokeny**. Ve výchozím nastavení je token **bajt**: slovník tvoří 256 hodnot bajtu, takže jakýkoli
text — včetně rumunských diakritických znamének — funguje bez jakékoli přípravy. S volbou `--tokenizer bpe` se GERMEN
nejprve naučí ze vašeho vlastního textu bajtový slovník BPE (až 65 536 tokenů), takže stejné
kontextové okno pojme několikanásobně více textu (u běžné prózy typicky 3–4×). Tokenizér
se ukládá spolu s modelem.

Je to **dílna pro učení a experimentování** a základ pro výzkum: během několika minut můžete sledovat, jak
síť přechází od náhodného šumu k pravopisu, interpunkci a stylu vašeho textu.
**Není** to továrna na chatboty. Model s 1–25 miliony parametrů natrénovaný na několika stech
megabajtech se naučí *formu* textu (slova, zlomky gramatiky, uspořádání), nikoli znalosti o světě ani
konverzaci. Užiteční asistenti potřebují o řády více výpočetního výkonu, než nabízí stolní procesor.

## Rychlý start

Potřebujete Rust 1.95 nebo novější ([rustup.rs](https://rustup.rs); ve Windows si navíc vyžádá
Visual Studio Build Tools). Poté:

```bash
cargo build --release
./target/release/germen bench                      # how fast is THIS computer?
./target/release/germen bench --scaling            # ...and how does it grow with the number of threads?
./target/release/germen train --demo --preset micro --steps 300
./target/release/germen generate                   # text from the model you just trained
```

Ve Windows použijte `target\release\germen.exe`. Předsestavené binární soubory jsou připojeny k vydáním.

Trénujte na vlastním textu — libovolný soubor, libovolný jazyk:

```bash
germen train --data my-corpus.txt --preset mini --tokenizer bpe --vocab 4096 --steps 5000 --out my-model
germen generate --model my-model --prompt "Era odată " --max-new 400
```

Během trénování stiskněte **Ctrl-C**: dokončí aktuální krok, uloží se a skončí. Později pokračujte
stejným příkazem plus `--resume`: váhy, počítadlo kroků i stav AdamW se obnoví, takže
trénování pokračuje bez skoku ztráty, který provází studený restart (náhodná okna textu se losují znovu).

Opětovné spuštění stejného příkazu `train` *bez* `--resume` se odmítne, aby nemohl
omylem přepsat natrénovaný model; přidejte `--overwrite`, chcete-li začít znovu záměrně.

## Okno: GERMEN Studio

Dáváte přednost oknu před příkazovým řádkem?

```bash
germen ui
```

otevře **GERMEN Studio**: vyberte text, stiskněte **Start training** a sledujte, jak se model učí — křivku
ztráty, rychlost a ukázky toho, co síť píše, jak se zlepšuje. Totéž okno vytváří
text z vašich modelů, kontroluje a opravuje jejich soubory a měří rychlost vašeho počítače, se
stejným kódem jako příkazy výše. Je k dispozici v osmi jazycích, ve světlém i tmavém provedení, vejde se do
okna velikosti telefonu i na široký displej a je určeno k ovládání z klávesnice i čtečkou
obrazovky.

Je to jeden malý server, který naslouchá pouze na `127.0.0.1`, a jedna stránka, kterou poskytuje: nic k
instalaci, nic ke stažení, nic se nikam neodesílá. Adresa, kterou vypíše, obsahuje tajný klíč platný
jen pro tento běh, takže příkazy mu může dávat jen okno otevřené s ní (nebo vy). Modely a
texty se ukládají do `~/GERMEN` (`--workspace` to změní); `--no-open` adresu jen vypíše. Jak
je zabezpečeno a vše další: [docs/STUDIO.md](docs/STUDIO.md).

## Příkazy

| příkaz | co dělá |
|---|---|
| `germen info` | zjištěné procesory a úroveň SIMD, velikosti modelů a paměť pro váhy |
| `germen bench` | měří čas skutečných trénovacích kroků pro každou velikost modelu a extrapoluje dobu pro 100 M a 1 B tokenů; `--scaling` měření opakuje s 1, 2, 4, … vlákny a vypíše křivku zrychlení; `--json FILE` uloží čísla |
| `germen demo-corpus` | zapíše syntetický rumunský korpus vygenerovaný z malé gramatiky (`--size-mb`) |
| `germen train` | trénuje od nuly (`--data FILE` nebo `--demo`), nebo pokračuje s `--resume` |
| `germen generate` | vzorkuje text z natrénovaného modelu s mezipamětí klíč/hodnota (`--temperature`, `--top-k`, `--prompt`) |
| `germen verify` | kontroluje kontrolní bod: velikost a SHA-256 každého souboru oproti `meta.json` (to, co vypíše `sha256sum`); `--recover` dokončí přerušené uložení, aniž by potřeboval jakýkoli text |
| `germen ui` | otevře GERMEN Studio, grafické rozhraní: server pouze na `127.0.0.1` a vlastní okno (`--workspace`, `--port`, `--no-open`); viz [docs/STUDIO.md](docs/STUDIO.md) |

Užitečné volby trénování: `--tokenizer byte|bpe` a `--vocab N` (velikost BPE); `--batch` a
`--accum` (akumulace gradientů: efektivní dávka je jejich součin, paměť odpovídá samotnému
`--batch`); `--replicas N` (kopie modelu, které si mezi vlákna dělí každou mikrodávku; 0
= automaticky, 1 = vypnuto; zvolte `--batch` alespoň tak velký, jako je počet vláken); `--grad-clip`
(globální norma gradientu, výchozí 1); `--lr`, `--warmup`, `--weight-decay`. `germen train --help` je vypíše
všechny. Přidáním `--threads N` k libovolnému příkazu omezíte počet pracovních vláken (výchozí je
každý logický procesor). Hlášení příkazového řádku jsou zatím v rumunštině.

## Velikosti modelů

| předvolba | parametry | vrstvy × hlavy × šířka | váhy (f32) |
|---|---:|---|---:|
| `nano` | 0.85 M | 4 × 4 × 128 | 3 MiB |
| `micro` | 2.76 M | 6 × 6 × 192 | 11 MiB |
| `mini` | 10.82 M | 6 × 6 × 384 | 41 MiB |
| `small` | 25.44 M | 8 × 8 × 512 | 97 MiB |
| `base` | 85.35 M | 12 × 12 × 768 | 326 MiB |

Velikosti platí pro 256tokenový bajtový slovník; slovník BPE o V tokenech přidá
2·(V − 256)·width parametrů (vložení a výstupní hlava). Trénování navíc uchovává dva momentové
odhady AdamW (≈ 4× váhy) a aktivace, které rostou s `--batch` a `--seq`.

## Jak dlouho to trvá?

Náklady na trénování činí zhruba **6 × parametry × tokeny** operací v pohyblivé řádové čárce (u bajtů
1 MB textu = 1 M tokenů). Vydělte to tím, co váš procesor skutečně dodá, a máte čas.
`germen bench` přesně to měří na vašem počítači.

Referenční měření — malý virtuální stroj s Linuxem se **2 jádry** (AVX-512), dávka 16 × 256,
bajtový slovník, výchozí nastavení (medián pěti prokládaných běhů na hlučném virtuálním stroji, tedy ± 10 %):

| předvolba | tokenů/s | efektivní GFLOPS | 100 M tokenů | 1 B tokenů |
|---|---:|---:|---:|---:|
| `nano` | 8,366 | 54 | 3.3 h | 1.4 d |
| `micro` | 3,981 | 79 | 7.0 h | 2.9 d |
| `mini` | 1,464 | 104 | 19.0 h | 7.9 d |
| `small` | 647 | 106 | 1.8 d | 18 d |

Přechod z 1 na 2 vlákna zrychlil `mini` zde 2,04× (733 → 1 494 tokenů/s; 1,41× s
`--replicas 1`), takže nečekejte, že 20 jader dá 20×. V rámci jednoho grafu se maticové součiny škálují dobře
(≈ 1,8× na dvou vláknech), pozornost hůře (≈ 1,2×) a RMSNorm, rotační vložení a aktualizace
AdamW téměř vůbec; repliky z verze 0.3 tyto části spouštějí vedle sebe, ale potřebují
alespoň tolik oken na dávku, kolik je vláken. Jak daleko to funguje na mnoha jádrech, nebylo
změřeno: k tomu slouží `germen bench --scaling` — vypíše celou křivku a
počet vláken, nad nějž už se nic nezíská. **Spusťte prosím na svém počítači `germen bench --scaling --json
bench.json`** — je to jediný způsob, jak to zjistit. Obvyklé pravidlo pro
výpočetně optimální trénování je zhruba 20 tokenů na parametr; malé modely se často trénují na mnohem
více.

Generování používá mezipaměť klíč/hodnota: 400 tokenů z `mini` trvá asi 1 sekundu místo 15 na
stejných dvou jádrech.

## Jak je to postaveno

```
crates/germen-core   the library: config, model, tokenizer, bpe, data, train, gradients,
                     generate, checkpoint, bench
crates/germen-studio GERMEN Studio: the server and the page behind `germen ui` (standard library only)
crates/germen-cli    the `germen` command line (clap)
```

* **Backend** — `flex` z Burnu: čistý Rust, maticové součiny přes crate `gemm`, jádra SIMD
  (AVX2/AVX-512/SSE, NEON) vybíraná **za běhu**, vícevláknově s rayonem. Obecné sestavení pro
  x86-64 tak stále používá AVX2 na procesoru, který ji má.
* **Model** — bloky s pre-normalizací, sloučená projekce QKV, kauzální pozornost, rotační vložení,
  nesdílená výstupní hlava, inicializace ve stylu GPT-2 (výstupní projekce škálované `1/√(2·layers)`).
  Trénování používá blokovou kauzální pozornost, která nikdy nepočítá část nad diagonálou
  (celé kroky o 8–28 % rychlejší na dvou jádrech podle velikosti modelu; stejné hodnoty a
  gradienty); vyhodnocení používá sloučené jádro Burnu a generování mezipaměť klíč/hodnota.
* **Tokenizér** — bajty, nebo bajtový BPE s předtokenizérem podobným GPT-2 (mezera se lepí na
  následující slovo, sloučení nikdy nepřekročí slovo). Trénování slovníku je deterministické a
  používá pouze trénovací část textu; kódování je paralelní; jakákoli posloupnost bajtů projde zpáteční cestou beze ztráty.
* **Trénování** — AdamW (β₂ = 0.95), lineární rozběh a poté kosinový pokles, ořezávání gradientu
  podle globální normy, akumulace gradientů, validace na pevných oknech (udávaná v natech na token a
  bitech na bajt), atomické kontrolní body, průběh přes zpětná volání `Event`, aby grafické rozhraní
  mohlo použít tutéž smyčku.
* **Vlákna** — celý příkaz běží jako jeden pracovník vlastního fondu vláken, který spouští paralelní
  smyčky bez předávání mezi vlákny (+ 7 % u `mini` až + 25 % u `nano` na dvou jádrech). Navíc
  se každá mikrodávka dělí na **datově paralelní repliky**: kopie modelu, každá
  s vlastním autodiferenciačním grafem, provádějí dopřednou a zpětnou propagaci na různých vláknech a jejich
  gradienty se sčítají v pevném pořadí, takže běh je reprodukovatelný pro dané množství vláken a
  replik (+ 23 % až + 44 % na dvou jádrech podle modelu, s nižším vrcholem paměti;
  `--replicas 1` dává běžný krok). Rozdělování mikrodávek mezi vlákna, která všechna sdílela jeden
  graf, bylo vyzkoušeno ve verzi 0.2 a zamítnuto; viz [docs/PLAN.md](docs/PLAN.md).
* **Kontrolní bod** — složka s `config.json`, `weights.bpk` (burnpack z Burnu, f32),
  `optimizer.bpk` (momenty AdamW), `tokenizer.json` a `meta.json`. Kontrolní body zapsané verzí
  0.1 se stále načtou. Od 0.4 `meta.json` zaznamenává také velikost a SHA-256 ostatních souborů,
  které se kontrolují při každém načtení: poškozený, useknutý nebo zaměněný soubor je v chybě pojmenován; starší
  kontrolní body se načtou bez kontroly.
* **Studio** — `germen ui` spustí malý server HTTP napsaný pouze se standardní knihovnou, vázaný
  na `127.0.0.1`, a poskytuje jednu samostatnou stránku (styl, skript a osm jazyků uvnitř; nic
  nenačítá). Stránka spouští tentýž kód trénování, generování a měření jako příkazový
  řádek a sleduje jej prostřednictvím událostí. Kdo smí se serverem komunikovat: tajný klíč v adrese (za
  `#`, které prohlížeč nikdy neodesílá), hlavičky `Host` a `Origin` a
  Content-Security-Policy, která dovolí spuštění právě jednoho skriptu; každá z těchto bran je napadána
  testy přes skutečný socket a postupně vypínána 18 mutačními důkazy, které testy musí
  zaznamenat ([docs/STUDIO.md](docs/STUDIO.md)).
* **Testy** — 251 testů (jednotkové testy knihovny, příkazového řádku a Studia a
  end-to-end běhy skutečného binárního souboru a serveru přes socket), mezi nimi: pozornost je
  kauzální, bloková pozornost se rovná pozornosti Burnu (hodnoty i gradienty), generování s mezipamětí se rovná
  úplnému dopřednému průchodu, akumulované mikrodávky se rovnají jedné velké dávce, repliky dávají
  gradienty jednoho velkého grafu a běh je reprodukovatelný bit po bitu, krok optimalizátoru po
  opětovném načtení stavu AdamW se rovná kroku nepřerušeného běhu, kontrolní bod nikdy nezůstane
  napůl zapsaný a nekonečné či nečíselné váhy se nikdy neukládají, nepřátelské soubory tokenizéru a konfigurace jsou
  odmítnuty, každá posloupnost bajtů přežije zpáteční cestu BPE. Převrácený bit v souboru kontrolního bodu je
  zachycen a soubor pojmenován a uložení přerušené v kterémkoli okamžiku je dokončeno nebo zahozeno. Útočný
  audit je v [docs/AUDIT.md](docs/AUDIT.md).
* **Ověřeno proti nezávislým implementacím** (0.6) — síť, krok AdamW a tokenizér BPE
  byly přepsány v NumPy a čistém Pythonu a porovnány číslo po čísle: logity, ztráta,
  gradient každého parametru (konečnými diferencemi) a pět kroků optimalizátoru se shodují
  v rámci zaokrouhlení (relativní chyba pod 10⁻⁴) a každé sloučení tokenizéru je totožné. Na
  znakovém receptu Shakespeara z README nanoGPT dosahuje model `nano` asi 1,72 natu na
  bajt oproti 1,88, které dokumentuje nanoGPT (recepty se liší: viz část IV
  [docs/AUDIT.md](docs/AUDIT.md)). Úbytek vah se týká jen matic a zastavený a obnovený
  běh je totožný s nepřerušeným. Rychlost oproti jiným frameworkům a větší modely oproti
  GPU základu nanoGPT nebyly porovnávány.

## Omezení (verze 0.6)

* Kontrolní součty chrání před nehodami (převrácený bit, useknutý soubor, soubory dvou různých
  uložení), nikoli před někým, kdo dokáže upravit i `meta.json`; kontrolní body zapsané před 0.4
  nelze ověřit.
* Celý korpus se čte do paměti (jako 16bitové identifikátory tokenů); korpusy mapované do paměti, větší než
  RAM, jsou plánovány.
* V rámci jednoho grafu několik operací kroku (RMSNorm, rotační vložení, aktualizace AdamW)
  nevyužívá další jádra dobře; repliky to skrývají, je-li `--batch` alespoň počet vláken, ale
  jak daleko to funguje na mnoha jádrech, zatím nebylo změřeno.
* Žádná smíšená přesnost a žádný backend pro GPU.
* Korpus `demo` je syntetický a drobný: dokazuje, že řetězec zpracování se učí, nic víc.
* Zatím neměřeno ve Windows, macOS ani na stroji s mnoha jádry — jak pomoci, viz výše.
* GERMEN Studio bylo spuštěno ve skutečném prohlížeči pouze v Linuxu, a to pouze v Chromiu; ve Windows a
  macOS jeho testy v CI procházejí, ale jeho okno tam zatím nikdo nepoužil a nikdo ho nepoužil
  ani se čtečkou obrazovky.

Viz [CHANGELOG.md](CHANGELOG.md), [docs/PLAN.md](docs/PLAN.md), [docs/AUDIT.md](docs/AUDIT.md) a
[docs/STUDIO.md](docs/STUDIO.md). Příspěvky jsou vítány — otevřené issues jsou dobrým začátkem
([CONTRIBUTING.md](CONTRIBUTING.md)).

## Licence

MIT — viz [LICENSE](LICENSE). Copyright © 2026 Alexandru-Ionuț Chiuță (Alexio).
