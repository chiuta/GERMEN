# GERMEN

**Ststërvit një model të vogël gjuhësor nga e para, në Rust të pastër, në një CPU të zakonshme.**

Pa Python, pa CUDA, pa vargun e veglave C ose C++, pa llogari, pa qasje në rrjet, pa telemetri.
Një skedar binar, një skedar teksti, një komandë. Ndërtuar mbi [Burn](https://burn.dev) 0.22 me
backend-in e tij CPU `flex` në Rust të pastër.

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · [Українська](README.uk.md) · [Romani čhib](README.rmy.md) · [Türkçe](README.tr.md) · [Qırımtatarca](README.crh.md) · [Русский](README.ru.md) · [Српски](README.sr.md) · [Slovenčina](README.sk.md) · [Български](README.bg.md) · [Hrvatski](README.hr.md) · [Ελληνικά](README.el.md) · [ייִדיש](README.yi.md) · [Čeština](README.cs.md) · [Polski](README.pl.md) · [Հայերեն](README.hy.md) · [Русиньскый язык](README.rue.md) · **Shqip** · [Македонски](README.mk.md) · [Esperanto](README.eo.md) · [Latina](README.la.md)

🌐 **Faqja e internetit:** <https://germen.chiuta.ro> · [demo e drejtpërdrejtë e Studio-s](https://germen.chiuta.ro/demo.html)

## Çfarë është — dhe çfarë nuk është

GERMEN stërvit një rrjet të stilit GPT (RMSNorm, pozicione rrotulluese, rrjet pasqyrues (feed-forward) me ReLU në katror, pa zhvendosje (bias))
mbi **token-e**. Si parazgjedhje një token është një **bajt**: fjalori janë 256 vlerat e bajtit, kështu që çdo
tekst — përfshirë shenjat diakritike rumune — funksionon pa u përgatitur asgjë. Me `--tokenizer bpe` GERMEN
mëson së pari një fjalor BPE në nivel bajti (deri në 65.536 token-e) nga teksti yt, kështu që e njëjta
dritare konteksti mban disa herë më shumë tekst (zakonisht 3–4× për prozë të zakonshme). Tokenizuesi
ruhet bashkë me modelin.

Është një **punishte për të mësuar dhe eksperimentuar**, dhe një bazë për kërkim: mund të shohësh një
rrjet që nga zhurma e rastësishme kalon te drejtshkrimi, pikësimi dhe stili i tekstit tënd brenda pak minutash.
**Nuk** është fabrikë çatbotesh. Një model me 1–25 milionë parametra i stërvitur me disa qindra
megabajt mëson *formën* e një teksti (fjalët, copëza gramatikore, paraqitjen), jo dijen për botën
apo bisedën. Asistentët e dobishëm kërkojnë renditje të madhësisë më shumë llogaritje nga ç'ofron një CPU desktopi.

## Nisja e shpejtë

Të duhet Rust 1.95 ose më i ri ([rustup.rs](https://rustup.rs); në Windows kërkon edhe
Visual Studio Build Tools). Pastaj:

```bash
cargo build --release
./target/release/germen bench                      # how fast is THIS computer?
./target/release/germen bench --scaling            # ...and how does it grow with the number of threads?
./target/release/germen train --demo --preset micro --steps 300
./target/release/germen generate                   # text from the model you just trained
```

Në Windows përdor `target\release\germen.exe`. Skedarët binarë të gatshëm janë bashkëngjitur te botimet (releases).

Stërvit me tekstin tënd — çdo skedar, çdo gjuhë:

```bash
germen train --data my-corpus.txt --preset mini --tokenizer bpe --vocab 4096 --steps 5000 --out my-model
germen generate --model my-model --prompt "Era odată " --max-new 400
```

Shtyp **Ctrl-C** gjatë stërvitjes: përfundon hapin aktual, ruan dhe del. Vazhdo më vonë
me të njëjtën komandë plus `--resume`: peshat, numëruesi i hapave dhe gjendja e AdamW rikthehen, kështu që
stërvitja vazhdon pa kërcimin e humbjes të një rinisjeje të ftohtë (dritaret e rastësishme të tekstit tërhiqen nga e para).

Ekzekutimi i së njëjtës komandë `train` përsëri *pa* `--resume` refuzohet, që të mos zëvendësohet
një model i stërvitur gabimisht; shto `--overwrite` për të filluar nga e para me qëllim.

## Dritarja: GERMEN Studio

Preferon një dritare në vend të vijës së komandës?

```bash
germen ui
```

hap **GERMEN Studio**: zgjidh një tekst, shtyp **Start training** dhe shiko një model që mëson — kurbën e
humbjes, shpejtësinë dhe mostra të asaj që shkruan rrjeti teksa përmirësohet. E njëjta dritare shkruan
tekst nga modelet e tua, kontrollon dhe riparon skedarët e tyre dhe mat shpejtësinë e kompjuterit tënd, me
të njëjtin kod si komandat më sipër. Vjen në tetë gjuhë, i çelët dhe i errët, përshtatet me
një dritare sa telefoni si dhe me ekran të gjerë, dhe është ndërtuar për t'u përdorur
me tastierë dhe me lexues ekrani.

Është një server i vogël që dëgjon vetëm në `127.0.0.1`, dhe një faqe që ai shërben: asgjë për të
instaluar, asgjë për të shkarkuar, asgjë që dërgohet diku. Adresa që shtyp mban një sekret që
vlen vetëm për këtë ekzekutim, kështu që vetëm dritarja e hapur me të (ose ti) mund t'i japë urdhra. Modelet dhe
tekstet ruhen në `~/GERMEN` (`--workspace` e ndryshon); `--no-open` shtyp vetëm adresën. Si
sigurohet, dhe pjesa tjetër: [docs/STUDIO.md](docs/STUDIO.md).

## Komandat

| komanda | çfarë bën |
|---|---|
| `germen info` | procesorët e zbuluar dhe niveli SIMD, madhësitë e modeleve dhe kujtesa për peshat |
| `germen bench` | mat hapa të vërtetë stërvitjeje për çdo madhësi modeli dhe ekstrapolon kohën për 100 M dhe 1 B token-e; `--scaling` e përsërit matjen me 1, 2, 4, … fije dhe shtyp kurbën e përshpejtimit; `--json FILE` ruan numrat |
| `germen demo-corpus` | shkruan një korpus sintetik rumun të gjeneruar nga një gramatikë e vogël (`--size-mb`) |
| `germen train` | stërvit nga e para (`--data FILE` ose `--demo`), ose vazhdon me `--resume` |
| `germen generate` | nxjerr tekst nga një model i stërvitur, me cache çelës/vlerë (`--temperature`, `--top-k`, `--prompt`) |
| `germen verify` | kontrollon një pikë kontrolli (checkpoint): madhësinë dhe SHA-256 të çdo skedari kundrejt `meta.json` (çfarë shtyp `sha256sum`); `--recover` përfundon një ruajtje të ndërprerë, pa pasur nevojë për tekst |
| `germen ui` | hap GERMEN Studio, ndërfaqen grafike: një server vetëm në `127.0.0.1` dhe një dritare e vetën (`--workspace`, `--port`, `--no-open`); shih [docs/STUDIO.md](docs/STUDIO.md) |

Opsione stërvitjeje që vlen t'i dish: `--tokenizer byte|bpe` dhe `--vocab N` (madhësia e BPE); `--batch` dhe
`--accum` (grumbullim i gradientit: batch-i efektiv është prodhimi i tyre, kujtesa është ajo e
`--batch` vetëm); `--replicas N` (kopje të modelit që ndajnë çdo mikro-batch mes fijeve; 0
= automatik, 1 = joaktiv; zgjidh një `--batch` të paktën aq të madh sa numri i fijeve); `--grad-clip`
(norma globale e gradientit, parazgjedhja 1); `--lr`, `--warmup`, `--weight-decay`. `germen train --help` i liston
të gjitha. Shto `--threads N` te çdo komandë për të kufizuar numrin e fijeve punëtore (parazgjedhja është
çdo procesor logjik). Mesazhet e vijës së komandës janë aktualisht në rumanisht.

## Madhësitë e modelit

| paracaktimi | parametra | shtresa × koka × gjerësia | peshat (f32) |
|---|---:|---|---:|
| `nano` | 0.85 M | 4 × 4 × 128 | 3 MiB |
| `micro` | 2.76 M | 6 × 6 × 192 | 11 MiB |
| `mini` | 10.82 M | 6 × 6 × 384 | 41 MiB |
| `small` | 25.44 M | 8 × 8 × 512 | 97 MiB |
| `base` | 85.35 M | 12 × 12 × 768 | 326 MiB |

Madhësitë vlejnë për fjalorin e bajtit me 256 token-e; një fjalor BPE me V token-e shton
2·(V − 256)·gjerësia parametra (embedding-un dhe kokën e daljes). Stërvitja mban gjithashtu dy vlerësimet e momenteve të AdamW
(≈ 4× peshat) plus aktivizimet, që rriten me `--batch` dhe `--seq`.

## Sa kohë zgjat?

Kostoja e stërvitjes është rreth **6 × parametra × token-e** veprime me presje lundruese
(me bajte, 1 MB tekst = 1 M token-e). Pjesëto me atë që CPU-ja jote jep realisht dhe e ke kohën.
`germen bench` pikërisht këtë mat në makinën tënde.

Matje referuese — një makinë virtuale e vogël Linux me **2 bërthama** (AVX-512), batch 16 × 256,
fjalor bajtesh, cilësime të parazgjedhura (mediana e pesë ekzekutimeve të ndërthurura në një VM të zhurmshme, pra ± 10 %):

| paracaktimi | token/s | GFLOPS efektive | 100 M token-e | 1 B token-e |
|---|---:|---:|---:|---:|
| `nano` | 8,366 | 54 | 3.3 h | 1.4 d |
| `micro` | 3,981 | 79 | 7.0 h | 2.9 d |
| `mini` | 1,464 | 104 | 19.0 h | 7.9 d |
| `small` | 647 | 106 | 1.8 d | 18 d |

Kalimi nga 1 në 2 fije e bëri `mini` 2.04× më të shpejtë këtu (733 → 1,494 token/s; 1.41× me
`--replicas 1`), prandaj mos prit që 20 bërthama të japin 20×. Brenda një grafi, produktet matricore shkallëzohen mirë
(≈ 1.8× në dy fije), vëmendja më pak (≈ 1.2×), ndërsa RMSNorm, ngulitjet rrotulluese dhe
përditësimi i AdamW pothuajse aspak; replikat e versionit 0.3 i ekzekutojnë këto pjesë krah për krah, por kërkojnë të paktën
aq dritare për batch sa janë fijet. Sa larg vazhdon kjo në shumë bërthama nuk është
matur: për këtë shërben `germen bench --scaling` — shtyp kurbën e plotë dhe
numrin e fijeve përtej të cilit nuk fitohet asgjë. **Të lutem ekzekuto `germen bench --scaling --json
bench.json` në makinën tënde** — është e vetmja mënyrë për ta ditur. Një rregull i zakonshëm praktik për
stërvitjen optimale për llogaritjen është rreth 20 token-e për parametër; modelet e vogla shpesh stërvitën me shumë
më tepër.

Gjenerimi përdor cache çelës/vlerë: 400 token-e nga `mini` marrin rreth 1 sekondë në vend të 15 në të
njëjtat dy bërthama.

## Si është ndërtuar

```
crates/germen-core   the library: config, model, tokenizer, bpe, data, train, gradients,
                     generate, checkpoint, bench
crates/germen-studio GERMEN Studio: the server and the page behind `germen ui` (standard library only)
crates/germen-cli    the `germen` command line (clap)
```

* **Backend** — `flex` i Burn: Rust i pastër, produkte matricore përmes crate-it `gemm`, kernele SIMD
  (AVX2/AVX-512/SSE, NEON) të zgjedhur **gjatë ekzekutimit**, shumëfijëzim me rayon. Një ndërtim
  i përgjithshëm x86-64 pra përdor prapë AVX2 në një CPU që e ka.
* **Modeli** — blloqe me pre-norm, projeksion QKV i bashkuar, vëmendje shkakësore, ngulitje rrotulluese,
  kokë dalëse e pabashkuar, inicializim i stilit GPT-2 (projeksionet dalëse të shkallëzuara me `1/√(2·layers)`).
  Stërvitja përdor një vëmendje shkakësore me blloqe që nuk llogarit kurrë pjesën mbi diagonale
  (hapa të tërë 8–28 % më të shpejtë në dy bërthama, sipas madhësisë së modelit; të njëjtat vlera dhe
  gradientë); vlerësimi përdor kernelin e bashkuar të Burn, dhe gjenerimi një cache çelës/vlerë.
* **Tokenizuesi** — bajte, ose një BPE në nivel bajti me një para-tokenizues të ngjashëm me GPT-2 (një hapësirë ngjitet te
  fjala që vjen pas, bashkimet nuk e kalojnë kurrë një fjalë). Stërvitja e fjalorit është deterministe dhe
  përdor vetëm pjesën e stërvitjes së tekstit; kodimi është paralel; çdo varg bajtesh kthehet i plotë.
* **Stërvitja** — AdamW (β₂ = 0.95), ngrohje lineare pastaj zbritje kosinusoidale, prerje e gradientit me normë globale,
  grumbullim gradienti, validim mbi dritare fikse (raportuar në nat për token dhe
  bit për bajt), pika kontrolli atomike, progres përmes funksioneve të thirrjes `Event` që një ndërfaqe grafike
  të mund ta ripërdorë të njëjtin cikël.
* **Fijet** — e gjithë komanda ekzekutohet si një punëtor i grupit të vet të fijeve, që nis cikle paralele
  pa dorëzim mes fijeve (+ 7 % për `mini` deri në + 25 % për `nano` në dy bërthama). Përveç kësaj
  çdo mikro-batch ndahet në **replika paralele të të dhënave**: kopje të modelit, secila
  me grafin e vet autodiff, ekzekutojnë forward dhe backward në fije të ndryshme dhe
  gradientët e tyre mblidhen në një rend fiks, kështu që një ekzekutim është i riprodhueshëm për një numër të dhënë fijesh dhe
  replikash (+ 23 % deri në + 44 % në dy bërthama, sipas modelit, me pik më të ulët kujtese;
  `--replicas 1` jep hapin e zakonshëm). Shpërndarja e mikro-batch-eve mbi fije që ndanin të gjitha një
  graf të vetëm u provua në 0.2 dhe u hodh poshtë; shih [docs/PLAN.md](docs/PLAN.md).
* **Pika kontrolli** — një dosje me `config.json`, `weights.bpk` (burnpack i Burn, f32),
  `optimizer.bpk` (momentet e AdamW), `tokenizer.json` dhe `meta.json`. Pikat e kontrollit të shkruara nga versioni
  0.1 ngarkohen ende. Që nga 0.4 `meta.json` regjistron edhe madhësinë dhe SHA-256 të skedarëve të tjerë,
  të kontrolluara në çdo ngarkim: një skedar i dëmtuar, i cunguar ose i përzier emërtohet në gabim; pikat e kontrollit
  më të vjetra ngarkohen pa kontroll.
* **Studio** — `germen ui` nis një server të vogël HTTP të shkruar vetëm me bibliotekën standarde, i lidhur
  me `127.0.0.1`, dhe shërben një faqe të vetëmjaftueshme (stili, skripti dhe tetë gjuhët brenda; nuk
  ngarkon asgjë). Faqja nis të njëjtin kod stërvitjeje, gjenerimi dhe matjeje si vija e
  komandës dhe e ndjek përmes ngjarjeve. Kush mund t'i flasë serverit: një sekret në adresë (pas
  `#`, që shfletuesi nuk e dërgon kurrë), kokat `Host` dhe `Origin`, dhe një
  Content-Security-Policy që lejon të ekzekutohet saktësisht një skript; secila nga këto porta sulmohet nga
  teste mbi një socket të vërtetë dhe çaktivizohet me radhë nga 18 prova mutacioni, që testet duhet t'i
  vënë re ([docs/STUDIO.md](docs/STUDIO.md)).
* **Testet** — 251 teste (teste njësie të bibliotekës, të vijës së komandës dhe të Studio-s, dhe
  ekzekutime nga fillimi në fund të binarit të vërtetë dhe të serverit mbi një socket), mes tyre: vëmendja është
  shkakësore, vëmendja me blloqe barazon vëmendjen e Burn (vlera dhe gradientë), gjenerimi me cache barazon
  kalimin e plotë forward, mikro-batch-et e grumbulluara barazojnë një batch të madh, replikat japin
  gradientët e një grafi të madh dhe një ekzekutim është i riprodhueshëm bit për bit, një hap i optimizuesit pas
  ringarkimit të gjendjes së AdamW barazon hapin e një ekzekutimi të pandërprerë, një pikë kontrolli nuk lihet kurrë
  gjysmë e shkruar dhe peshat jo të fundme nuk ruhen kurrë, skedarët armiqësorë të tokenizuesit dhe konfigurimit
  refuzohen, çdo varg bajtesh mbijeton rrugën e kthimit të BPE. Një bit i përmbysur në një skedar pike kontrolli
  kapet dhe skedari emërtohet, dhe një ruajtje e ndërprerë në çdo çast plotësohet ose hidhet poshtë. Auditimi
  kundërshtar është te [docs/AUDIT.md](docs/AUDIT.md).
* **Kontrolluar kundrejt zbatimeve të pavarura** (0.6) — rrjeti, hapi i AdamW dhe tokenizuesi BPE
  u rishkruan në NumPy dhe Python të thjeshtë dhe u krahasuan numër për numër: logit-et, humbja,
  gradienti i çdo parametri (me diferenca të fundme) dhe pesë hapa të optimizuesit përputhen deri te
  rrumbullakimi (gabim relativ nën 10⁻⁴) dhe çdo bashkim i tokenizuesit është identik. Në
  recetën Shakespeare në nivel karakteri të README-së së nanoGPT një model `nano` arrin rreth 1.72 nat për
  bajt kundrejt 1.88 që dokumenton nanoGPT (recetat ndryshojnë: shih Pjesën IV të
  [docs/AUDIT.md](docs/AUDIT.md)). Zbehja e peshave arrin vetëm matricat, dhe një
  ekzekutim i ndalur dhe i rinisur është identik me një të pandërprerë. Shpejtësia kundrejt kornizave të tjera, dhe modelet më të mëdha kundrejt
  bazës GPU të nanoGPT, nuk u krahasuan.

## Kufizimet (versioni 0.6)

* Shumat e kontrollit mbrojnë nga aksidentet (një bit i përmbysur, një skedar i cunguar, skedarë të dy
  ruajtjeve të ndryshme), jo nga dikush që mund të ndryshojë edhe `meta.json`; pikat e kontrollit të shkruara para 0.4
  nuk mund të verifikohen.
* I gjithë korpusi lexohet në kujtesë (si identifikues token-esh 16-bitësh); korpuse të hartëzuara në kujtesë
  më të mëdha se RAM-i janë të planifikuara.
* Brenda një grafi disa veprime të hapit (RMSNorm, ngulitjet rrotulluese, përditësimi i AdamW) nuk
  i shfrytëzojnë mirë bërthamat shtesë; replikat e fshehin këtë kur `--batch` është të paktën sa numri i fijeve, por
  sa larg vazhdon kjo në shumë bërthama nuk është matur ende.
* Pa saktësi të përzier dhe pa backend GPU.
* Korpusi `demo` është sintetik dhe i vogël: provon që tubacioni mëson, asgjë më shumë.
* Ende i pamatur në Windows, macOS apo makinë me shumë bërthama — shih më sipër se si të ndihmosh.
* GERMEN Studio është ekzekutuar në një shfletues të vërtetë vetëm në Linux, dhe vetëm në Chromium; në Windows dhe
  macOS testet e tij kalojnë në CI, por askush nuk ka përdorur ende dritaren e tij atje, dhe askush nuk e ka përdorur me
  lexues ekrani.

Shih [CHANGELOG.md](CHANGELOG.md), [docs/PLAN.md](docs/PLAN.md), [docs/AUDIT.md](docs/AUDIT.md) dhe
[docs/STUDIO.md](docs/STUDIO.md). Kontributet mirëpriten — çështjet e hapura janë një fillim i mirë
([CONTRIBUTING.md](CONTRIBUTING.md)).

## Licenca

MIT — shih [LICENSE](LICENSE). Copyright © 2026 Alexandru-Ionuț Chiuță (Alexio).
