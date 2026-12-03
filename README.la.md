# GERMEN

**Exerce parvum exemplar linguae ab initio, in sola Rust, in communi processore (CPU).**

Sine Python, sine CUDA, sine instrumentis C vel C++, sine ratione, sine accessu ad rete, sine telemetria.
Unum fasciculum binarium, unum fasciculum textus, unum mandatum. Aedificatum in [Burn](https://burn.dev) 0.22 cum eius
CPU-backend `flex` in sola Rust.

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · [Українська](README.uk.md) · [Romani čhib](README.rmy.md) · [Türkçe](README.tr.md) · [Qırımtatarca](README.crh.md) · [Русский](README.ru.md) · [Српски](README.sr.md) · [Slovenčina](README.sk.md) · [Български](README.bg.md) · [Hrvatski](README.hr.md) · [Ελληνικά](README.el.md) · [ייִדיש](README.yi.md) · [Čeština](README.cs.md) · [Polski](README.pl.md) · [Հայերեն](README.hy.md) · [Русиньскый язык](README.rue.md) · [Shqip](README.sq.md) · [Македонски](README.mk.md) · [Esperanto](README.eo.md) · **Latina**

🌐 **Situs interretialis:** <https://germen.chiuta.ro> · [demonstratio viva Studii](https://germen.chiuta.ro/demo.html)

## Quid sit — et quid non sit

GERMEN rete generis GPT exercet (RMSNorm, positiones rotatoriae, feed-forward cum ReLU quadrato, sine biasibus)
in **signis** (tokens). Per defaltam signum est **octetus** (byte): vocabularium sunt 256 valores octeti, ita ut quilibet
textus — etiam signa diacritica Romanica — operetur nulla praeparatione. Cum `--tokenizer bpe` GERMEN
primum vocabularium BPE octetale (usque ad 65 536 signa) ex textu tuo discit, ita ut eadem
fenestra contextus pluries plus textus contineat (plerumque 3–4× pro prosa communi). Tokenizator
cum exemplari servatur.

Est **officina ad discendum et experiendum**, et fundamentum investigationis: videre potes
rete a strepitu fortuito ad orthographiam, interpunctionem et stilum textus tui intra paucas minutas pervenire.
**Non** est officina chatbotorum. Exemplar 1–25 milionum parametrorum, in aliquot centenis
megaoctetis exercitatum, *formam* textus discit (verba, fragmenta grammatica, dispositionem), non scientiam mundi
neque colloquium. Adiutores utiles ordinibus magnitudinis plus computationis requirunt quam CPU mensae offert.

## Initium celere

Opus est Rust 1.95 vel recentiore ([rustup.rs](https://rustup.rs); in Windows etiam
Visual Studio Build Tools petit). Deinde:

```bash
cargo build --release
./target/release/germen bench                      # how fast is THIS computer?
./target/release/germen bench --scaling            # ...and how does it grow with the number of threads?
./target/release/germen train --demo --preset micro --steps 300
./target/release/germen generate                   # text from the model you just trained
```

In Windows utere `target\release\germen.exe`. Fasciculi binarii praeparati emissionibus (releases) adnexi sunt.

Exerce in textu tuo — quolibet fasciculo, qualibet lingua:

```bash
germen train --data my-corpus.txt --preset mini --tokenizer bpe --vocab 4096 --steps 5000 --out my-model
germen generate --model my-model --prompt "Era odată " --max-new 400
```

Preme **Ctrl-C** inter exercitationem: gradum praesentem perficit, servat et exit. Postea continua
eodem mandato et `--resume`: pondera, numerator gradus et status AdamW restituuntur, ita ut
exercitatio sine saltu damni frigidae reincohationis pergat (fenestrae textus fortuitae denuo eliguntur).

Idem mandatum `train` iterum *sine* `--resume` currere recusatur, ne exemplar exercitatum
errore substitui possit; adde `--overwrite` ut de industria ab initio incipias.

## Fenestra: GERMEN Studio

Fenestram mavis quam lineam mandatorum?

```bash
germen ui
```

aperit **GERMEN Studio**: elige textum, preme **Start training** et specta exemplar discens — curvam
damni, celeritatem, et specimina eius quod rete scribit dum proficit. Eadem fenestra
textum ex exemplaribus tuis scribit, fasciculos eorum examinat et reficit, et celeritatem computatri tui metitur, eodem
codice quo mandata supra. Octo linguis praesto est, clara et obscura, fenestrae magnitudinis telephonicae
aeque ac amplo tegumento convenit, et ad usum
per tabulam clavium et cum lectore tegumenti constructa est.

Est unus parvus servitor qui in `127.0.0.1` solum auscultat, et una pagina quam praebet: nihil
instituendum, nihil deponendum, nihil usquam missum. Inscriptio quam imprimit secretum continet
huic cursui tantum validum, itaque sola fenestra cum ea aperta (vel tu) ei imperare potest. Exemplaria et
textus in `~/GERMEN` servantur (`--workspace` id mutat); `--no-open` inscriptionem tantum imprimit. Quomodo
muniatur, et cetera: [docs/STUDIO.md](docs/STUDIO.md).

## Mandata

| mandatum | quid faciat |
|---|---|
| `germen info` | processores et gradus SIMD detecti, magnitudines exemplarium et memoria ponderum |
| `germen bench` | gradus exercitationis veros pro qualibet magnitudine exemplaris metitur et tempus pro 100 M et 1 B signis extrapolat; `--scaling` mensuram cum 1, 2, 4, … filis repetit et curvam accelerationis imprimit; `--json FILE` numeros servat |
| `germen demo-corpus` | corpus syntheticum Romanicum ex parva grammatica generatum scribit (`--size-mb`) |
| `germen train` | ab initio exercet (`--data FILE` vel `--demo`), vel cum `--resume` continuat |
| `germen generate` | textum ex exemplari exercitato exemplat, cum cella clavis/valoris (`--temperature`, `--top-k`, `--prompt`) |
| `germen verify` | punctum cautionis (checkpoint) examinat: magnitudinem et SHA-256 cuiusque fasciculi cum `meta.json` comparat (quod `sha256sum` imprimit); `--recover` conservationem interruptam perficit, nullo textu opus est |
| `germen ui` | aperit GERMEN Studio, interfaciem graphicam: servitorem in `127.0.0.1` solum et fenestram propriam (`--workspace`, `--port`, `--no-open`); vide [docs/STUDIO.md](docs/STUDIO.md) |

Optiones exercitationis scitu dignae: `--tokenizer byte|bpe` et `--vocab N` (magnitudo BPE); `--batch` et
`--accum` (accumulatio gradientis: acervus efficax est eorum productum, memoria est ea
`--batch` solius); `--replicas N` (exemplaria quae singulos micro-acervos inter fila partiuntur; 0
= automatice, 1 = exstinctum; elige `--batch` saltem tam magnum quam numerus filorum); `--grad-clip`
(norma globalis gradientis, per defaltam 1); `--lr`, `--warmup`, `--weight-decay`. `germen train --help`
omnes enumerat. Adde `--threads N` ad quodlibet mandatum ut numerus filorum operariorum limitetur (per defaltam est
quilibet processor logicus). Nuntii lineae mandatorum nunc Romanice sunt.

## Magnitudines exemplarium

| praeposita | parametri | strata × capita × latitudo | pondera (f32) |
|---|---:|---|---:|
| `nano` | 0.85 M | 4 × 4 × 128 | 3 MiB |
| `micro` | 2.76 M | 6 × 6 × 192 | 11 MiB |
| `mini` | 10.82 M | 6 × 6 × 384 | 41 MiB |
| `small` | 25.44 M | 8 × 8 × 512 | 97 MiB |
| `base` | 85.35 M | 12 × 12 × 768 | 326 MiB |

Magnitudines pertinent ad vocabularium octetale 256 signorum; vocabularium BPE V signorum addit
2·(V − 256)·latitudo parametros (immersionem et caput exitus). Exercitatio etiam duas aestimationes momentorum AdamW servat
(≈ 4× pondera) et activationes, quae cum `--batch` et `--seq` crescunt.

## Quamdiu durat?

Pretium exercitationis est circiter **6 × parametri × signa** operationes puncti mobilis (cum octetis,
1 MB textus = 1 M signa). Divide per id quod CPU tuum vere praebet et tempus habes.
`germen bench` hoc ipsum in machina tua metitur.

Mensura exemplaris — parva machina virtualis Linux cum **2 nucleis** (AVX-512), acervus 16 × 256,
vocabularium octetale, ordinationes per defaltam (mediana quinque cursuum intertextorum in VM strepitosa, itaque ± 10 %):

| praeposita | signa/s | GFLOPS efficaces | 100 M signa | 1 B signa |
|---|---:|---:|---:|---:|
| `nano` | 8,366 | 54 | 3.3 h | 1.4 d |
| `micro` | 3,981 | 79 | 7.0 h | 2.9 d |
| `mini` | 1,464 | 104 | 19.0 h | 7.9 d |
| `small` | 647 | 106 | 1.8 d | 18 d |

Transitus ab 1 ad 2 fila `mini` hic 2.04× celerius fecit (733 → 1,494 signa/s; 1.41× cum
`--replicas 1`), itaque noli exspectare ut 20 nuclei 20× praebeant. Intra unum graphum, producta matricum bene scalantur
(≈ 1.8× in duobus filis), attentio minus (≈ 1.2×), et RMSNorm, immersiones rotatoriae et
renovatio AdamW vix omnino; replicae versionis 0.3 has partes iuxta currunt, sed saltem tot
fenestras per acervum requirunt quot sunt fila. Quousque hoc in multis nucleis progrediatur
non est mensum: ad hoc est `germen bench --scaling` — totam curvam imprimit et
numerum filorum ultra quem nihil lucratur. **Quaeso curre `germen bench --scaling --json
bench.json` in machina tua** — hoc solum modo sciri potest. Regula communis pro
exercitatione computationi optima est circiter 20 signa per parametrum; exemplaria parva saepe in multo
pluribus exercentur.

Generatio cella clavis/valoris utitur: 400 signa ex `mini` circiter 1 secundum capiunt pro 15 in iisdem
duobus nucleis.

## Quomodo aedificatum sit

```
crates/germen-core   the library: config, model, tokenizer, bpe, data, train, gradients,
                     generate, checkpoint, bench
crates/germen-studio GERMEN Studio: the server and the page behind `germen ui` (standard library only)
crates/germen-cli    the `germen` command line (clap)
```

* **Backend** — `flex` Burn: sola Rust, producta matricum per crate `gemm`, nuclei SIMD
  (AVX2/AVX-512/SSE, NEON) **in tempore cursus** electi, multifila cum rayon. Aedificatio
  generalis x86-64 igitur AVX2 adhuc utitur in CPU quod id habet.
* **Exemplar** — blocci cum pre-norm, proiectio QKV coniuncta, attentio causalis, immersiones rotatoriae,
  caput exitus non coniunctum, initializatio generis GPT-2 (proiectiones exitus per `1/√(2·layers)` scalatae).
  Exercitatio attentione causali per blocos utitur quae partem supra diagonalem numquam computat
  (gradus integri 8–28 % celeriores in duobus nucleis, secundum magnitudinem exemplaris; eaedem valores et
  gradientes); aestimatio nucleo coniuncto Burn utitur, et generatio cella clavis/valoris.
* **Tokenizator** — octeti, vel BPE octetale cum pro-tokenizatore GPT-2 simili (spatium verbo
  sequenti adhaeret, coniunctiones verbum numquam transeunt). Exercitatio vocabularii determinata est et
  solam partem exercitationis textus adhibet; codificatio parallela est; omnis series octetorum integra redit.
* **Exercitatio** — AdamW (β₂ = 0.95), calefactio linearis deinde decrementum cosinusoidale, praecisio gradientis normae globalis,
  accumulatio gradientis, validatio in fenestris fixis (relata in nat per signum et
  bitis per octetum), puncta cautionis atomica, progressus per revocationes `Event` ut frons graphica
  eundem orbem reutilizare possit.
* **Fila** — totum mandatum ut unus operarius piscinae filorum propriae currit, quae orbes parallelos
  sine traditione inter fila incipit (+ 7 % pro `mini` usque ad + 25 % pro `nano` in duobus nucleis). Insuper
  omnis micro-acervus in **replicas datis parallelas** dividitur: exemplaria exemplaris, quaeque
  cum grapho autodiff proprio, in filis diversis antrorsum et retrorsum currunt et eorum
  gradientes ordine fixo adduntur, itaque cursus pro dato numero filorum et
  replicarum reproducibilis est (+ 23 % ad + 44 % in duobus nucleis, secundum exemplar, cum summo memoriae inferiore;
  `--replicas 1` gradum ordinarium praebet). Micro-acervos per fila distribuere quae omnia unum
  graphum communicabant in 0.2 temptatum et reiectum est; vide [docs/PLAN.md](docs/PLAN.md).
* **Punctum cautionis** — fasciculus cum `config.json`, `weights.bpk` (burnpack Burn, f32),
  `optimizer.bpk` (momenta AdamW), `tokenizer.json` et `meta.json`. Puncta cautionis a versione
  0.1 scripta adhuc onerantur. Ab 0.4 `meta.json` etiam magnitudinem et SHA-256 ceterorum fasciculorum notat,
  in omni onere examinata: fasciculus laesus, truncatus vel permixtus in errore nominatur; puncta cautionis
  vetustiora inexaminata onerantur.
* **Studio** — `germen ui` parvum servitorem HTTP sola bibliotheca norma scriptum incipit, ad
  `127.0.0.1` ligatum, et unam paginam per se sufficientem praebet (stilus, scriptum et octo linguae intus; nihil
  onerat). Pagina eundem codicem exercitationis, generationis et mensurationis incipit quo linea
  mandatorum et eum per eventus sequitur. Quis servitori loqui possit: secretum in inscriptione (post
  `#`, quod navigator numquam mittit), capita `Host` et `Origin`, et
  Content-Security-Policy quae unum scriptum exacte currere sinit; quaelibet harum portarum probationibus
  per socket verum oppugnatur et vicissim per 18 probationes mutationis exstinguitur, quas probationes
  animadvertere debent ([docs/STUDIO.md](docs/STUDIO.md)).
* **Probationes** — 251 probationes (probationes unitatum bibliothecae, lineae mandatorum et Studii, et
  cursus totales binarii veri et servitoris per socket), inter eas: attentio
  causalis est, attentio per blocos attentioni Burn aequalis est (valores et gradientes), generatio cum cella
  transitui pleno antrorsum aequalis est, micro-acervi accumulati uni acervo magno aequales sunt, replicae
  gradientes unius magni graphi praebent et cursus bitum ad bitum reproducibilis est, gradus optimizatoris post
  restitutionem status AdamW gradui cursus ininterrupti aequalis est, punctum cautionis numquam
  semiscriptum relinquitur et pondera non finita numquam servantur, fasciculi tokenizatoris et configurationis inimici
  repudiantur, omnis series octetorum itinere BPE ultro citroque superest. Bitus inversus in fasciculo puncti cautionis
  deprehenditur et fasciculus nominatur, et conservatio quovis momento interrupta aut perficitur aut abicitur. Recensio
  adversaria est in [docs/AUDIT.md](docs/AUDIT.md).
* **Cum implementationibus independentibus comparatum** (0.6) — rete, gradus AdamW et tokenizator BPE
  in NumPy et Python simplici rescripta et numerus per numerum comparata sunt: logitae, damnum,
  gradiens cuiusque parametri (per differentias finitas) et quinque gradus optimizatoris congruunt usque ad
  rotundationem (error relativus infra 10⁻⁴) et omnis coniunctio tokenizatoris eadem est. In
  recepto Shakespeariano gradus litterae ex README nanoGPT exemplar `nano` circiter 1.72 nat per
  octetum attingit contra 1.88 quae nanoGPT documentat (recepta differunt: vide Partem IV
  [docs/AUDIT.md](docs/AUDIT.md)). Decrementum ponderum matrices solas attingit, et cursus
  interruptus et resumptus cursui ininterrupto idem est. Celeritas contra alia instrumenta, et exemplaria maiora contra
  basim GPU nanoGPT, comparata non sunt.

## Limitationes (versio 0.6)

* Summae probationis ab casibus tuentur (bitus inversus, fasciculus truncatus, fasciculi duarum diversarum
  conservationum), non ab eo qui etiam `meta.json` mutare potest; puncta cautionis ante 0.4 scripta
  verificari non possunt.
* Totum corpus in memoriam legitur (ut identificatores signorum 16-bitales); corpora in memoriam mappata
  maiora quam RAM destinantur.
* Intra unum graphum plures operationes gradus (RMSNorm, immersiones rotatoriae, renovatio AdamW)
  nucleos additos non bene utuntur; replicae hoc celant cum `--batch` saltem numerus filorum est, sed
  quousque hoc in multis nucleis progrediatur nondum mensum est.
* Nulla praecisio mixta et nullum backend GPU.
* Corpus `demo` syntheticum et minimum est: probat tubum discere, nihil amplius.
* Nondum mensum in Windows, macOS vel machina cum multis nucleis — vide supra quomodo iuvare possis.
* GERMEN Studio in navigatore vero solum in Linux et solum in Chromium adhibitum est; in Windows et
  macOS probationes eius in CI transeunt, sed nemo fenestra eius ibi adhuc usus est, et nemo eo cum
  lectore tegumenti usus est.

Vide [CHANGELOG.md](CHANGELOG.md), [docs/PLAN.md](docs/PLAN.md), [docs/AUDIT.md](docs/AUDIT.md) et
[docs/STUDIO.md](docs/STUDIO.md). Contributiones bene accipiuntur — quaestiones apertae bonum initium sunt
([CONTRIBUTING.md](CONTRIBUTING.md)).

## Licentia

MIT — vide [LICENSE](LICENSE). Copyright © 2026 Alexandru-Ionuț Chiuță (Alexio).
