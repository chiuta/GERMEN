# GERMEN

**Trejnu malgrandan lingvomodelon de nulo, en pura Rust, per ordinara procesoro (CPU).**

Neniu Python, neniu CUDA, neniu ilaro de C aŭ C++, neniu konto, neniu retaliro, neniu telemetrio.
Unu binara dosiero, unu tekstdosiero, unu komando. Konstruita sur [Burn](https://burn.dev) 0.22 per ĝia pur-Rust
CPU-backend `flex`.

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · [Українська](README.uk.md) · [Romani čhib](README.rmy.md) · [Türkçe](README.tr.md) · [Qırımtatarca](README.crh.md) · [Русский](README.ru.md) · [Српски](README.sr.md) · [Slovenčina](README.sk.md) · [Български](README.bg.md) · [Hrvatski](README.hr.md) · [Ελληνικά](README.el.md) · [ייִדיש](README.yi.md) · [Čeština](README.cs.md) · [Polski](README.pl.md) · [Հայերեն](README.hy.md) · [Русиньскый язык](README.rue.md) · [Shqip](README.sq.md) · [Македонски](README.mk.md) · **Esperanto** · [Latina](README.la.md)

🌐 **Retejo:** <https://germen.chiuta.ro> · [viva demonstraĵo de Studio](https://germen.chiuta.ro/demo.html)

## Kio ĝi estas — kaj kio ĝi ne estas

GERMEN trejnas GPT-stilan reton (RMSNorm, rotaciaj pozicioj, antaŭen-fluo kun kvadrata ReLU, sen biasoj)
super **ĵetonoj**. Implicite ĵetono estas **bajto**: la vortprovizo estas la 256 bajtvaloroj, do ajna
teksto — inkluzive de rumanaj supersignoj — funkcias sen ia preparo. Per `--tokenizer bpe` GERMEN
unue lernas bajtnivelan BPE-vortprovizon (ĝis 65 536 ĵetonoj) el via propra teksto, tiel ke la sama
kuntekstfenestro enhavas plurfoje pli da teksto (tipe 3–4× por ordinara prozo). La ĵetonigilo estas
konservata kun la modelo.

Ĝi estas **laborejo por lerni kaj eksperimenti**, kaj bazo por esplorado: vi povas spekti kiel
reto iras de hazarda bruo al ortografio, interpunkcio kaj stilo de via teksto ene de minutoj.
Ĝi **ne** estas fabriko de babilrobotoj. Modelo de 1–25 milionoj da parametroj trejnita per kelkcent
megabajtoj lernas la *formon* de teksto (vortoj, gramatikaj fragmentoj, aranĝo), ne mondscion
nek konversacion. Utilaj asistantoj bezonas grandordoj pli da komputado ol labortabla CPU ofertas.

## Rapida komenco

Vi bezonas Rust 1.95 aŭ pli novan ([rustup.rs](https://rustup.rs); en Vindozo ĝi ankaŭ petas la
Visual Studio Build Tools). Poste:

```bash
cargo build --release
./target/release/germen bench                      # how fast is THIS computer?
./target/release/germen bench --scaling            # ...and how does it grow with the number of threads?
./target/release/germen train --demo --preset micro --steps 300
./target/release/germen generate                   # text from the model you just trained
```

En Vindozo uzu `target\release\germen.exe`. Antaŭkonstruitaj binaroj estas aldonitaj al la eldonoj.

Trejnu per via propra teksto — ajna dosiero, ajna lingvo:

```bash
germen train --data my-corpus.txt --preset mini --tokenizer bpe --vocab 4096 --steps 5000 --out my-model
germen generate --model my-model --prompt "Era odată " --max-new 400
```

Premu **Ctrl-C** dum la trejnado: ĝi finas la nunan paŝon, konservas kaj eliras. Daŭrigu poste
per la sama komando plus `--resume`: pezoj, paŝokalkulilo kaj AdamW-stato restariĝas, tiel ke
la trejnado daŭras sen la ŝoviĝo de perdo de malvarma rekomenco (la hazardaj tekstfenestroj estas elektataj denove).

Rulado de la sama komando `train` denove *sen* `--resume` estas rifuzata, por ke ĝi ne povu anstataŭi
trejnitan modelon erare; aldonu `--overwrite` por rekomenci intence.

## La fenestro: GERMEN Studio

Ĉu vi preferas fenestron al komandlinio?

```bash
germen ui
```

malfermas **GERMEN Studio**: elektu tekston, premu **Start training** kaj spektu kiel modelo lernas — la
perdokurbon, la rapidon kaj specimenojn de tio, kion la reto skribas dum ĝi plibonigas. La sama fenestro skribas
tekston el viaj modeloj, kontrolas kaj riparas iliajn dosierojn kaj mezuras la rapidon de via komputilo, per
la sama kodo kiel la supraj komandoj. Ĝi disponeblas en ok lingvoj, hela kaj malhela, taŭgas por
telefon-grandeca fenestro same kiel por larĝa ekrano,
kaj estas konstruita por uzo per klavaro kaj per ekranlegilo.

Ĝi estas unu malgranda servilo, kiu aŭskultas nur ĉe `127.0.0.1`, kaj unu paĝo, kiun ĝi servas: nenio por
instali, nenio elŝutata, nenio sendata ien. La adreso, kiun ĝi presas, enhavas sekreton validan
nur por ĉi tiu rulo, do nur la fenestro malfermita per ĝi (aŭ vi) povas doni komandojn al ĝi. Modeloj kaj
tekstoj estas konservataj en `~/GERMEN` (`--workspace` ŝanĝas tion); `--no-open` nur presas la adreson. Kiel
ĝi estas sekurigita, kaj la cetero: [docs/STUDIO.md](docs/STUDIO.md).

## Komandoj

| komando | kion ĝi faras |
|---|---|
| `germen info` | detektitaj procesoroj kaj SIMD-nivelo, modelgrandoj kaj memoro por la pezoj |
| `germen bench` | mezuras la tempon de realaj trejnpaŝoj por ĉiu modelgrando kaj ekstrapolas la tempon por 100 M kaj 1 B ĵetonoj; `--scaling` ripetas la mezuradon per 1, 2, 4, … fadenoj kaj presas la akcelkurbon; `--json FILE` konservas la nombrojn |
| `germen demo-corpus` | skribas sintezan rumanan korpuson generitan el malgranda gramatiko (`--size-mb`) |
| `germen train` | trejnas de nulo (`--data FILE` aŭ `--demo`), aŭ daŭrigas per `--resume` |
| `germen generate` | specimenas tekston el trejnita modelo, kun ŝlosil/valora kaŝmemoro (`--temperature`, `--top-k`, `--prompt`) |
| `germen verify` | kontrolas kontrolpunkton (checkpoint): la grandon kaj SHA-256 de ĉiu dosiero kontraŭ `meta.json` (tion, kion presas `sha256sum`); `--recover` finas konservon, kiu estis ĉesigita, sen bezono de ia teksto |
| `germen ui` | malfermas GERMEN Studio, la grafikan interfacon: servilo nur ĉe `127.0.0.1` kaj propra fenestro (`--workspace`, `--port`, `--no-open`); vidu [docs/STUDIO.md](docs/STUDIO.md) |

Trejnaj opcioj indaj je scio: `--tokenizer byte|bpe` kaj `--vocab N` (la BPE-grando); `--batch` kaj
`--accum` (gradienta amasigo: la efika grupo estas ilia produto, la memoro estas tiu de
`--batch` sola); `--replicas N` (kopioj de la modelo, kiuj dividas ĉiun mikrogrupon inter fadenoj; 0
= aŭtomata, 1 = malŝaltita; elektu `--batch` almenaŭ same grandan kiel la nombro de fadenoj); `--grad-clip`
(tutmonda gradienta normo, implicite 1); `--lr`, `--warmup`, `--weight-decay`. `germen train --help` listigas
ĉiujn. Aldonu `--threads N` al ajna komando por limigi la nombron de laborfadenoj (implicite estas
ĉiu logika procesoro). La mesaĝoj de la komandlinio estas nuntempe en la rumana.

## Modelgrandoj

| antaŭagordo | parametroj | tavoloj × kapoj × larĝo | pezoj (f32) |
|---|---:|---|---:|
| `nano` | 0.85 M | 4 × 4 × 128 | 3 MiB |
| `micro` | 2.76 M | 6 × 6 × 192 | 11 MiB |
| `mini` | 10.82 M | 6 × 6 × 384 | 41 MiB |
| `small` | 25.44 M | 8 × 8 × 512 | 97 MiB |
| `base` | 85.35 M | 12 × 12 × 768 | 326 MiB |

La grandoj validas por la 256-ĵetona bajt-vortprovizo; BPE-vortprovizo de V ĵetonoj aldonas
2·(V − 256)·larĝo parametrojn (enkonstruo kaj eliga kapo). La trejnado ankaŭ konservas la du momentajn taksojn de AdamW
(≈ 4× la pezoj) plus la aktivigojn, kiuj kreskas kun `--batch` kaj `--seq`.

## Kiom longe tio daŭras?

La kosto de trejnado estas ĉirkaŭ **6 × parametroj × ĵetonoj** glitkomaj operacioj (kun bajtoj,
1 MB da teksto = 1 M ĵetonoj). Dividu per tio, kion via CPU vere liveras, kaj vi havas la tempon.
`germen bench` mezuras ĝuste tion sur via maŝino.

Referenca mezurado — malgranda Linuksa virtuala maŝino kun **2 kernoj** (AVX-512), grupo 16 × 256,
bajta vortprovizo, implicitaj agordoj (mediano de kvin interplektitaj rulaĵoj sur brua VM, do ± 10 %):

| antaŭagordo | ĵetonoj/s | efikaj GFLOPS | 100 M ĵetonoj | 1 B ĵetonoj |
|---|---:|---:|---:|---:|
| `nano` | 8,366 | 54 | 3.3 h | 1.4 d |
| `micro` | 3,981 | 79 | 7.0 h | 2.9 d |
| `mini` | 1,464 | 104 | 19.0 h | 7.9 d |
| `small` | 647 | 106 | 1.8 d | 18 d |

Transiro de 1 al 2 fadenoj faris `mini` 2.04× pli rapida ĉi tie (733 → 1,494 ĵetonoj/s; 1.41× kun
`--replicas 1`), do ne atendu, ke 20 kernoj donu 20×. Ene de unu grafeo, matricaj produtoj skaliĝas bone
(≈ 1.8× je du fadenoj), atento malpli (≈ 1.2×), kaj RMSNorm, rotaciaj enkonstruoj kaj la AdamW-
ĝisdatigo apenaŭ; la kopioj de versio 0.3 rulas ĉi tiujn partojn flanke de flanko, sed ili bezonas
almenaŭ tiom da fenestroj por grupo kiom estas fadenoj. Kiom for tio etendiĝas sur multaj kernoj ne estis
mezurita: por tio servas `germen bench --scaling` — ĝi presas la tutan kurbon kaj la
nombron de fadenoj, preter kiu nenio estas gajnita. **Bonvolu ruli `germen bench --scaling --json
bench.json` sur via maŝino** — ĝi estas la sola maniero scii. Ofta praktika regulo por
komput-optimuma trejnado estas ĉirkaŭ 20 ĵetonoj por parametro; malgrandaj modeloj ofte estas trejnataj per multe
pli.

Generado uzas ŝlosil/valoran kaŝmemoron: 400 ĵetonoj el `mini` daŭras ĉirkaŭ 1 sekundon anstataŭ 15 sur la samaj
du kernoj.

## Kiel ĝi estas konstruita

```
crates/germen-core   the library: config, model, tokenizer, bpe, data, train, gradients,
                     generate, checkpoint, bench
crates/germen-studio GERMEN Studio: the server and the page behind `germen ui` (standard library only)
crates/germen-cli    the `germen` command line (clap)
```

* **Backend** — `flex` de Burn: pura Rust, matricaj produtoj tra la crate `gemm`, SIMD-kernoj
  (AVX2/AVX-512/SSE, NEON) elektitaj **dum rulado**, plurfadena per rayon. Ĝenerala x86-64
  konstruaĵo do ankoraŭ uzas AVX2 sur CPU, kiu ĝin havas.
* **Modelo** — pre-norm blokoj, kunfandita QKV-projekcio, kaŭza atento, rotaciaj enkonstruoj,
  nekunligita eliga kapo, GPT-2-stila pravaloriĝo (eligaj projekcioj skalitaj per `1/√(2·layers)`).
  La trejnado uzas blokan kaŭzan atenton, kiu neniam kalkulas la parton super la diagonalo
  (tutaj paŝoj 8–28 % pli rapidaj sur du kernoj, laŭ la modelgrando; samaj valoroj kaj
  gradientoj); taksado uzas la kunfanditan kernon de Burn, kaj generado ŝlosil/valoran kaŝmemoron.
* **Ĵetonigilo** — bajtoj, aŭ bajtnivela BPE kun GPT-2-simila antaŭ-ĵetonigilo (spaco algluiĝas al la
  sekva vorto, kunfandoj neniam transiras vorton). Trejnado de la vortprovizo estas determinisma kaj
  uzas nur la trejnan parton de la teksto; kodado estas paralela; ĉiu bajtvico reiras sendifekta.
* **Trejnado** — AdamW (β₂ = 0.95), lineara varmiĝo kaj poste kosinusa malkresko, tutmonda-norma gradienta
  detranĉo, gradienta amasigo, validigo sur fiksaj fenestroj (raportita en nat/ĵetono kaj
  bitoj/bajto), atomaj kontrolpunktoj, progreso per revokoj `Event`, por ke grafika fasado
  povu reuzi la saman buklon.
* **Fadenoj** — la tuta komando rulas kiel unu laboranto de propra fadenaro, kiu startas paralelajn
  buklojn sen transdono inter fadenoj (+ 7 % por `mini` ĝis + 25 % por `nano` sur du kernoj). Aldone
  ĉiu mikrogrupo estas dividita en **datum-paralelajn kopiojn**: kopioj de la modelo, ĉiu
  kun propra autodiff-grafeo, rulas antaŭen kaj malantaŭen sur malsamaj fadenoj kaj iliaj
  gradientoj estas sumitaj en fiksa ordo, do rulo estas reprodukebla por donita nombro de fadenoj kaj
  kopioj (+ 23 % ĝis + 44 % sur du kernoj, laŭ la modelo, kun pli malalta memorpinto;
  `--replicas 1` donas la ordinaran paŝon). Disvastigo de mikrogrupoj sur fadenojn, kiuj ĉiuj dividis unu
  grafeon, estis provita en 0.2 kaj malakceptita; vidu [docs/PLAN.md](docs/PLAN.md).
* **Kontrolpunkto** — dosierujo kun `config.json`, `weights.bpk` (burnpack de Burn, f32),
  `optimizer.bpk` (momentoj de AdamW), `tokenizer.json` kaj `meta.json`. Kontrolpunktoj skribitaj de versio
  0.1 ankoraŭ ŝargiĝas. Ekde 0.4 `meta.json` ankaŭ notas la grandon kaj SHA-256 de la aliaj dosieroj,
  kontrolitajn je ĉiu ŝargo: difektita, detranĉita aŭ miksita dosiero estas nomita en la eraro; pli malnovaj
  kontrolpunktoj ŝargiĝas nekontrolite.
* **Studio** — `germen ui` startigas malgrandan HTTP-servilon skribitan nur per la norma biblioteko, ligitan
  al `127.0.0.1`, kaj servas unu memstaran paĝon (stilo, skripto kaj ok lingvoj interne; ĝi
  ŝargas nenion). La paĝo startigas la saman trejnan, generan kaj mezuran kodon kiel la komand-
  linio kaj sekvas ĝin per eventoj. Kiu rajtas paroli al la servilo: sekreto en la adreso (post
  la `#`, kiun foliumilo neniam sendas), la kapoj `Host` kaj `Origin`, kaj
  Content-Security-Policy, kiu lasas ruli ĝuste unu skripton; ĉiu el ĉi tiuj pordoj estas atakata per
  testoj tra reala ingo kaj siavice malŝaltata per 18 mutaciaj pruvoj, kiujn la testoj devas
  rimarki ([docs/STUDIO.md](docs/STUDIO.md)).
* **Testoj** — 251 testoj (unuotestoj de la biblioteko, de la komandlinio kaj de Studio, kaj
  tutvojaj rulaĵoj de la reala binaro kaj de la servilo tra ingo), inter ili: atento estas
  kaŭza, bloka atento egalas la atenton de Burn (valoroj kaj gradientoj), kaŝmemora generado egalas
  la plenan antaŭen-pason, amasigitaj mikrogrupoj egalas unu grandan grupon, kopioj donas la
  gradientojn de unu granda grafeo kaj rulo estas reprodukebla bito post bito, paŝo de la optimumigilo post
  reŝargo de la AdamW-stato egalas la paŝon de nemalhelpita rulo, kontrolpunkto neniam restas
  duone skribita kaj nefinhavaj pezoj neniam estas konservataj, malamikaj dosieroj de ĵetonigilo kaj agordo
  estas rifuzataj, ĉiu bajtvico postvivas la BPE-ĉirkaŭvojon. Renversita bito en kontrolpunkta dosiero
  estas kaptita kaj la dosiero nomita, kaj konservo ĉesigita en ajna momento estas kompletigita aŭ forĵetita. La
  kontraŭulan revizion vidu en [docs/AUDIT.md](docs/AUDIT.md).
* **Kontrolita kontraŭ sendependaj realigoj** (0.6) — la reto, la AdamW-paŝo kaj la BPE-
  ĵetonigilo estis reskribitaj en NumPy kaj pura Python kaj komparitaj nombro post nombro: la logitoj, la
  perdo, la gradiento de ĉiu parametro (per finiaj diferencoj) kaj kvin paŝoj de la optimumigilo konsentas ĝis
  rondigo (relativa eraro sub 10⁻⁴) kaj ĉiu kunfando de la ĵetonigilo estas identa. Laŭ la
  signonivela Ŝekspira recepto de la README de nanoGPT, `nano`-modelo atingas ĉirkaŭ 1.72 nat/
  bajto kontraŭ la 1.88, kiujn nanoGPT dokumentas (la receptoj malsamas: vidu Parton IV de
  [docs/AUDIT.md](docs/AUDIT.md)). Pezmalkresko atingas nur la matricojn, kaj ĉesigita kaj reprenita
  rulo estas identa al nemalhelpita. Rapido kontraŭ aliaj kadroj, kaj pli grandaj modeloj kontraŭ la
  GPU-bazlinio de nanoGPT, ne estis komparitaj.

## Limigoj (versio 0.6)

* La kontrolsumoj gardas kontraŭ akcidentoj (renversita bito, detranĉita dosiero, dosieroj de du malsamaj
  konservoj), ne kontraŭ iu, kiu povas redakti ankaŭ `meta.json`; kontrolpunktoj skribitaj antaŭ 0.4
  ne povas esti kontrolataj.
* La tuta korpuso estas legata en memoron (kiel 16-bitaj ĵetonaj identigiloj); memor-mapitaj korpusoj pli grandaj
  ol RAM estas planataj.
* Ene de unu grafeo pluraj operacioj de la paŝo (RMSNorm, rotaciaj enkonstruoj, la AdamW-ĝisdatigo) ne
  uzas aldonajn kernojn bone; kopioj kaŝas tion, kiam `--batch` estas almenaŭ la nombro de fadenoj, sed
  kiom for tio etendiĝas sur multaj kernoj ankoraŭ ne estis mezurita.
* Neniu miksita precizeco kaj neniu GPU-backend.
* La korpuso `demo` estas sinteza kaj eta: ĝi pruvas, ke la dukto lernas, nenion pli.
* Ankoraŭ ne mezurita en Vindozo, macOS aŭ maŝino kun multaj kernoj — vidu supre kiel helpi.
* GERMEN Studio estis rulita en reala foliumilo nur en Linukso, kaj nur en Chromium; en Vindozo kaj
  macOS ĝiaj testoj trapasas en CI, sed neniu ankoraŭ uzis ĝian fenestron tie, kaj neniu uzis ĝin per
  ekranlegilo.

Vidu [CHANGELOG.md](CHANGELOG.md), [docs/PLAN.md](docs/PLAN.md), [docs/AUDIT.md](docs/AUDIT.md) kaj
[docs/STUDIO.md](docs/STUDIO.md). Kontribuoj estas bonvenaj — la malfermitaj demandoj estas bona komenco
([CONTRIBUTING.md](CONTRIBUTING.md)).

## Licenco

MIT — vidu [LICENSE](LICENSE). Copyright © 2026 Alexandru-Ionuț Chiuță (Alexio).
