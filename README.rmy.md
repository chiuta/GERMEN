# GERMEN

**Sikav jek cikno čhibako model katar o zero, ando thodo Rust, pe jek sade procesori.**

Bi Python, bi CUDA, bi C vaj C++ instrumentenge, bi konto, bi mreža, bi telemetrija.
Jek programo, jek lil le lafenca, jek komanda. Kerdo pe [Burn](https://burn.dev) 0.22 mamuj lesko thodo-Rust
CPU-baza `flex`.

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · [Українська](README.uk.md) · **Romani čhib** · [Türkçe](README.tr.md) · [Qırımtatarca](README.crh.md) · [Русский](README.ru.md) · [Српски](README.sr.md) · [Slovenčina](README.sk.md) · [Български](README.bg.md) · [Hrvatski](README.hr.md) · [Ελληνικά](README.el.md) · [ייִדיש](README.yi.md) · [Čeština](README.cs.md) · [Polski](README.pl.md) · [Հայերեն](README.hy.md) · [Русиньскый язык](README.rue.md) · [Shqip](README.sq.md) · [Македонски](README.mk.md) · [Esperanto](README.eo.md) · [Latina](README.la.md)

🌐 **Sajto:** <https://germen.chiuta.ro> · [djindi demonstracija le Studiosko](https://germen.chiuta.ro/demo.html)

## So si — thaj so naj

GERMEN sikavel jek mreža ando štilo GPT (RMSNorm, rotirime pozicie, feed-forward le squared-ReLU, bi biasura)
pe **tokenura**. Sar si zakono, jek token si jek **bajt**: o lavutno si le 256 bajtenge valori, sa kodo
lil — vi le romanengere diakritikonenca — kerel buti bi khanči te peravel anglal. Le `--tokenizer bpe` GERMEN
sikavel angluno jek lavutno BPE pe bajtura (zurales 65.536 tokenura) katar ćiro aver lil, kidi
konteksto-fereastra te ćhivel but maj but lil (sar zakono 3–4 data maj but ando sade proza). O tokenizeri
arakhljol khetane le modelesa.

Si jek **atelieri vaś sikljovipen thaj eksperimenturi**, thaj jek baza vaś researchi: šaj dikhes sar jek
mreža džal katar o chaoso-zgomoto ke o pisimos, punktuacija thaj o štilo le lilesko ando nekobor minuturi.
**Naj** fabrika vaś chatbotura. Jek model katar 1–25 milione parametre, sikavdo pe nekobor šela
megabajturi, sikljol e *forma* le lilesko (lava, kotora gramatikake, aranžamento), na djindipen anda e lumja vaj
anda vorbas. Folositorne asistenturenge trubul but maj but kalkulacie sar so del jek desktop procesori.

## Lesno startiribe

Trubul tuke Rust 1.95 vaj maj neo ([rustup.rs](https://rustup.rs); pe Windows manglel vi
Visual Studio Build Tools). Pale:

```bash
cargo build --release
./target/release/germen bench                      # how fast is THIS computer?
./target/release/germen bench --scaling            # ...and how does it grow with the number of threads?
./target/release/germen train --demo --preset micro --steps 300
./target/release/germen generate                   # text from the model you just trained
```

Pe Windows keres `target\release\germen.exe`. Gata programura si thode ando releasura.

Sikav pe ćiro aver lil — vaćo fajlo, vaćo čhib:

```bash
germen train --data my-corpus.txt --preset mini --tokenizer bpe --vocab 4096 --steps 5000 --out my-model
germen generate --model my-model --prompt "Era odată " --max-new 400
```

Pređe **Ctrl-C** dok sikavel: agorisarel o akanutno pas, ćhinel thaj nikljol. Te dromarel maj palal
le valasi komandasa thaj `--resume`: e zuralipena, o numaratori le pasengo thaj o AdamW sikavipen aven pale,
aleke o sikavipen džal anglal bi o ćhudipen le loss katar jek šudro neo startiribe (o bi-gindo lilesko ekrani lel pale neve).

Te ćhivel pale e valasi komanda `train` *bi* `--resume`, odova na dela, te na mudarel pa greša jek
sikavdo model; ćhiv `--overwrite` te šaj te ćhinel katar o zero ađahai kamlesa.

## O ekrani: GERMEN Studio

Kames maj but jek ekrani sar jek komandako rindo?

```bash
germen ui
```

phravel o **GERMEN Studio**: alos jek lil, thab **Start training** thaj dikh sar sikljol jek model — e kurba le loss,
e sigipen thaj nimune so ćhinel e mreža sar zuralisarel pes. Ando valasi ekrani ćhinel lil katar ćire modelura,
dikhel thaj lačharel lenge fajluri thaj mesurinel e sigipen ćire kompjutereskiri, le valasa kodosa sar le komandi
opral. Si pe oxto čhiba, sveto thaj kalo,
pridžal ande jek ekrani sar telefono vi ande jek bari ekrani, thaj si kerdo
te šaj te keres buti le klavieratar thaj jek ekrani-citiťori.

Si jek cikno server so šunel numa pe `127.0.0.1`, thaj jek pagina so del: khanči te instalines,
khanči te šuces tele, khanči na bićhalel khaj. E adresa so ćhinel ćhivel jek sekreto
so lel numa vaś akava startiribe, aleke numa o ekrani phravdo lasa (vaj tu) šaj del lesko ordini. O modelura thaj
o lilura arakhen pes ando `~/GERMEN` (`--workspace` nanalel lestar); `--no-open` ćhinel numa e adresa. Sar si
arakhlo, thaj o aver: [docs/STUDIO.md](docs/STUDIO.md).

## Komandi

| komanda | so kerel |
|---|---|
| `germen info` | arakhle procesorura thaj o SIMD nivelo, o mere le modelengere thaj e memorija vaś e zuralipena |
| `germen bench` | mesurinel o vaxt le čačikane sikavdipnaske pasenge vaś sa o mere le modelengo thaj kerel kalkulacia vaś 100 M thaj 1 B tokenura; `--scaling` repetil e mesurinipen le 1, 2, 4, … thread-enca thaj ćhinel e kurba le sigipnaski; `--json FILE` arakhel o numere |
| `germen demo-corpus` | ćhinel jek sintetiko romanengo korpuso kerdo katar jek cikni gramatika (`--size-mb`) |
| `germen train` | sikavel katar o zero (`--data FILE` vaj `--demo`), vaj dromarel le `--resume` |
| `germen generate` | ćhinel lil katar jek sikavdo model, le key/value cache-esa (`--temperature`, `--top-k`, `--prompt`) |
| `germen verify` | dikhel jek checkpoint: o mere thaj o SHA-256 vaś vaće fajlo pala `meta.json` (so ćhinel `sha256sum`); `--recover` agorisarel jek arakhipen so ćhindo sas maškar, bi te trubul vaćo lil |
| `germen ui` | phravel o GERMEN Studio, e grafiko interfejso: jek server numa pe `127.0.0.1` thaj jek aparti ekrani (`--workspace`, `--port`, `--no-open`); dikh [docs/STUDIO.md](docs/STUDIO.md) |

Sikavdipnaske opcie so valjan te džanes: `--tokenizer byte|bpe` thaj `--vocab N` (o mere le BPE); `--batch` thaj
`--accum` (gradiento-kidipen: o efektivo batch si lengo produkto, e memorija si numa e le
`--batch`); `--replicas N` (kopie le modelesko so ulavel vaće mikro-batch maškar o thread-uri; 0
= automatiko, 1 = phanlo; alos jek `--batch` bari sar o numero le thread-ongo); `--grad-clip`
(globalo norma le gradientosko, zakono 1); `--lr`, `--warmup`, `--weight-decay`. `germen train --help` sikavel
len sa. Ćhiv `--threads N` ke vaćo komanda te limitines o numero le buti-thread-ongo (zakono si
vaće logiko procesori). O lava le komandake rindoske si akana ando romanes.

## Mere le modelengere

| preset | parametre | straturi × kerune × bari | zuralipena (f32) |
|---|---:|---|---:|
| `nano` | 0.85 M | 4 × 4 × 128 | 3 MiB |
| `micro` | 2.76 M | 6 × 6 × 192 | 11 MiB |
| `mini` | 10.82 M | 6 × 6 × 384 | 41 MiB |
| `small` | 25.44 M | 8 × 8 × 512 | 97 MiB |
| `base` | 85.35 M | 12 × 12 × 768 | 326 MiB |

O mere si vaś o bajtako lavutno katar 256 tokenura; jek BPE lavutno katar V tokenura thodel
2·(V − 256)·width parametre (embedding thaj e avrutni kerun). O sikavipen arakhel vi le AdamW duj
momentura (≈ 4× e zuralipena) thaj e aktivacie, so barjon le `--batch` thaj `--seq`.

## Kobor vaxt lel?

O ćhinipen le sikavipnaskoro si zurales **6 × parametre × tokenura** operacie le plavime vartenca (le bajtenca,
1 MB lil = 1 M tokenura). Ulav le kodo so čačes del ćiro procesori thaj ćhinel o vaxt.
`germen bench` mesurinel exakto odova pe ćiro kompjuteri.

Referencia mesurinipen — jek cikni virtuali mašina Linux le **2 jadrenca** (AVX-512), batch 16 × 256,
bajtako lavutno, zakone setingura (medijana katar pandž chardine startiribena pe jek zgomotoši VM, aleke ± 10 %):

| preset | tokenura/sek | efektivo GFLOPS | 100 M tokenura | 1 B tokenura |
|---|---:|---:|---:|---:|
| `nano` | 8,366 | 54 | 3.3 ćh | 1.4 d |
| `micro` | 3,981 | 79 | 7.0 ćh | 2.9 d |
| `mini` | 1,464 | 104 | 19.0 ćh | 7.9 d |
| `small` | 647 | 106 | 1.8 d | 18 d |

Katar 1 ke 2 thread-uri o `mini` kerdilo 2.04× maj sigo kate (733 → 1,494 tokenura/sek; 1.41× le
`--replicas 1`), aleke na dikh te 20 jadre dena 20×. Andre ande jek graf, e matrica-produkturi barjon šukar
(≈ 1.8× pe duj thread-uri), e atencia maj cikno (≈ 1.2×), thaj RMSNorm, e rotirime embeddinguri thaj o AdamW
update, gaći khanči; e replike katar e versija 0.3 čalaven kala kotora paš-paše, ali trubun
maj nekobor prozori ando batch sar so si thread-uri. Dži kaj džal kava pe but jadre naj mesurime:
vaś kodo si `germen bench --scaling` — ćhinel sa e kurba thaj o numero le thread-ongo pala savo
khanči na lel. **Mangav te čalaves `germen bench --scaling --json
bench.json` pe ćiro kompjuteri** — si e jekh sama te džanes. Jek generalo pravilo vaś
kalkulacia-optimalo sikavipen si paš 20 tokenura pe parametro; cikne modelura sikaven pes but data pe but
maj but.

E generacija lel jek key/value cache: 400 tokenura katar `mini` len paš 1 sekunda ando than le 15 pe le
valasi duj jadre.

## Sar si kerdo

```
crates/germen-core   the library: config, model, tokenizer, bpe, data, train, gradients,
                     generate, checkpoint, bench
crates/germen-studio GERMEN Studio: the server and the page behind `germen ui` (standard library only)
crates/germen-cli    the `germen` command line (clap)
```

* **Baza** — `flex` le Burnosko: thodo Rust, matrica-produkturi prekal o `gemm` crate, SIMD kernele
  (AVX2/AVX-512/SSE, NEON) alome **ando čalaviben**, but-thread-engo le rayon-esa. Jek generiko x86-64
  build aleke vi akana lel AVX2 pe procesori so si les.
* **Model** — blokuri le pre-norm, jekhetani QKV projekcia, kauzalo atencia, rotirime embeddinguri,
  na-phanli avrutni kerun, inicializacia sar ando GPT-2 (avrutne projekcie zuralisarde le `1/√(2·layers)`).
  O sikavipen lel jek kauzalo atencia pe blokuri so ni ćhinel e kotor opral e diagonala
  (sa o pasura 8–28 % maj sigo pe duj jadre, pala o mere le modelesko; valasi vartenca thaj
  gradientura); e evaluacia lel o jekhetano kernel le Burnosko, thaj e generacija jek key/value cache.
* **Tokenizeri** — bajturi, vaj jek bajtako BPE jek GPT-2-sar pre-tokenizeriesa (jek pauza ćepel
  le lavesa so avel pala late, o merge-uri khanči na perel prekal jek lav). O sikavipen le lavutnesko si deterministiko thaj
  lel numa e sikavdi kotor le lilesko; e kodifikacia si paralelo; vaće bajtako rindo džal thaj avel pale.
* **Sikavipen** — AdamW (β₂ = 0.95), linearo warm-up pala kodo kosinuso peripen, globalo-norma gradientosko
  ćhinipen, gradiento-kidipen, validacia pe fiksne prozori (dikhavdi ande nat pe token thaj
  bit pe bajt), atomika checkpointura, progreso prekal `Event` callbackura aleke jek grafiko front end
  te šaj te lel pale e valasi buklja.
* **Thread-uri** — sa e komanda čalavel sar jek buti-kerno le aparti thread-pooloski, so startirinel paralele
  bukli bi jek tradipen maškar o thread-uri (+ 7 % vaś `mini` dži ke + 25 % vaś `nano` pe duj jadre). Pe
  opral kodo, vaće mikro-batch ulavel pes ande **data-paralele replike**: kopie le modelesko, vaćo
  jek aparti autodiff graf, čalaven forward thaj backward pe aver thread-uri thaj lengere
  gradienturi dodel pen ande jek fiksno rindo, aleke jek čalaviben si repetabilo vaś jek dino numero thread-ongo thaj
  replikengo (+ 23 % dži ke + 44 % pe duj jadre, pala o model, le maj tala peak le memorijako;
  `--replicas 1` del o sade pas). O ulavipen le mikro-batch-engo pe thread-uri so sa ulavenas jek
  graf sas probime ande 0.2 thaj čhivdo avri; dikh [docs/PLAN.md](docs/PLAN.md).
* **Checkpoint** — jek skoli le `config.json`, `weights.bpk` (burnpack le Burnosko, f32),
  `optimizer.bpk` (momenturi le AdamW), `tokenizer.json` thaj `meta.json`. Checkpointura kerde katar e versija
  0.1 ćhivon pes pale. Katar 0.4 `meta.json` arakhel vi o mere thaj o SHA-256 le aver fajluri,
  dikhle pe vaće ćhivipen: jek xarado, ćhindo vaj mišto-amalardo fajlo si anavdo ando greša;
  maj purane checkpointura ćhivon pes bi dikhipen.
* **Studio** — `germen ui` startirinel jek cikno HTTP server kerdo numa le standardno biblioteka,
  phandlo ke `127.0.0.1`, thaj del jek pagina so si khetane (stilo, skripto thaj oxto čhibi andre; na
  ćhivel khanči avri). E pagina startirinel o valasi kodo vaś sikavipen, generacija thaj mesurinipen sar e komandako
  rindo thaj džal pala leste prekal evenimenturi. Ko šaj te vorbil le serveriesa: jek sekreto ande adresa (pala
  o `#`, so jek browseri khanči na bićhalel), o headeri `Host` thaj `Origin`, thaj jek
  Content-Security-Policy so mučhel te čalavel exakto jek skripto; vaće kala vudara si atakime
  le testurenca prekal jek čačo socket thaj mudarde pe rindo le 18 mutacia-dokazurenca, so o testuri trubun
  te dikhen ([docs/STUDIO.md](docs/STUDIO.md)).
* **Testura** — 251 testura (unit-testura le biblitekake, le komandake rindoske thaj le Studioske, thaj
  end-to-end čalaviben le čače programoske thaj le serverieske prekal socket), maškar lende: e atencia si
  kauzalo, e blokoski atencia si valasi le Burnoski (vartenca thaj gradienturi), e generacija le cache-esa si
  valasi le sa o forward pas, o kidine mikro-batchura si valasi jek bari batch, e replike dena
  e gradienturi jek bare grafoske thaj jek čalaviben si repetabilo bit pa bit, jek pas le optimizerosko pala
  pale-ćhivipen le AdamW stareskiro si valasi le pasesa jek bi-terdimasko čalavipen, jek checkpoint
  khanči na ačhel pe jek kotor kerdo thaj ne-finite zuralipena khanči na arakhen pes, dušmanke fajluri le tokenizeroske thaj
  le konfiguraciake si čhivde avri, vaće bajtengo rindo džal prekal o BPE round trip. Jek bit nanalo ande jek checkpoint fajlo
  dikhel pes thaj o fajlo anavel pes, thaj jek arakhipen ćhindo vaće vaxtesa agorisarel pes vaj čhivel pes avri.
  O adversarijalo audito si ande [docs/AUDIT.md](docs/AUDIT.md).
* **Dikhlo le aver, bi-phanle implementaciencar** (0.6) — e mreža, o pas le AdamW thaj o BPE
  tokenizeri sas pale-ćhindo ande NumPy thaj ando sade Python thaj kidine numaro pa numaro: o logituri, o
  loss, o gradiento vaće parametroske (le finite diferencenca) thaj pandž pasura le optimizerosko
  kerel jek le zaokrugliben (relativo greša tala 10⁻⁴) thaj vaće merge le tokenizeroski si valaso.
  Pe e charakter-nivelo Shakespeare recepta ando README le nanoGPT-oski jek `nano` model ašavel paš 1.72 nat pe
  bajt, mamuj 1.88 so nanoGPT dokumentinel (e recepti si aver: dikh e IV Kotor le
  [docs/AUDIT.md](docs/AUDIT.md)). O weight decay ašavel numa e matricurenge, thaj jek ačhado thaj pale-startirime
  čalavipen si valaso le bi-terdimasko. E sigipen mamuj aver framework-ura, thaj maj bare modelura mamuj
  nanoGPT-osko GPU baza, naj dikhle.

## Limite (versija 0.6)

* E kontrolna sumi arakhen mamuj e nesigurimata (jek bit nanalo, jek ćhindo fajlo, fajluri duj aver
  arakhipenge), na mamuj jekh so šaj te nanalol vi `meta.json`; checkpointura kerde angla 0.4
  naj dikhle.
* Sa o korpuso si čitime ande memorija (sar 16-bitenge token-id); memorija-mapime korpuri maj bare sar
  RAM si planime.
* Andre ande jek graf ekh nekobor operacie le pasesko (RMSNorm, rotirime embeddinguri, o AdamW update) na
  lel šukar e maj but jadre; e replike garaven kava kana `--batch` si bari sar o numero le thread-ongo, ali
  dži kaj džal kava pe but jadre naj mesurime hari.
* Bi mikso precizia thaj bi GPU baza.
* O korpuso `demo` si sintetiko thaj cikno: sikavel kaj o pipeline sikljol, khanči maj.
* Hari na mesurime pe Windows, macOS vaj pe jek mašina le but jadrenca — dikh opral sar te zumaves.
* GERMEN Studio sas čalavdo ando čačo browseri numa pe Linux, thaj numa ando Chromium; pe Windows thaj
  macOS lesko testura nakhen ando CI, ali khoni na kerdas buti le ekranesa kote, thaj khoni na kerdas buti lesa
  ekrani-citiťoresa.

Dikh [CHANGELOG.md](CHANGELOG.md), [docs/PLAN.md](docs/PLAN.md), [docs/AUDIT.md](docs/AUDIT.md) thaj
[docs/STUDIO.md](docs/STUDIO.md). Si amen mištimos le ćire kotorenge — e phravde issues si jek šukar startiribe
([CONTRIBUTING.md](CONTRIBUTING.md)).

## Licenca

MIT — dikh [LICENSE](LICENSE). Copyright © 2026 Alexandru-Ionuț Chiuță (Alexio).
