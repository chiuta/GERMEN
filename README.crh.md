# GERMEN

**Küçük bir til modelini sıfırdan, saf Rust ile, adiy bir işlemcide oqutıñız.**

Python yoq, CUDA yoq, C yaki C++ areket zinciri yoq, hesap yoq, ağ irişimi yoq, telemetriya yoq.
Bir ikili dosya, bir metin dosyası, bir komanda. [Burn](https://burn.dev) 0.22 üzerinde, onıñ saf Rust
`flex` CPU arqa ucı ile yapılğan.

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · [Українська](README.uk.md) · [Romani čhib](README.rmy.md) · [Türkçe](README.tr.md) · **Qırımtatarca** · [Русский](README.ru.md) · [Српски](README.sr.md) · [Slovenčina](README.sk.md) · [Български](README.bg.md) · [Hrvatski](README.hr.md) · [Ελληνικά](README.el.md) · [ייִדיש](README.yi.md) · [Čeština](README.cs.md) · [Polski](README.pl.md) · [Հայերեն](README.hy.md) · [Русиньскый язык](README.rue.md) · [Shqip](README.sq.md) · [Македонски](README.mk.md) · [Esperanto](README.eo.md) · [Latina](README.la.md)

🌐 **Web saytı:** <https://germen.chiuta.ro> · [canlı Studio demosı](https://germen.chiuta.ro/demo.html)

## Ne olğanı — ve ne olmağanı

GERMEN, **token'lar** üzerinde GPT tarzında bir ağnı (RMSNorm, aylanuvcı mevqiler, kvadrat-ReLU ileri besleme, yanlılıqsız)
oqutır. Kelişim boyunca bir token bir **baytnıñ** özüdir: lugat 256 bayt qıymetinden ibaret, bunıñ içün her
metin — romen diakritik işaretleri de dahil — hiç azırlıqsız işleydir. `--tokenizer bpe` ile GERMEN
evvel öz metniñizden bayt seviyesinde bir BPE lugatını (en çoq 65.536 token) öğrenir, boylece aynı
bağlam penceresi birkaç kere ziyade metin sığdıra (adiy nesir içün adeten 3–4 kere). Tokenizator
model ile birge saqlanır.

Bu, **öğrenüv ve tecribe içün bir atölyedir** ve tedqiqat içün bir temeldir: bir ağnıñ tesadüfiy gürültüden
metniñizniñ imlâsına, noqta-virgülüne ve üslübına birkaç daqqa içinde yetişkenini közetip olasıñız.
Bu bir sohbet-bot **fabrikası degil**. Bir qaç yüz megabayt üzerinde oqutılğan 1–25 milyon parametreli bir model,
bir metinniñ *şeklini* (sözler, qrammatika parçaları, tertip) öğrenir; dünya bilgisini yaki
sohbetni degil. Faydalı yardımcılar masaüstü işlemcisiniñ berğenınden kati ziyade esaplav küçünı talap etir.

## Tez başlanğıç

Rust 1.95 yaki daa yañısı kerek ([rustup.rs](https://rustup.rs); Windows'ta ayrıca
Visual Studio Build Tools soray). Soñra:

```bash
cargo build --release
./target/release/germen bench                      # how fast is THIS computer?
./target/release/germen bench --scaling            # ...and how does it grow with the number of threads?
./target/release/germen train --demo --preset micro --steps 300
./target/release/germen generate                   # text from the model you just trained
```

Windows'ta `target\release\germen.exe` qullanıñız. Azır ikili dosyalar neşirlerge qoşulğandır.

Öz metniñiz ile oqutıñız — er bir dosya, er bir til:

```bash
germen train --data my-corpus.txt --preset mini --tokenizer bpe --vocab 4096 --steps 5000 --out my-model
germen generate --model my-model --prompt "Era odată " --max-new 400
```

Oqutuv vaqtında **Ctrl-C** basıñız: cari adımnı tamamlar, saqlar ve çıqar. Soñra aynı komanda ile
`--resume` ilâve etip devam etiñiz: ağırlıqlar, adım sayğıcı ve AdamW alı tiklenir, boylece
oqutuv soğuq yañıdan başlatuvnıñ sebep olğan zayiat sıçramasısız devam eter (tesadüfiy metin pencereleri yañıdan alınır).

Aynı `train` komandasını `--resume` *olmadan* tekrar çalıştırmaq ret etilir, ki oqutılğan bir modelniñ
yañılışlıqnen üstüne yazılmasın; qasıtlı surette baştan başlamaq içün `--overwrite` ilâve etiñiz.

## Pencere: GERMEN Studio

Komanda satırınıñ yerine bir pencereni tercih etesiñizmi?

```bash
germen ui
```

**GERMEN Studio**'nu açar: bir metin saylañız, **Start training** basıñız ve bir modelniñ nasıl öğrengenini közetiñiz — zayiat
eğrisini, tezlikni ve ağ yahşılaşqan sayın yazğan nümüneni. Aynı pencere modelleriñizden metin yazar, olarnıñ
dosyalarını teşkerir ve tüzetir ve kompüteriñizniñ tezligini ölçer; yuqarıdaki komandalar ile aynı
kod ile. Sekiz tilde kele, açıq ve qara tema ile,
telefon ölçüsindeki pencerege de keniş ekranğa da uyğun kele ve
klaviatura ile ve ekran oquvcı ile qullanılmaq içün yapılğandır.

Bu, yalnız `127.0.0.1` üzerinde dinlegen bir küçük server ve onıñ berğen bir sayfadır: qurmaq,
indirmek, bir yerge yollamaq kerek degil. Basqan adres yalnız bu çalıştırma içün
yaraqlı bir sır ihtiva eter, bunıñ içün oña yalnız onıñ ile açılğan pencere (yaki siz) emir bere bilir. Modeller ve
metinler `~/GERMEN` içinde saqlanır (`--workspace` onı deñiştirir); `--no-open` yalnız adresni basa. Nasıl
qorçalanğanı ve qalğanı: [docs/STUDIO.md](docs/STUDIO.md).

## Komandalar

| komanda | ne yapa |
|---|---|
| `germen info` | tapılğan işlemciler ve SIMD seviyesi, model ölçüleri ve ağırlıqlar içün hafıza |
| `germen bench` | er model ölçüsi içün aqiqiy oqutuv adımlarını vaqıtlandıra ve 100 M ile 1 B token içün vaqıtnı taqmin eter; `--scaling` ölçüvni 1, 2, 4, … ip ile tekrarlay ve tezlenüv eğrisini basa; `--json FILE` sanlarnı saqlay |
| `germen demo-corpus` | küçük bir qrammatikadan yaratılğan sünğiy bir romen korpusını yaza (`--size-mb`) |
| `germen train` | sıfırdan oquta (`--data FILE` yaki `--demo`) yaki `--resume` ile devam eter |
| `germen generate` | oqutılğan modelden açar/qıymet keşi ile metin yarata (`--temperature`, `--top-k`, `--prompt`) |
| `germen verify` | bir kontrol noqtasını teşkere: er dosyanıñ ölçüsini ve SHA-256 qıymetini `meta.json` ile tenkleştire (`sha256sum`nıñ basqanı); `--recover` yarıda kesilgen bir saqlavnı, hiç metin kerek olmadan, tamamlay |
| `germen ui` | grafik interfeys GERMEN Studio'nu açar: yalnız `127.0.0.1` üzerinde bir server ve öz penceresi (`--workspace`, `--port`, `--no-open`); bakıñız [docs/STUDIO.md](docs/STUDIO.md) |

Bilmege değer oqutuv paramentrleri: `--tokenizer byte|bpe` ve `--vocab N` (BPE ölçüsi); `--batch` ve
`--accum` (gradient yığılması: tesirli batch olarnıñ çarpımıdır, hafıza ise yalnız
`--batch` qadardır); `--replicas N` (er mikro-batch'ni ipler arasında paylaşqan model nusqaları; 0
= avtomatik, 1 = qapalı; ip sanından az olmağan bir `--batch` saylañız); `--grad-clip`
(umumiy gradient normı, kelişim boyunca 1); `--lr`, `--warmup`, `--weight-decay`. `germen train --help` olarnıñ
episini köstere. İş ipleriniñ sanını sınırlamaq içün er komandağa `--threads N` ilâve etiñiz (kelişim boyunca
er mantıqiy işlemci). Komanda satırınıñ haberleri şimdi romen tilindedir.

## Model ölçüleri

| ayarnama | parametr | qat × baş × kenişlik | ağırlıqlar (f32) |
|---|---:|---|---:|
| `nano` | 0.85 M | 4 × 4 × 128 | 3 MiB |
| `micro` | 2.76 M | 6 × 6 × 192 | 11 MiB |
| `mini` | 10.82 M | 6 × 6 × 384 | 41 MiB |
| `small` | 25.44 M | 8 × 8 × 512 | 97 MiB |
| `base` | 85.35 M | 12 × 12 × 768 | 326 MiB |

Ölçüler 256 token'lıq bayt lugatı içündir; V token'lıq bir BPE lugatı
2·(V − 256)·width parametr ilâve eter (ğömme ve çıqış başı). Oqutuv ayrıca AdamW'nıñ eki moment
taqmini (≈ ağırlıqlarnıñ 4 kerelisi) ve `--batch` ile `--seq` ile büyüyen aktivatsiyalarnı da saqlay.

## Ne qadar vaqıt ala?

Oqutuvnıñ narhı taqriben **6 × parametr × token** süzgüç noqtalı amel ola (baytlar ile,
1 MB metin = 1 M token). Munı işlemciñizniñ aqiqaten berğenine bölseñiz, vaqıtnı alırsıñız.
`germen bench` tam bunı sizniñ maşinañızda ölçer.

Mıraciat ölçüvi — **2 yadrolı** (AVX-512) küçük bir Linux virtual maşinası, batch 16 × 256,
bayt lugatı, kelişim ayarları (gürültülü VM'de bir-birine sırasıynan beş çalıştırmanıñ medianası, yani ± %10):

| ayarnama | token/san | tesirli GFLOPS | 100 M token | 1 B token |
|---|---:|---:|---:|---:|
| `nano` | 8,366 | 54 | 3.3 saat | 1.4 kün |
| `micro` | 3,981 | 79 | 7.0 saat | 2.9 kün |
| `mini` | 1,464 | 104 | 19.0 saat | 7.9 kün |
| `small` | 647 | 106 | 1.8 kün | 18 kün |

1'den 2 ipke keçmek bu yerde `mini`'ni 2.04 kere tezleştirdi (733 → 1,494 token/san; `--replicas 1` ile
1.41 kere), bunıñ içün 20 yadro 20 kere berip diye kütmeñiz. Bir graf içinde matritsa çarpımları yahşı ölçeklene
(eki ipte ≈ 1.8 kere), diqqat daa az (≈ 1.2 kere) ve RMSNorm, aylanuvcı ğömmeler ve AdamW
yañartuvı deyerlik ölçeklenmey; 0.3 versiyasınıñ nusqaları bu qısımlarnı yanaşıq çalıştıra, amma
er batch'te ip sanı qadar pencere kerek. Bunıñ çoq yadroda ne qadar devam etkeni
ölçülmegen: `germen bench --scaling` bunıñ içündir — bütün eğrini ve ondan soñ hiç fayda
olmağan ip sanını basa. **Lütfen öz maşinañızda `germen bench --scaling --json
bench.json` çalıştırıñız** — bilmeniñ yalğız yolu budır. Esaplav cihetinden eñ yahşı oqutuv içün keñ
yayılğan bir tecribe qaidesi, parametr başına taqriben 20 token'dır; küçük modeller çoqusı vaqıt bundan çoq ziyade
ğa oqutıla.

Yaratuv bir açar/qıymet keşi qullana: `mini`'den 400 token, aynı eki yadroda 15 saniyeniñ yerine
taqriben 1 saniye ala.

## Nasıl yapılğan

```
crates/germen-core   the library: config, model, tokenizer, bpe, data, train, gradients,
                     generate, checkpoint, bench
crates/germen-studio GERMEN Studio: the server and the page behind `germen ui` (standard library only)
crates/germen-cli    the `germen` command line (clap)
```

* **Arqa uç** — Burn'nıñ `flex`'i: saf Rust, `gemm` crate'i vasıtasınen matritsa çarpımları, **çalışuv vaqtında** saylanğan
  SIMD yadroları (AVX2/AVX-512/SSE, NEON), rayon ile çoq ipli. Bunıñ içün umumiy bir x86-64
  yığması AVX2'si olğan işlemcide yine AVX2 qullana.
* **Model** — ön-normalı bloklar, birleşik QKV proyeksiyası, sebebiy diqqat, aylanuvcı ğömmeler,
  bağlanmağan çıqış başı, GPT-2 tarzında başlanğıç qıymet berüv (çıqış proyeksiyaları `1/√(2·layers)` ile ölçekleştirile).
  Oqutuv, diagonal üstündeki qısımnı asla esaplamağan blok-blok sebebiy diqqat qullana
  (model ölçüsine köre eki yadroda bütün adımlar %8–28 daa tez; aynı qıymetler ve
  gradientler); baalav Burn'nıñ birleşik yadrosını, yaratuv ise açar/qıymet keşini qullana.
* **Tokenizator** — baytlar, yaki GPT-2'ge beñzegen bir ön-tokenizator ile bayt seviyesinde BPE (bir boşluq artından
  kelgen sözge yapışa, birleştirmeler asla söz hududından keçmey). Lugatnıñ oqutuvı deterministikdir ve
  metinniñ yalnız oqutuv qısmını qullana; kodlav paraleldir; er bayt sırası aynen qaytıp kele.
* **Oqutuv** — AdamW (β₂ = 0.95), çizgili qızdıruv, soñra kosinus azalması, umumiy-normalı gradient
  kesüvi, gradient yığılması, sabit pencereler üzerinde doğrulav (token başına nat ve bayt başına
  bit olaraq bildirile), atomik kontrol noqtaları, ilerleyiş `Event` qayta çağırışları vasıtasınen, boylece grafik
  bir ön uç aynı döngüni qayta qullana bile.
* **İpler** — bütün komanda, öz ip havuzınıñ bir işçisi olaraq çalışa, bu da paralel
  döngülerni iplerniñ arasında devirsiz başlata (eki yadroda `mini` içün %7'den `nano` içün %25'ke qadar artuv). Bunıñ
  üstüne er mikro-batch **veri-paralel nusqalarğa** bölüne: modelniñ nusqaları, er biri
  öz avtomatik türev grafi ile, başqa iplerde ileri ve geri keçe ve olarnıñ gradientleri
  sabit bir sıra ile toplanıla, boylece bir çalıştırma berilgen ip ve nusqa sanı içün tekrarlana bile
  (modelge köre eki yadroda %23'ten %44'ke qadar artuv, daa aşağı hafıza zirvesi ile;
  `--replicas 1` adiy adımnı bere). Mikro-batch'lerni bir grafni paylaşqan ipler üzerine yaymaq
  0.2'de sınalğan ve ret etilgen; bakıñız [docs/PLAN.md](docs/PLAN.md).
* **Kontrol noqtası** — `config.json`, `weights.bpk` (Burn'nıñ burnpack'i, f32),
  `optimizer.bpk` (AdamW momentleri), `tokenizer.json` ve `meta.json` olğan bir qutu. 0.1 versiyasınen yazılğan
  kontrol noqtaları yine yüklene. 0.4'ten berli `meta.json` ayrıca diger dosyalarnıñ ölçüsini ve SHA-256 qıymetini yaza,
  olar er yüklemede teşkerile: zarar körgen, kesilgen yaki qarışqan bir dosya hata haberinde adı ile añılır;
  eski kontrol noqtaları teşkerilmesiz yüklene.
* **Studio** — `germen ui`, yalnız standart kütüphane ile yazılğan küçük bir HTTP serverni başlata, bu server
  `127.0.0.1`'ge bağlıdır ve kendi içinde tam bir sayfa bere (stil, skript ve sekiz til içinde; hiç bir
  şey yüklemey). Sayfa, komanda satırı ile aynı oqutuv, yaratuv ve ölçüv kodunı başlata ve onı vaqialar
  vasıtasınen közete. Server ile kim lâf ete bile: adresteki bir sır (brauzerniñ asla yollamağan
  `#`'den soñ), `Host` ve `Origin` başlıqları ve tam bir skriptniñ çalışmasına izin bergen
  Content-Security-Policy; bu qapularnıñ er biri aqiqiy bir soket üzerinden testler ile hücum etile ve sırasınen
  18 mutatsiya isbatı ile qapatıla, testler bunı añlamaq kerek
  ([docs/STUDIO.md](docs/STUDIO.md)).
* **Testler** — 251 test (kütüphaneniñ, komanda satırınıñ ve Studio'nıñ birim testleri ile aqiqiy ikili dosyanıñ ve
  serverniñ soket üzerinden uçtan-uca çalıştırmaları); olar arasında: diqqat
  sebebiydir, blok diqqati Burn'nıñ diqqatine teñdir (qıymetler ve gradientler), keşli yaratuv tam
  ileri keçüvge teñdir, yığılğan mikro-batch'ler bir büyük batch'ke teñdir, nusqalar bir büyük grafniñ
  gradientlerini bere ve bir çalıştırma bit-bit tekrarlana bile, AdamW alınıñ qayta yüklengenden soñraki bir
  optimizator adımı, kesilmegen bir çalıştırmanıñ adımına teñdir, bir kontrol noqtası asla yarım
  yazılı qaldırılmay ve sonlu olmağan ağırlıqlar asla saqlanmay, duşmanlıq tokenizator ve yapılandırma dosyaları
  ret etile, er bayt sırası BPE gidiş-qaytuvdan sağ çıqa. Kontrol noqtası dosyasında çevrilgen bir bit
  tutıla ve dosya adı ile añıla, er bir anda kesilgen saqlav tamamlana yaki taşlana.
  Hücumcı naqıllı teşkerüv [docs/AUDIT.md](docs/AUDIT.md) içindedir.
* **Musteqil tatbiqlarğa qarşı teşkerildi** (0.6) — ağ, AdamW adımı ve BPE
  tokenizatorı NumPy ve adiy Python ile yañıdan yazıldı ve san-sanğa tenkleştirildi: logitler,
  zayiat, er parametrniñ gradienti (soñlu farqlar ile) ve beş optimizator adımı yuvarlav
  aniqlığında oynay (nisbiy hata 10⁻⁴'ten aşağı) ve tokenizatorıñ er birleştirmesi aynıdır.
  nanoGPT'niñ README'sindeki simvol seviyesindeki Şekspir tarifinde bir `nano` model bayt başına taqriben 1.72 nat'qa
  yete; nanoGPT'niñ qaydetkeni 1.88'ge qarşı (tarifler ayrıdır: bakıñız
  [docs/AUDIT.md](docs/AUDIT.md) IV Qısım). Ağırlıq sönüvi yalnız matritsalarğa tesir ete, toqtatılıp qayta başlatılğan
  çalıştırma ise kesilmegen çalıştırma ile aynıdır. Başqa çerçevelerge qarşı tezlik ve nanoGPT'niñ GPU
  esas çizgisine qarşı daa büyük modeller tenkleştirilmedi.

## Sınırlar (versiya 0.6)

* Kontrol cemleri qazalardan qorçalay (çevrilgen bir bit, kesilgen bir dosya, eki ayrı saqlavnıñ dosyaları),
  `meta.json`'nı da deñiştire bilgen birinden degil; 0.4'ten evvel yazılğan kontrol noqtaları
  doğrulanamaz.
* Bütün korpus hafızağa oqula (16 bitlik token kimlikleri olaraq); RAM'den büyük, hafızağa eşlengen
  korpuslar planlanğandır.
* Bir graf içinde adımnıñ bir qaç amelinde (RMSNorm, aylanuvcı ğömmeler, AdamW yañartuvı) ilâve yadrolar
  yahşı qullanılmay; `--batch` ip sanından az olmağanda nusqalar bunı yaşıra, amma
  bunıñ çoq yadroda ne qadar devam etkeni daa ölçülmegen.
* Aralaşıq aniqlıq yoq ve GPU arqa ucı yoq.
* `demo` korpusı sünğiy ve küçüktir: boru kemeriniñ öğrengenini isbatlay, daa ziyade degil.
* Windows'ta, macOS'ta yaki çoq yadrolı maşinada daa ölçülmegen — nasıl yardım etmek mümkünligi içün yuqarığa bakıñız.
* GERMEN Studio aqiqiy brauzerde yalnız Linux'ta ve yalnız Chromium'da çalıştırıldı; Windows ve
  macOS'ta onıñ testleri CI'da keçe, amma penceresini orada daa hiç kim qullanmadı ve onı ekran
  oquvcı ile hiç kim qullanmadı.

[CHANGELOG.md](CHANGELOG.md), [docs/PLAN.md](docs/PLAN.md), [docs/AUDIT.md](docs/AUDIT.md) ve
[docs/STUDIO.md](docs/STUDIO.md) dosyalarına bakıñız. Qatqılarğa açıqmız — açıq meseleler (issues) yahşı bir başlanğıçtır
([CONTRIBUTING.md](CONTRIBUTING.md)).

## Lisenziya

MIT — bakıñız [LICENSE](LICENSE). Copyright © 2026 Alexandru-Ionuț Chiuță (Alexio).
