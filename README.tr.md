# GERMEN

**Küçük bir dil modelini sıfırdan, saf Rust ile, sıradan bir işlemcide eğitin.**

Python yok, CUDA yok, C veya C++ araç zinciri yok, hesap yok, ağ erişimi yok, telemetri yok.
Tek bir ikili dosya, tek bir metin dosyası, tek bir komut. [Burn](https://burn.dev) 0.22 üzerine, onun saf Rust
`flex` CPU arka ucuyla inşa edilmiştir.

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · [Українська](README.uk.md) · [Romani čhib](README.rmy.md) · **Türkçe** · [Qırımtatarca](README.crh.md) · [Русский](README.ru.md) · [Српски](README.sr.md) · [Slovenčina](README.sk.md) · [Български](README.bg.md) · [Hrvatski](README.hr.md) · [Ελληνικά](README.el.md) · [ייִדיש](README.yi.md) · [Čeština](README.cs.md) · [Polski](README.pl.md) · [Հայերեն](README.hy.md) · [Русиньскый язык](README.rue.md) · [Shqip](README.sq.md) · [Македонски](README.mk.md) · [Esperanto](README.eo.md) · [Latina](README.la.md)

🌐 **Web sitesi:** <https://germen.chiuta.ro> · [canlı Studio demosu](https://germen.chiuta.ro/demo.html)

## Ne olduğu — ve ne olmadığı

GERMEN, **token'lar** üzerinde GPT tarzı bir ağı (RMSNorm, döner konumlar, kare-ReLU ileri beslemeli katman, yanlılık yok) eğitir.
Varsayılan olarak bir token bir **bayttır**: sözlük 256 bayt değerinden oluşur, bu yüzden herhangi bir
metin — Romence aksanlı harfler dahil — hiçbir hazırlık gerektirmeden çalışır. `--tokenizer bpe` ile GERMEN
önce kendi metninizden bayt düzeyinde bir BPE sözlüğü (en fazla 65.536 token) öğrenir; böylece aynı
bağlam penceresi birkaç kat daha fazla metin alır (sıradan düzyazı için tipik olarak 3–4 kat). Belirteçleyici
modelle birlikte saklanır.

Burası **öğrenme ve deney için bir atölyedir** ve araştırma için bir temeldir: bir ağın rastgele gürültüden
metninizin yazımına, noktalamasına ve üslubuna dakikalar içinde ulaşmasını izleyebilirsiniz.
Bir sohbet botu **fabrikası değildir**. Birkaç yüz megabaytlık veriyle eğitilmiş 1–25 milyon parametreli bir model,
bir metnin *biçimini* (sözcükleri, dil bilgisi parçalarını, düzenini) öğrenir; dünya bilgisini ya da
konuşmayı değil. Kullanışlı asistanlar, masaüstü bir işlemcinin sunduğundan kat kat daha fazla hesaplama gücü gerektirir.

## Hızlı başlangıç

Rust 1.95 veya daha yenisine ihtiyacınız var ([rustup.rs](https://rustup.rs); Windows'ta ayrıca
Visual Studio Build Tools ister). Sonra:

```bash
cargo build --release
./target/release/germen bench                      # how fast is THIS computer?
./target/release/germen bench --scaling            # ...and how does it grow with the number of threads?
./target/release/germen train --demo --preset micro --steps 300
./target/release/germen generate                   # text from the model you just trained
```

Windows'ta `target\release\germen.exe` kullanın. Derlenmiş ikili dosyalar sürümlere eklenmiştir.

Kendi metninizle eğitin — herhangi bir dosya, herhangi bir dil:

```bash
germen train --data my-corpus.txt --preset mini --tokenizer bpe --vocab 4096 --steps 5000 --out my-model
germen generate --model my-model --prompt "Era odată " --max-new 400
```

Eğitim sırasında **Ctrl-C**'ye basın: geçerli adımı bitirir, kaydeder ve çıkar. Daha sonra aynı komuta
`--resume` ekleyerek devam edin: ağırlıklar, adım sayacı ve AdamW durumu geri yüklenir; böylece
eğitim, soğuk yeniden başlatmanın yol açtığı kayıp sıçraması olmadan sürer (rastgele metin pencereleri yeniden seçilir).

Aynı `train` komutunu `--resume` *olmadan* yeniden çalıştırmak reddedilir; böylece eğitilmiş bir modelin
yanlışlıkla üzerine yazılamaz; bilerek baştan başlamak için `--overwrite` ekleyin.

## Pencere: GERMEN Studio

Komut satırı yerine bir pencere mi tercih edersiniz?

```bash
germen ui
```

**GERMEN Studio**'yu açar: bir metin seçin, **Start training**'e basın ve bir modelin öğrenişini izleyin — kayıp
eğrisini, hızı ve ağ geliştikçe yazdığı örnekleri. Aynı pencere, modellerinizden metin üretir, dosyalarını
denetler ve onarır, bilgisayarınızın hızını ölçer; hepsi yukarıdaki komutlarla aynı kodu kullanır. Sekiz dilde gelir,
açık ve koyu temalıdır,
telefon boyutunda bir pencereye de geniş bir ekrana da uyar ve klavyeyle ve
ekran okuyucuyla kullanılmak üzere tasarlanmıştır.

Yalnızca `127.0.0.1` üzerinde dinleyen küçük bir sunucudur ve sunduğu tek bir sayfadır: kurulacak,
indirilecek, herhangi bir yere gönderilecek hiçbir şey yoktur. Yazdırdığı adres yalnızca bu çalıştırma için
geçerli bir gizli anahtar içerir; bu yüzden ona yalnızca bu adresle açılan pencere (ya da siz) komut verebilir. Modeller ve
metinler `~/GERMEN` içinde tutulur (`--workspace` bunu değiştirir); `--no-open` yalnızca adresi yazdırır. Nasıl
güvence altına alındığı ve gerisi: [docs/STUDIO.md](docs/STUDIO.md).

## Komutlar

| komut | ne yapar |
|---|---|
| `germen info` | algılanan işlemciler ve SIMD düzeyi, model boyutları ve ağırlıklar için bellek |
| `germen bench` | her model boyutu için gerçek eğitim adımlarını zamanlar ve 100 M ile 1 B token için süreyi tahmin eder; `--scaling` ölçümü 1, 2, 4, … iş parçacığıyla yineler ve hızlanma eğrisini yazdırır; `--json FILE` sayıları kaydeder |
| `germen demo-corpus` | küçük bir dil bilgisinden üretilmiş yapay bir Romence derlem yazar (`--size-mb`) |
| `germen train` | sıfırdan eğitir (`--data FILE` veya `--demo`) ya da `--resume` ile devam eder |
| `germen generate` | eğitilmiş bir modelden anahtar/değer önbelleğiyle metin örnekler (`--temperature`, `--top-k`, `--prompt`) |
| `germen verify` | bir kontrol noktasını denetler: her dosyanın boyutunu ve SHA-256 değerini `meta.json` ile karşılaştırır (`sha256sum`'ın yazdırdığı); `--recover` yarıda kesilmiş bir kaydı, hiç metin gerektirmeden tamamlar |
| `germen ui` | grafik arayüz GERMEN Studio'yu açar: yalnızca `127.0.0.1` üzerinde bir sunucu ve kendi penceresi (`--workspace`, `--port`, `--no-open`); bkz. [docs/STUDIO.md](docs/STUDIO.md) |

Bilmeye değer eğitim seçenekleri: `--tokenizer byte|bpe` ve `--vocab N` (BPE boyutu); `--batch` ve
`--accum` (gradyan birikimi: etkin yığın ikisinin çarpımıdır, bellek ise yalnızca
`--batch` kadardır); `--replicas N` (her mikro yığını iş parçacıkları arasında paylaşan model kopyaları; 0
= otomatik, 1 = kapalı; iş parçacığı sayısından az olmayan bir `--batch` seçin); `--grad-clip`
(genel gradyan normu, varsayılan 1); `--lr`, `--warmup`, `--weight-decay`. `germen train --help` hepsini
listeler. İşçi iş parçacığı sayısını sınırlamak için herhangi bir komuta `--threads N` ekleyin (varsayılan,
her mantıksal işlemcidir). Komut satırının iletileri şu anda Romencedir.

## Model boyutları

| ön ayar | parametre | katman × kafa × genişlik | ağırlıklar (f32) |
|---|---:|---|---:|
| `nano` | 0.85 M | 4 × 4 × 128 | 3 MiB |
| `micro` | 2.76 M | 6 × 6 × 192 | 11 MiB |
| `mini` | 10.82 M | 6 × 6 × 384 | 41 MiB |
| `small` | 25.44 M | 8 × 8 × 512 | 97 MiB |
| `base` | 85.35 M | 12 × 12 × 768 | 326 MiB |

Boyutlar 256 token'lık bayt sözlüğü içindir; V token'lık bir BPE sözlüğü
2·(V − 256)·width parametre ekler (gömme ve çıkış başlığı). Eğitim ayrıca AdamW'nin iki moment
tahminini (≈ ağırlıkların 4 katı) ve `--batch` ile `--seq` ile büyüyen etkinleştirmeleri bellekte tutar.

## Ne kadar sürer?

Eğitimin maliyeti yaklaşık **6 × parametre × token** kayan nokta işlemidir (baytlarla,
1 MB metin = 1 M token). Bunu işlemcinizin gerçekten sunduğu değere bölün, süreyi bulursunuz.
`germen bench` tam olarak bunu sizin makinenizde ölçer.

Referans ölçüm — **2 çekirdekli** (AVX-512) küçük bir Linux sanal makinesi, yığın 16 × 256,
bayt sözlüğü, varsayılan ayarlar (gürültülü bir sanal makinede art arda dönüşümlü beş çalıştırmanın ortancası, yani ± %10):

| ön ayar | token/sn | etkin GFLOPS | 100 M token | 1 B token |
|---|---:|---:|---:|---:|
| `nano` | 8,366 | 54 | 3.3 sa | 1.4 gün |
| `micro` | 3,981 | 79 | 7.0 sa | 2.9 gün |
| `mini` | 1,464 | 104 | 19.0 sa | 7.9 gün |
| `small` | 647 | 106 | 1.8 gün | 18 gün |

1'den 2 iş parçacığına geçmek burada `mini`'yi 2.04 kat hızlandırdı (733 → 1,494 token/sn; `--replicas 1` ile
1.41 kat), bu yüzden 20 çekirdeğin 20 kat vermesini beklemeyin. Tek bir grafik içinde matris çarpımları iyi ölçeklenir
(iki iş parçacığında ≈ 1.8 kat), dikkat daha az (≈ 1.2 kat), RMSNorm, döner gömmeler ve AdamW
güncellemesi ise neredeyse hiç ölçeklenmez; 0.3 sürümünün kopyaları bu parçaları yan yana çalıştırır, ancak
yığın başına en az iş parçacığı sayısı kadar pencere gerektirir. Bunun çok çekirdekte ne kadar sürdüğü
ölçülmedi: `germen bench --scaling` bunun içindir — tüm eğriyi ve bundan sonrasında hiçbir kazanç
elde edilmeyen iş parçacığı sayısını yazdırır. **Lütfen kendi makinenizde `germen bench --scaling --json
bench.json` çalıştırın** — bilmenin tek yolu budur. Hesaplama açısından en uygun eğitim için yaygın bir
pratik kural, parametre başına yaklaşık 20 token'dır; küçük modeller çoğu zaman bundan çok daha fazla
veriyle eğitilir.

Üretim bir anahtar/değer önbelleği kullanır: `mini`'den 400 token, aynı iki çekirdekte 15 saniye yerine
yaklaşık 1 saniye sürer.

## Nasıl inşa edildi

```
crates/germen-core   the library: config, model, tokenizer, bpe, data, train, gradients,
                     generate, checkpoint, bench
crates/germen-studio GERMEN Studio: the server and the page behind `germen ui` (standard library only)
crates/germen-cli    the `germen` command line (clap)
```

* **Arka uç** — Burn'ün `flex`'i: saf Rust, `gemm` crate'i üzerinden matris çarpımları, **çalışma zamanında** seçilen
  SIMD çekirdekleri (AVX2/AVX-512/SSE, NEON), rayon ile çok iş parçacıklı. Bu nedenle genel bir x86-64
  derlemesi, AVX2'ye sahip bir işlemcide yine de AVX2 kullanır.
* **Model** — ön-normlu bloklar, birleşik QKV izdüşümü, nedensel dikkat, döner gömmeler,
  bağlanmamış çıkış başlığı, GPT-2 tarzı ilk değer atama (çıkış izdüşümleri `1/√(2·layers)` ile ölçeklenir).
  Eğitim, köşegenin üstündeki kısmı hiç hesaplamayan blok bazlı nedensel dikkat kullanır
  (model boyutuna göre iki çekirdekte tüm adımlar %8–28 daha hızlı; aynı değerler ve
  gradyanlar); değerlendirme Burn'ün birleşik çekirdeğini, üretim ise bir anahtar/değer önbelleği kullanır.
* **Belirteçleyici** — baytlar ya da GPT-2'ye benzer bir ön belirteçleyiciyle bayt düzeyinde BPE (bir boşluk kendisinden
  sonra gelen sözcüğe yapışır, birleştirmeler sözcük sınırını asla geçmez). Sözlüğün eğitimi deterministiktir ve
  yalnızca metnin eğitim kısmını kullanır; kodlama paraleldir; her bayt dizisi gidiş-dönüşte aynen korunur.
* **Eğitim** — AdamW (β₂ = 0.95), doğrusal ısınma ve ardından kosinüs azalması, genel normlu gradyan
  kırpma, gradyan birikimi, sabit pencereler üzerinde doğrulama (token başına nat ve bayt başına
  bit olarak bildirilir), atomik kontrol noktaları, ilerleme `Event` geri çağrıları üzerinden verilir; böylece grafik
  bir ön uç aynı döngüyü yeniden kullanabilir.
* **İş parçacıkları** — komutun tamamı, kendi iş parçacığı havuzunun tek bir işçisi olarak çalışır; bu da paralel
  döngüleri iş parçacıkları arası devir olmadan başlatır (iki çekirdekte `mini` için %7'den `nano` için %25'e kadar artış). Bunun
  üzerine her mikro yığın **veri paralel kopyalara** bölünür: modelin kopyaları, her biri
  kendi otomatik türev grafiğiyle, farklı iş parçacıklarında ileri ve geri geçiş yapar ve gradyanları
  sabit bir sırayla toplanır; böylece bir çalıştırma, verilen iş parçacığı ve kopya sayısı için yeniden üretilebilirdir
  (modele göre iki çekirdekte %23 ile %44 arası artış, daha düşük bellek tepesiyle;
  `--replicas 1` olağan adımı verir). Mikro yığınları, hepsi tek bir grafiği paylaşan iş parçacıklarına yaymak
  0.2'de denendi ve reddedildi; bkz. [docs/PLAN.md](docs/PLAN.md).
* **Kontrol noktası** — `config.json`, `weights.bpk` (Burn'ün burnpack'i, f32),
  `optimizer.bpk` (AdamW momentleri), `tokenizer.json` ve `meta.json` içeren bir klasör. 0.1 sürümüyle yazılmış
  kontrol noktaları hâlâ yüklenir. 0.4'ten beri `meta.json` ayrıca diğer dosyaların boyutunu ve SHA-256 değerini kaydeder;
  bunlar her yüklemede denetlenir: hasarlı, kesilmiş ya da karışmış bir dosya hata iletisinde adıyla anılır;
  eski kontrol noktaları denetlenmeden yüklenir.
* **Studio** — `germen ui`, yalnızca standart kütüphaneyle yazılmış küçük bir HTTP sunucusu başlatır, bu sunucu
  `127.0.0.1`'e bağlıdır ve kendi içinde tam tek bir sayfa sunar (stil, betik ve sekiz dil içinde; hiçbir
  şey yüklemez). Sayfa, komut satırıyla aynı eğitim, üretim ve ölçüm kodunu başlatır ve onu olaylar
  aracılığıyla izler. Sunucuyla kimin konuşabileceği: adresteki bir gizli anahtar (tarayıcının asla göndermediği
  `#`'den sonra), `Host` ve `Origin` başlıkları ve tam olarak tek bir betiğin çalışmasına izin veren bir
  Content-Security-Policy; bu kapıların her biri gerçek bir soket üzerinden testlerle saldırıya uğrar ve sırayla
  18 mutasyon kanıtıyla kapatılır; testlerin bunu fark etmesi gerekir
  ([docs/STUDIO.md](docs/STUDIO.md)).
* **Testler** — 251 test (kütüphanenin, komut satırının ve Studio'nun birim testleri ile gerçek ikili dosyanın ve
  sunucunun soket üzerinden uçtan uca çalıştırmaları); bunlar arasında: dikkat
  nedenseldir, blok dikkati Burn'ün dikkatine eşittir (değerler ve gradyanlar), önbellekli üretim tam
  ileri geçişe eşittir, biriktirilmiş mikro yığınlar tek bir büyük yığına eşittir, kopyalar tek bir büyük grafiğin
  gradyanlarını verir ve bir çalıştırma bit bit yeniden üretilebilirdir, AdamW durumu yeniden yüklendikten sonraki bir
  eniyileyici adımı kesintisiz bir çalıştırmanın adımına eşittir, bir kontrol noktası asla yarım
  yazılı bırakılmaz ve sonlu olmayan ağırlıklar asla kaydedilmez, düşmanca belirteçleyici ve yapılandırma dosyaları
  reddedilir, her bayt dizisi BPE gidiş-dönüşünden sağ çıkar. Bir kontrol noktası dosyasında çevrilmiş bir bit
  yakalanır ve dosya adıyla anılır, herhangi bir anda yarıda kesilen bir kayıt tamamlanır ya da atılır.
  Saldırgan bakış açılı denetim [docs/AUDIT.md](docs/AUDIT.md) içindedir.
* **Bağımsız uygulamalara karşı denetlendi** (0.6) — ağ, AdamW adımı ve BPE
  belirteçleyicisi NumPy ve düz Python ile yeniden yazıldı ve sayı sayı karşılaştırıldı: logitler,
  kayıp, her parametrenin gradyanı (sonlu farklarla) ve beş eniyileyici adımı yuvarlama hassasiyetinde
  örtüşür (bağıl hata 10⁻⁴'ün altında) ve belirteçleyicinin her birleştirmesi aynıdır.
  nanoGPT'nin README'sindeki karakter düzeyi Shakespeare tarifinde bir `nano` model bayt başına yaklaşık 1.72 nat'a
  ulaşır; nanoGPT'nin belgelediği 1.88'e karşı (tarifler farklıdır: bkz.
  [docs/AUDIT.md](docs/AUDIT.md) Bölüm IV). Ağırlık sönümü yalnızca matrislere uygulanır, durdurulup yeniden başlatılan
  bir çalıştırma ise kesintisiz bir çalıştırmayla aynıdır. Diğer çerçevelere karşı hız ve nanoGPT'nin GPU taban çizgisine karşı
  daha büyük modeller karşılaştırılmadı.

## Sınırlamalar (sürüm 0.6)

* Sağlama toplamları kazalara karşı korur (çevrilmiş bir bit, kesilmiş bir dosya, iki farklı kayda ait dosyalar),
  `meta.json`'u da düzenleyebilen birine karşı değil; 0.4'ten önce yazılmış kontrol noktaları
  doğrulanamaz.
* Derlemin tamamı belleğe okunur (16 bitlik token kimlikleri olarak); RAM'den büyük, belleğe eşlenmiş
  derlemler planlanmaktadır.
* Tek bir grafik içinde adımın birkaç işlemi (RMSNorm, döner gömmeler, AdamW güncellemesi) ek çekirdekleri
  iyi kullanmaz; `--batch` iş parçacığı sayısından az olmadığında kopyalar bunu gizler, ancak
  bunun çok çekirdekte ne kadar sürdüğü henüz ölçülmedi.
* Karma duyarlık yok ve GPU arka ucu yok.
* `demo` derlemi yapaydır ve küçüktür: hattın öğrendiğini kanıtlar, daha fazlasını değil.
* Windows'ta, macOS'ta ya da çok çekirdekli bir makinede henüz ölçülmedi — nasıl yardım edebileceğiniz için yukarıya bakın.
* GERMEN Studio yalnızca Linux'ta ve yalnızca Chromium'da gerçek bir tarayıcıda çalıştırıldı; Windows ve
  macOS'ta testleri CI'da geçiyor, ancak penceresini orada henüz kimse kullanmadı ve kimse onu bir
  ekran okuyucuyla kullanmadı.

[CHANGELOG.md](CHANGELOG.md), [docs/PLAN.md](docs/PLAN.md), [docs/AUDIT.md](docs/AUDIT.md) ve
[docs/STUDIO.md](docs/STUDIO.md) dosyalarına bakın. Katkılara açığız — açık sorunlar (issues) iyi bir başlangıçtır
([CONTRIBUTING.md](CONTRIBUTING.md)).

## Lisans

MIT — bkz. [LICENSE](LICENSE). Copyright © 2026 Alexandru-Ionuț Chiuță (Alexio).
