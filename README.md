# nn-from-scratch: B2B lead scoring için saf NumPy sinir ağı

[English version: README.en.md](README.en.md)

> **UYARI: `data/synthetic_leads.csv` içindeki tüm satırlar SENTETİKTİR.** Gerçek bir şirkete, kişiye ya da CRM kaydına ait değildir.
>
> **Toplam (kanal) oranları gerçek benchmark'lardan alındı; unvan ve sektör etkileri (ve diğer özellik etkileri) kurgulandı.** E-posta ve LinkedIn kanallarının toplam cevap oranları 2025-2026 benchmark raporlarına birebir kalibre edilmiştir. Unvan ve sektör etkilerinin yönü ve göreli büyüklüğü B2B Data Index medyanlarından esinlenmiştir, ama lead düzeyinde ölçülmüş gerçek etkiler değildir. Departman, şirket büyüklüğü, iş ilanı, fonlama ve teknoloji uyumu etkileri tamamen kurgudur.

## Amaç (GTM / RevOps bağlamı)

Outbound ekipleri her hafta binlerce kişiye ulaşır. Soğuk e-postaların yaklaşık yüzde 1 ile 3'üne, LinkedIn bağlantı isteklerinin yaklaşık yüzde 7'sine cevap gelir. Lead scoring, ulaşmadan önce bilinen firmografik, teknografik ve kanal bilgilerinden bir "cevap verme" olasılığı üretip listeyi sıralar. Bu proje:

- 2 katmanlı bir sinir ağını yalnızca NumPy ile yazar, geri yayılımı (backprop) elle türetir ve sayısal gradyan kontrolüyle doğrular.
- Eğitim yolunu PCA ile 2 boyuta indirip loss yüzeyini çizer.
- Ağı scikit-learn logistic regression ile karşılaştırır (dengesiz sınıflara uygun metrikler: PR AUC, precision@top-10%, lift).
- Modelin bulduğu etkileri veri üretimindeki GERÇEK ağırlıklarla yan yana koyar.

E-posta açma/tıklama ve web ziyareti gibi engagement kolonları bilerek yok: yalnızca outbound öncesinde bilinebilecek bilgiler kullanılır. Sonda, aynı ağın gerçek bir veri setinde çalıştığını gösteren kısa bir ek doğrulama bölümü var.

## Kaynaklar (27.11.2026 tarihinde açılıp okundu)

| Kaynak | Veri dönemi / yılı | Örneklem | Lisans / kullanım |
|---|---|---|---|
| [lemlist, The Outbound Report 2026](https://www.lemlist-lab.com/) | Ağustos 2025 - Temmuz 2026 | 62,8M mesaj, 111K kampanya, 9.487 gönderici | Raporun kamuya açık özeti; lisans belirtilmemiş; yalnızca oran referansı. |
| [Instantly, Cold Email Benchmark Report 2026](https://instantly.ai/cold-email-benchmark-report-2026) | 01.01.2025 - 18.12.2025 (sayfa metadata'sı), rapor 12.01.2026'da güncellendi | "Milyarlarca" e-posta etkileşimi (kesin sayı verilmemiş) | Raporun kamuya açık özeti; lisans belirtilmemiş; yalnızca oran referansı. |
| [B2B Data Index, Cold Email Benchmark Dataset 2026](https://huggingface.co/datasets/b2bdataindex/cold-email-benchmarks-2026) ([JSON](https://b2bdataindex.com/api/v1/benchmark-data.json)) | data_year 2026, son güncelleme 24.04.2026 | 74 ülke, 14 sektör, 4 kıdem seviyesi; kampanya sayısı verilmemiş | CC BY 4.0 (Hugging Face kartı); JSON: "Open research data, attribution to b2bdataindex.com required". |
| [Reachium, LinkedIn Outreach Benchmarks 2026](https://www.reachium.io/research/linkedin-outreach-benchmarks-2026) | 8 Ocak 2025 - 6 Ağustos 2026 (6 Ağustos 2026'da çekildi, aynı gün yayınlandı) | En az 30 gün olgunlaşmış 180.155 bağlantı isteği (toplam 204.847); tek bir platformun müşterileri | Kamuya açık araştırma sayfası; lisans belirtilmemiş; sayfa bir atıf formatı veriyor; yalnızca oran referansı. |

### Hangi oran nereden geldi

| Oran | Değer | Kaynak | Kullanım |
|---|---|---|---|
| E-posta cevap / gönderilen | %1,40 | lemlist (TEST 01, 58,2M e-posta) | **E-posta kanalı hedefi** |
| E-posta ortalama / üst %25 / üst %10 | %3,43 / %5,5+ / %10,7+ | Instantly | Doğrulandı; referans karşılaştırma (aşağıda) |
| LinkedIn kabul / gönderilen istek | %27,11 (48.836 / 180.155) | Reachium | **LinkedIn 1. aşama hedefi** |
| LinkedIn cevap / kabul edilen | %27,55 (13.456 / 48.836) | Reachium | **LinkedIn 2. aşama hedefi** |
| LinkedIn cevap / gönderilen istek | %7,47 (türetilmiş) | Reachium | **LinkedIn toplam hedefi** (iki aşamanın çarpımı) |
| LinkedIn toplantı / kabul edilen | %1,99 (973) | Reachium | Doğrulandı; hedef olarak kullanılmadı (çok az pozitif) |
| LinkedIn cevap oranı | %14,48 | lemlist | **Artık hedef değil**, yalnızca referans (lemlist bunu mesaj başına hesaplıyor, istek başına değil) |
| Interested oranı | %0,10 (e-posta) / %1,03 (LinkedIn) | lemlist | Doğrulandı; kullanılmadı |
| Sektör cevap medyanı | technology-software %5,0, ecommerce %4,8, healthcare-medical %3,0, manufacturing-engineering %2,6, finance-banking %2,2 | B2B Data Index | Sektör etkilerinin göreli büyüklüğü (log-odds farkı) |
| Kıdem cevap medyanı | manager %4,0, vp_director %2,5, c_suite %1,4 | B2B Data Index | Kıdem etkilerinin göreli büyüklüğü (log-odds farkı) |

Reachium'da "cevap", olumlu ya da olumsuz her türlü gelen mesajdır ("ilgilenmiyorum" da sayılır). Bu, buradaki `replied` hedefinin tanımıyla aynıdır.

Okunamayan veya bulunamayan oranlar: departman, şirket büyüklüğü, iş ilanı, fonlama ve teknoloji uyumu için bu dört kaynakta kullanılabilir bir oran yok. Reachium'un sektör ve şirket büyüklüğüne göre kabul oranı veren ayrı çalışmaları var; onları açıp doğrulamadığım için kullanmadım.

## Sentetik veri üretimi

`src/data.py`, `src/benchmarks.py`. 30.000 satır, seed = 42, logit gürültüsü N(0, 0,6).

### LinkedIn modelleme seçimi: iki aşama

LinkedIn için iki aşamalı üretimi seçtim: önce `accepted` (istek kabul edildi mi), sonra yalnızca kabul edilenler için `replied`. Nedenleri:

1. Reachium'un yayınladığı ölçümler iki aşamalıdır (%27,11 kabul ve %27,55 kabul edilenlerden cevap); %7,47 bunlardan türetilmiştir. İki aşama, üç değeri birden kontrol etmeye izin verir.
2. Gerçek LinkedIn akışında cevap ancak kabulden sonra gelebilir; tek aşamalı model bu yapıyı kaybeder.
3. Modelin hedefi yine tek: gönderilen istek başına `replied`. `accepted` kolonu CSV'de bir sonuç alanı olarak duruyor ama modele girdi olarak **verilmiyor** (sızıntı olurdu).

```
f(x) = sektör + kıdem + 0.30*e - 0.50*e^2 + 0.05*job_posts_90d + 0.70*1[job_posts_90d >= 6]
       + 0.50*recent_funding + 1.20*(tech_fit - 0.5) + 1.50*(tech_fit - 0.5)*senior + departman
       (e = log10(employees) - 2.3, senior = 1 eğer VP veya C-level; tüm katsayılar kurgu)

Email:     replied  ~ Bernoulli(sigmoid(a_E + f(x) + N(0, 0.6)))
LinkedIn:  accepted ~ Bernoulli(sigmoid(b_acc + 0.5*f(x) + N(0, 0.6)))
           replied  = accepted * Bernoulli(sigmoid(b_rep + f(x) + N(0, 0.6)))
```

Sabitler ikiye bölme (bisection) ile çözülür:
- a_E: Email satırlarında ortalama p = %1,40 (lemlist). a_E = -5,118.
- b_acc: LinkedIn satırlarında ortalama kabul olasılığı = %27,11. b_acc = -1,292.
- b_rep: kabul olasılığıyla ağırlıklı ortalama cevap olasılığı = %27,55. b_rep = -1,764.
- Böylece LinkedIn'de beklenen cevap / gönderilen = %27,11 x %27,55 = %7,47.

Kabul aşamasında profil uyumunun etkisinin cevap aşamasının yarısı olması (0.5*f) kurgusal bir varsayımdır.

Sektör ve kıdem log-odds farkları (B2B Data Index medyanlarından): SaaS +0,679, E-commerce +0,636, Healthcare +0,147, FinTech -0,171 (Manufacturing'e göre); VP -0,486, C-level -1,077 (Manager'a göre). Departman: Sales +0,4, Marketing +0,2, RevOps +0,6, IT -0,2 (Finance'a göre, kurgu).

### Kanal dağılımı seçimi

lemlist'te hacmin %7,3'ü LinkedIn. Bu payla 30.000 satırda yalnızca yaklaşık 2.200 LinkedIn satırı olurdu; gerçekleşen oran örneklem gürültüsüyle hedeften kayardı (önceki sürümde 1.401 satırla %12,78 / hedef %14,48). Bu yüzden LinkedIn payını **%25** yaptım (karma kanal çalışan bir ekibi temsil eden bir tasarım tercihi) ve toplam satırı 30.000'e çıkardım. Sonuç: 22.545 Email, 7.455 LinkedIn satırı. Toplam pozitif oranı (%2,81) bir benchmark değil, bu kanal karışımının sonucudur.

Diğer dağılımlar (kurgu): employees 10^N(2.3, 0.6) ve [10, ~20000] aralığına kırpılır; industry Manufacturing 0.20, SaaS 0.30, FinTech 0.15, E-commerce 0.20, Healthcare 0.15; seniority Manager 0.55, VP 0.30, C-level 0.15; department Finance 0.15, Sales 0.30, Marketing 0.25, RevOps 0.10, IT 0.20; job_posts_90d Poisson(exp(0.6*e + 1.0)); recent_funding Bernoulli(0.2); tech_fit Beta(2, 2).

### Kalibrasyon kontrolü (gerçek çalıştırma)

| Kırılım | n | Kaynak | Benchmark | Sentetik beklenen | Sentetik gerçekleşen |
|---|---|---|---|---|---|
| Email: cevap / gönderilen | 22545 | lemlist | %1,40 | %1,40 | %1,27 |
| LinkedIn: kabul / gönderilen | 7455 | Reachium | %27,11 | %27,11 | %27,63 |
| LinkedIn: cevap / kabul | 2060 | Reachium | %27,55 | %27,55 | %26,94 |
| LinkedIn: cevap / gönderilen | 7455 | Reachium | %7,47 | %7,47 | %7,44 |
| Sektör (Email satırları): Manufacturing | 4502 | B2B Data Index | %2,60 | %0,98 | %1,04 |
| SaaS | 6692 | B2B Data Index | %5,00 | %1,87 | %1,52 |
| FinTech | 3415 | B2B Data Index | %2,20 | %0,81 | %0,70 |
| E-commerce | 4541 | B2B Data Index | %4,80 | %1,81 | %1,61 |
| Healthcare | 3395 | B2B Data Index | %3,00 | %1,08 | %1,21 |
| Kıdem (Email satırları): Manager | 12384 | B2B Data Index | %4,00 | %1,70 | %1,55 |
| VP | 6795 | B2B Data Index | %2,50 | %1,22 | %1,07 |
| C-level | 3366 | B2B Data Index | %1,40 | %0,66 | %0,65 |

Kanal toplamları beklenen değerde hedefe birebir oturuyor; gerçekleşen değerlerdeki farklar Bernoulli örnekleme gürültüsü (Email'de %1,27, 22.545 satırda yaklaşık 1,6 standart hata). Sektör ve kıdemde mutlak seviyeler bilerek daha düşük, çünkü B2B Data Index "iyi hedeflenmiş, doğrulanmış listeler" için ve genel taban lemlist'ten geliyor; yalnızca sıralama ve göreli oranlar korunuyor.

Instantly referans karşılaştırması: Instantly'de üst %25 kampanya eşiği ortalamanın 1,6 katı (%5,5 / %3,43), üst %10 eşiği 3,1 katı (%10,7 / %3,43). Sentetik Email kanalında gerçek p'ye göre en iyi %25 lead'in ortalaması %3,50 (ortalamanın 2,5 katı), en iyi %10'un ortalaması %5,29 (3,8 katı). Tanımlar farklı (kampanya eşiği ile lead grubu ortalaması), yalnızca büyüklük sırası kontrolü.

![Kalibrasyon](figures/calibration.png)

Grafikte LinkedIn hedefleri Reachium'dan; lemlist'in %14,48 LinkedIn değeri ve Instantly'nin %3,43 e-posta ortalaması yalnızca kesikli referans çizgisi olarak gösteriliyor.

## Sonuçlar (validation, n = 9001, 253 pozitif, taban oran %2,81)

| Model | Accuracy | Log loss | ROC AUC | PR AUC | Precision@top-10% | Lift@top-10% |
|---|---|---|---|---|---|---|
| NN (2 katman, saf NumPy, 16 gizli nöron) | 0.9719 | 0.1100 | 0.7957 | 0.1299 | 0.1222 | 4.35 |
| Logistic Regression (scikit-learn, C=0.1) | 0.9719 | 0.1101 | 0.7957 | 0.1284 | 0.1211 | 4.31 |

ROC AUC farkı (NN - LR) = +0,0000, bootstrap %95 güven aralığı [-0,0012, +0,0014]: fark yok.

Nasıl okunur: accuracy burada anlamsız, çünkü herkese "cevap vermez" demek de yaklaşık %97,2 verir. Asıl metrikler PR AUC ve lift: model skoruna göre ilk %10'luk dilimdeki 900 lead'in %12,2'si cevap veriyor; rastgele seçimde bu oran %2,8. Yani aynı outbound eforuyla yaklaşık 4,3 kat fazla cevap. Verideki doğrusal olmayan terimler NN'e bu veri boyutunda ölçülebilir bir avantaj sağlamıyor.

![Loss eğrileri](figures/loss_curves.png)

![ROC ve PR](figures/roc_pr_curves.png)

### Özellik etkileri: model ne buldu, gerçek ne?

Sol: veri üretimindeki GERÇEK log-odds ağırlıkları ile LR katsayıları (sayısallar 1 standart sapma başına). Etiketler: [benchmark totals, approx.] kanal toplamlarından türetilen yaklaşık LinkedIn etkisi (logit(%7,47) - logit(%1,40) = +1,74), [fictional, BDI ratio] B2B Data Index oranlarından esinlenen kurgu, [fictional] tamamen kurgu. Sağ: NN ve LR için permutation importance (validation ROC AUC düşüşü, 10 tekrar).

![Özellik etkileri](figures/feature_effects.png)

Kanal açık ara en önemli özellik; ardından tech_fit, departman ve job_posts_90d. LR, kanal, kıdem ve sektör etkilerini doğru yönde buluyor. ICP için not: B2B Data Index'e göre kıdem arttıkça e-posta cevap oranı düşüyor (manager %4,0, VP %2,5, C-level %1,4); bu veride C-level'ı öne çıkaran tek şey kurgusal tech_fit x kıdem etkileşimi.

### Loss landscape

Açıklanan varyans: PC1 %96,15, PC2 %3,33, toplam %99,48.

![Kontur + GD yolu](figures/landscape_contour.png)

![3D yüzey + GD yolu](figures/landscape_surface3d.png)

## Mimari ve backprop

Tam olarak 2 katman: `X -> tanh gizli katman (h) -> sigmoid çıkış`. Kayıp: binary cross entropy + L2 (yalnızca ağırlıklar).

```
Z1 = X W1 + b1,   H = tanh(Z1),   Z2 = H W2 + b2,   P = sigmoid(Z2)
L  = -(1/n) * sum[ y log P + (1-y) log(1-P) ] + (lambda/2) * (||W1||^2 + ||W2||^2)

dZ2 = (P - y) / n                  # sigmoid + BCE birlikte sadeleşir
dW2 = H^T dZ2 + lambda W2,   db2 = sum(dZ2)
dH  = dZ2 W2^T
dZ1 = dH * (1 - H^2)               # tanh'(z) = 1 - tanh(z)^2
dW1 = X^T dZ1 + lambda W1,   db1 = sum(dZ1)
```

Eğitim: full-batch gradient descent, öğrenme oranı 0,5, 3000 adım; her adımda tüm parametre vektörü (snapshot) ve train/validation kaybı kaydedilir. Bölme: katmanlı %70 train (20.999) / %30 validation (9.001), seed = 7; sayısallar train istatistikleriyle standardize edilir; kategorikler one-hot (15 girdi). Gizli nöron {4, 8, 16}, L2 {1e-3, 1e-2, 3e-2} ve LR için C {0.01, 0.1, 1, 10, 100, 1e4}, validation setine dokunmadan train satırlarının içinden ayrılan %25'lik bir alt bölmede log loss ile seçildi: h=16, L2=1e-3, C=0.1.

### Gradyan kontrolü

Her parametre için merkezi sonlu fark, h = 1e-5, float64, 300 train satırı. Relatif hata = `||g_analitik - g_sayısal|| / (||g_analitik|| + ||g_sayısal||)`. Kontrol geçmezse `main.py` durur.

| Veri | Parametre | Relatif hata | Maks. mutlak fark | Sonuç |
|---|---|---|---|---|
| Sentetik | 273 | 6.038e-11 | 1.155e-11 | PASS |

### Loss landscape yöntemi

1. Her snapshot'tan final parametre çıkarılır: `D = theta_t - theta_final`.
2. `D` üzerinde NumPy SVD ile PCA; ilk 2 sağ tekil vektör yön olur.
3. `theta_final + a*d1 + b*d2` düzleminde 41 x 41 grid üzerinde train kaybı hesaplanır.
4. GD yolu bu düzleme izdüşürülüp kontur ve 3D yüzey üzerine çizilir.

## Nasıl çalıştırılır

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_real_data.py   # isteğe bağlı: ek doğrulama verisi (data/real/, commit edilmez)
python main.py
```

`main.py` sentetik veriyi üretir ve ana deneyi çalıştırır; `data/real/Leads.csv` varsa ek doğrulamayı da çalıştırır, yoksa uyarı verip atlar. Çıktılar: `figures/`, `figures/real/`, `results.json`. Süre: CPU'da yaklaşık 2 dakika.

## Dosya yapısı

```
main.py                       tek komutla tüm akış
scripts/download_real_data.py ek doğrulama verisini indirir ve doğrular
src/benchmarks.py             okunan benchmark oranları, kaynaklar, veri dönemleri
src/data.py                   sentetik veri üreteci, kalibrasyon, one-hot
src/real_data.py              X Education ön işleme, sızıntı listesi
src/nn.py                     2 katmanlı MLP, forward/backward, flatten/unflatten, full-batch GD
src/gradcheck.py              merkezi sonlu fark gradyan kontrolü
src/landscape.py              PCA (SVD) yönleri ve loss grid
src/metrics.py                accuracy, log loss, ROC AUC, PR AUC, precision/lift@10%, permutation importance
src/experiment.py             bölme, ölçekleme, ayar, eğitim, grafikler
data/synthetic_leads.csv      SENTETİK veri
figures/, figures/real/       PNG grafikler
results.json                  son çalıştırmanın tüm sayıları
```

## Sınırlamalar

- Yalnızca kanal toplamları benchmark'lara kalibre; özellik etkileri kurgu. Gerçek bir pipeline'ın dağılımını, eksik veriyi ve korelasyonları yansıtmaz.
- Benchmark'lar farklı tanımlar kullanır: lemlist cevap / gönderilen mesaj; Reachium cevap / kabul edilen ve cevap / gönderilen istek; B2B Data Index iyi hedeflenmiş listelerde 10 ile 90 yüzdelik aralığının medyanı; Instantly kampanya düzeyi. Hiçbiri lead düzeyinde birebir olasılık değildir.
- Reachium tek bir platformun müşteri tabanıdır ve en büyük 10 workspace isteklerin %76,19'unu oluşturur; B2B Data Index e-posta için ölçülmüştür, sektör ve kıdem farklarının LinkedIn'e de uygulanması bir varsayımdır.
- LinkedIn payı (%25) bir tasarım tercihidir; toplam pozitif oranı bu tercihe bağlıdır.
- Sentetik NN eğitim kaybı 3000 adımda hâlâ hafifçe düşüyor; daha uzun eğitim test edilmedi.
- Loss landscape, 273 boyutlu yüzeyin PCA düzlemindeki 2 boyutlu bir kesitidir.
- Ağın kendisi yalnızca NumPy ile yazıldı; karşılaştırma modeli ve metrikler için scikit-learn kullanıldı.

## Ek doğrulama: gerçek veri (X Education)

Bu bölüm ikinci plandadır. Amaç, aynı NumPy ağının gerçek ve dağınık bir veride de doğru çalıştığını göstermektir.

**Bu veri bir eğitim şirketinin (X Education, online kurs satışı) inbound lead verisidir; B2B outbound verisi değildir ve güncel değildir.** Hedef `Converted`.

### Verinin yılı

Toplama yılı hiçbir kaynakta belirtilmemiş. Bilinenler:
- Veri, UpGrad ve IIIT-B'nin bir lead scoring vaka çalışması ödevi için hazırlandı (Kaggle kopyalarındaki "Acknowledgements" notu).
- Kullanılan Kaggle sayfası (venkatasubramanian/lead-scoring-case-study, sürüm 1) 31.01.2022'de yayınlandı / güncellendi.
- Bu vaka çalışmasının GitHub'daki bulunabilen en eski kopyaları Haziran 2019 tarihli (ör. bhardwaj-sunil/Lead_Scoring_Case_Study, 16.06.2019); açıklamadaki huni görselinin dosya adı 08.01.2019 tarihini içeriyor.
- Sonuç: veri en geç 2019 başında mevcuttu; **toplama yılı belirtilmemiş.**

### Kaynak ve lisans

- Orijinal: Kaggle, https://www.kaggle.com/datasets/venkatasubramanian/lead-scoring-case-study (lisans: **Unknown**). Kaggle indirme için giriş istiyor; sayfa otomatik erişimde istek sınırına takıldı, API'den yalnızca başlık, açıklama, tarih ve lisans okunabildi.
- Kullanılan kopya: https://raw.githubusercontent.com/Devimullapudi/Lead_Scoring_Case-Study/main/Leads.csv
- Doğrulama: 9240 satır, 37 kolon, Converted = 1 olan 3561 satır (%38,54). Satır sayısı ve sınıf dağılımı, Kaggle'daki başka bir kopyanın (abhishekks03/leads-conversion-logistic-regression) veri gezginindeki değerlerle aynı. İki bağımsız GitHub kopyası (Devimullapudi ve BharatPanera) satır satır aynı, yalnızca satır sonu karakterleri farklı.
- Lisans belirsiz olduğu için CSV commit edilmez; `scripts/download_real_data.py` dosyayı `data/real/` altına indirir (`.gitignore` içinde).

### Ön işleme

- `Select` ve boş değerler eksik; kategoriklerde ayrı "Missing" seviyesi, train'de 30'dan az görülen seviyeler "Other"; one-hot. Sayısallar log1p, train medyanıyla doldurma ve eksiklik göstergesi. Yes/No kolonları 0/1. Sabit kolonlar çıkarıldı (Magazine, Receive More Updates About Our Courses, Update me on Supply Chain Content, Get updates on DM Content, I agree to pay the amount through cheque).
- Sızıntı nedeniyle çıkarılanlar: Prospect ID, Lead Number (kimlik); Tags (satış ekibinin temas sonrası etiketleri); Lead Quality (temsilci değerlendirmesi); Lead Profile (kalifikasyon sonrası profil); 4 Asymmetrique kolonu (temas sonrası aktiviteden skorlar); Last Activity, Last Notable Activity (son aktivite dönüşüm adımının kendisi olabilir).
- 66 girdi; katmanlı %70 train (6467) / %30 validation (2773).

### Sonuçlar (validation, n = 2773, taban oran %38,55)

| Model | Accuracy | Log loss | ROC AUC | PR AUC | Precision@top-10% | Lift@top-10% |
|---|---|---|---|---|---|---|
| NN (8 gizli nöron) | 0.8154 | 0.4192 | 0.8790 | 0.8310 | 0.9603 | 2.49 |
| Logistic Regression (C=1.0) | 0.7948 | 0.4632 | 0.8498 | 0.7944 | 0.9278 | 2.41 |

ROC AUC farkı (NN - LR) = +0,0292, bootstrap %95 güven aralığı [+0,0213, +0,0367]: bu veride NN anlamlı biçimde daha iyi. En önemli özellik "Total Time Spent on Website" (inbound bir engagement sinyali). Gradyan kontrolü: 545 parametre, relatif hata 1.138e-10, PASS. PCA açıklanan varyans: PC1 %88,07, PC2 %9,08.

![Loss eğrileri (gerçek)](figures/real/loss_curves.png)

![ROC ve PR (gerçek)](figures/real/roc_pr_curves.png)

![Özellik önemi (gerçek)](figures/real/feature_importance.png)

![Kontur (gerçek)](figures/real/landscape_contour.png)

![3D yüzey (gerçek)](figures/real/landscape_surface3d.png)
