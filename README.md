# nn-from-scratch: B2B lead scoring için saf NumPy sinir ağı

[English version: README.en.md](README.en.md)

> **UYARI: `data/synthetic_leads.csv` içindeki tüm satırlar SENTETİKTİR.** Gerçek bir şirkete, kişiye ya da CRM kaydına ait değildir. Kanal, sektör ve kıdem etkileri kamuya açık benchmark oranlarına kalibre edilmiştir; diğer etkiler açıkça işaretlenmiş varsayımlardır. Gerçek veri doğrulaması ayrı bir bölümdedir ve o veri bu repoda tutulmaz.

## Amaç (GTM / RevOps bağlamı)

Outbound ekipleri her hafta binlerce kişiye ulaşır, ama e-postaların yaklaşık yüzde 1 ile 3'üne cevap gelir. Lead scoring, ulaşmadan önce bilinen firmografik, teknografik ve kanal bilgilerinden bir "cevap verme" olasılığı üretip listeyi sıralar. Bu proje:

- 2 katmanlı bir sinir ağını yalnızca NumPy ile yazar, geri yayılımı (backprop) elle türetir ve sayısal gradyan kontrolüyle doğrular.
- Eğitim yolunu PCA ile 2 boyuta indirip loss yüzeyini çizer.
- Ağı scikit-learn logistic regression ile karşılaştırır (metrikler dengesiz sınıflara uygun: PR AUC, precision@top-10%, lift).
- Modelin bulduğu etkileri veri üretimindeki GERÇEK ağırlıklarla yan yana koyar.
- Aynı ağı gerçek bir lead scoring verisinde (X Education, Kaggle) de çalıştırır.

E-posta açma/tıklama ve web ziyareti gibi engagement kolonları sentetik veride bilerek yok: yalnızca outbound öncesinde bilinebilecek bilgiler kullanılır.

## Bölüm 1: Benchmark'a kalibre sentetik veri

### Kaynaklar (27.11.2026 tarihinde açılıp okundu)

| Kaynak | Link | Lisans |
|---|---|---|
| lemlist, The Outbound Report 2026 | https://www.lemlist-lab.com/ | Raporun kamuya açık özeti; lisans belirtilmemiş; yalnızca oran referansı olarak kullanıldı. |
| Instantly, Cold Email Benchmark Report 2026 | https://instantly.ai/cold-email-benchmark-report-2026 | Raporun kamuya açık özeti; lisans belirtilmemiş; yalnızca oran referansı olarak kullanıldı. |
| B2B Data Index, Cold Email Benchmark Dataset 2026 | https://huggingface.co/datasets/b2bdataindex/cold-email-benchmarks-2026 (JSON: https://b2bdataindex.com/api/v1/benchmark-data.json) | CC BY 4.0 (Hugging Face kartı). JSON meta alanı: "Open research data, attribution to b2bdataindex.com required". |

### Hangi oran nereden geldi

| Oran | Değer | Kaynak | Kullanım |
|---|---|---|---|
| E-posta cevap oranı | %1,40 | lemlist (TEST 01, 58,2M e-posta) | Email kanalı sabit terimi bu orana kalibre edildi |
| LinkedIn cevap oranı | %14,48 | lemlist (TEST 01, 4,6M mesaj) | LinkedIn kanalı sabit terimi bu orana kalibre edildi |
| Kanal hacim payı | e-posta %92,7 / LinkedIn %7,3 | lemlist (TEST 01) | Kanal dağılımı |
| Interested oranı | %0,10 (e-posta) / %1,03 (LinkedIn) | lemlist (TEST 01) | Doğrulandı, hedef olarak kullanılmadı (20.000 satırda yaklaşık 34 pozitif, eğitim için çok az) |
| Ortalama cevap / üst %25 / üst %10 | %3,43 / %5,5+ / %10,7+ | Instantly | Doğrulandı, kalibrasyon hedefi değil, yalnızca referans karşılaştırma (aşağıda) |
| Sektör cevap oranı medyanı | technology-software %5,0, ecommerce %4,8, healthcare-medical %3,0, manufacturing-engineering %2,6, finance-banking %2,2 | B2B Data Index | Sektör log-odds farkları |
| Kıdem cevap oranı medyanı | manager %4,0, vp_director %2,5, c_suite %1,4 | B2B Data Index | Kıdem log-odds farkları |

Sektör eşlemesi: SaaS = technology-software, E-commerce = ecommerce, Healthcare = healthcare-medical, Manufacturing = manufacturing-engineering, FinTech = finance-banking (en yakın satır; FinTech için ayrı bir satır yok). B2B Data Index değerleri "iyi hedeflenmiş, doğrulanmış listeler" içindir ve lemlist ortalamasından yüksektir; bu yüzden mutlak değerleri değil, yalnızca seviyeler arası oranları (log-odds farkı) aldım. Kontrol amaçlı okunan ama kullanılmayan bir değer: Türkiye cevap oranı medyanı %2,4 (aralık %1,5 ile %3,8).

Okuyamadığım veya bulamadığım oranlar: departman, şirket büyüklüğü, iş ilanı sayısı, fonlama ve teknoloji uyumu için bu üç kaynakta kullanılabilir bir oran yok. Bu etkiler aşağıda "varsayım" olarak işaretli.

### Üretim kuralları

`src/data.py`, `src/benchmarks.py`. 20.000 satır, seed = 42, logit gürültüsü N(0, 0,6).

| Kolon | Üretim |
|---|---|
| employees | 10^N(2.3, 0.6), [10, ~20000] aralığına kırpılır |
| industry | Manufacturing 0.20, SaaS 0.30, FinTech 0.15, E-commerce 0.20, Healthcare 0.15 (varsayım) |
| seniority | Manager 0.55, VP 0.30, C-level 0.15 (varsayım) |
| department | Finance 0.15, Sales 0.30, Marketing 0.25, RevOps 0.10, IT 0.20 (varsayım) |
| job_posts_90d | Poisson(exp(0.6 * (log10(employees) - 2.3) + 1.0)) |
| recent_funding | Bernoulli(0.20) |
| tech_fit | Beta(2, 2), 0 ile 1 arası |
| channel | Email 0.927, LinkedIn 0.073 (lemlist hacim payı) |
| replied | Hedef: cevap verdi (0/1) |

```
e = log10(employees) - 2.3,   senior = 1 eğer VP veya C-level
z = a[channel]                                    # kalibre edilen kanal sabiti
    + logit(r_sektör) - logit(r_Manufacturing)    # B2B Data Index
    + logit(r_kıdem)  - logit(r_Manager)          # B2B Data Index
    + 0.30*e - 0.50*e^2                           # varsayım (mid-market tatlı noktası)
    + 0.05*job_posts_90d + 0.70*1[job_posts_90d >= 6]   # varsayım (işe alım eşiği)
    + 0.50*recent_funding                         # varsayım
    + 1.20*(tech_fit - 0.5)                       # varsayım
    + 1.50*(tech_fit - 0.5)*senior                # varsayım (etkileşim)
    + department: Finance 0, Sales 0.4, Marketing 0.2, RevOps 0.6, IT -0.2   # varsayım
    + N(0, 0.6)
p = sigmoid(z),   replied ~ Bernoulli(p)
```

Benchmark log-odds farkları: SaaS +0,679, E-commerce +0,636, Healthcare +0,147, FinTech -0,171; VP -0,486, C-level -1,077. Kanal sabitleri ikiye bölme (bisection) ile çözülür, böylece her kanalda beklenen ortalama p tam olarak lemlist oranına eşit olur: a[Email] = -5,122, a[LinkedIn] = -2,469 (fark +2,653).

Sonuç: 20.000 satır, 433 pozitif (%2,17). Bu, lemlist'in birleşik cevap oranı olan %2,35'e yakın.

### Kalibrasyon kontrolü (gerçek çalıştırma)

| Özellik | Seviye | n | Kaynak | Benchmark | Sentetik beklenen | Sentetik gerçekleşen |
|---|---|---|---|---|---|---|
| channel | Email | 18599 | lemlist | %1,40 | %1,40 | %1,37 |
| channel | LinkedIn | 1401 | lemlist | %14,48 | %14,48 | %12,78 |
| industry | Manufacturing | 3974 | B2B Data Index | %2,60 | %1,68 | %1,79 |
| industry | SaaS | 5963 | B2B Data Index | %5,00 | %3,00 | %2,72 |
| industry | FinTech | 3000 | B2B Data Index | %2,20 | %1,35 | %1,63 |
| industry | E-commerce | 4089 | B2B Data Index | %4,80 | %2,96 | %2,45 |
| industry | Healthcare | 2974 | B2B Data Index | %3,00 | %1,90 | %1,71 |
| seniority | Manager | 10988 | B2B Data Index | %4,00 | %2,75 | %2,60 |
| seniority | VP | 6020 | B2B Data Index | %2,50 | %2,07 | %1,88 |
| seniority | C-level | 2992 | B2B Data Index | %1,40 | %1,21 | %1,14 |

Sektör ve kıdemde mutlak seviyeler bilerek daha düşük (genel taban lemlist'ten geliyor); sıralama ve oranlar korunuyor. LinkedIn gerçekleşen değerin beklenenden düşük olması 1401 satırlık örneklem gürültüsü.

Instantly referans karşılaştırması: Instantly'de üst %25 kampanya eşiği ortalamanın 1,6 katı (%5,5 / %3,43), üst %10 eşiği 3,1 katı (%10,7 / %3,43). Sentetik Email kanalında gerçek p'ye göre en iyi %25 lead'in ortalaması %3,49 (ortalamanın 2,5 katı), en iyi %10'un ortalaması %5,29 (3,8 katı). Tanımlar farklı (kampanya eşiği ile lead grubu ortalaması), bu yüzden yalnızca büyüklük sırası kontrolüdür.

![Kalibrasyon](figures/calibration.png)

### Sonuçlar (validation, n = 6001, 130 pozitif, taban oran %2,17)

| Model | Accuracy | Log loss | ROC AUC | PR AUC | Precision@top-10% | Lift@top-10% |
|---|---|---|---|---|---|---|
| NN (2 katman, saf NumPy) | 0.9783 | 0.0855 | 0.8245 | 0.1848 | 0.1100 | 5.08 |
| Logistic Regression (scikit-learn, C=1.0) | 0.9782 | 0.0847 | 0.8274 | 0.1879 | 0.1117 | 5.15 |

ROC AUC farkı (NN - LR) = -0,0029, bootstrap %95 güven aralığı [-0,0070, +0,0021]: anlamlı fark yok.

Nasıl okunur: accuracy burada anlamsız, çünkü herkese "cevap vermez" demek de yaklaşık %97,8 verir. Asıl metrikler PR AUC ve lift: model skoruna göre ilk %10'luk dilimdeki 600 lead'in %11'i cevap veriyor; rastgele seçimde bu oran %2,2. Yani aynı outbound eforuyla yaklaşık 5 kat fazla cevap. Verideki doğrusal olmayan terimler (e^2, eşik, etkileşim) NN'e bu veri boyutunda ölçülebilir bir avantaj sağlamıyor.

![Loss eğrileri](figures/loss_curves.png)

![ROC ve PR](figures/roc_pr_curves.png)

### Özellik etkileri: model ne buldu, gerçek ne?

Sol: veri üretimindeki GERÇEK log-odds ağırlıkları ile LR katsayıları (sayısallar 1 standart sapma başına; her satırda kaynağı [benchmark] veya [assumed] olarak yazıyor). Sağ: NN ve LR için permutation importance (bir özelliğin tüm kolonları birlikte karıştırıldığında validation ROC AUC düşüşü, 10 tekrar).

![Özellik etkileri](figures/feature_effects.png)

LR, kanal (LinkedIn), kıdem (C-level, VP) ve sektör etkilerini doğru yönde ve yakın büyüklükte buluyor (en büyük sapma E-commerce: gerçek +0,64, LR yaklaşık yarısı). En önemli özellik açık ara kanal, ardından tech_fit ve departman. ICP için pratik ders: B2B Data Index'e göre kıdem arttıkça cevap oranı düşüyor (manager %4,0, VP %2,5, C-level %1,4); bu veride C-level'ı öne çıkaran tek şey varsayım olarak eklenen tech_fit x kıdem etkileşimi.

### Loss landscape (sentetik)

Açıklanan varyans: PC1 %95,92, PC2 %3,64, toplam %99,55.

![Kontur + GD yolu](figures/landscape_contour.png)

![3D yüzey + GD yolu](figures/landscape_surface3d.png)

## Bölüm 2: Gerçek veri doğrulaması (X Education)

**Bu veri bir eğitim şirketinin (X Education, online kurs satışı) inbound lead verisidir; B2B outbound verisi değildir.** Hedef `Converted` (ödeme yapan müşteriye dönüştü mü). Burada amaç aynı NumPy ağının gerçek, dağınık bir veride de doğru çalıştığını göstermektir.

### Kaynak ve lisans

- Orijinal: Kaggle, https://www.kaggle.com/datasets/venkatasubramanian/lead-scoring-case-study (lisans: **Unknown**). Kaggle indirme için giriş istiyor.
- Kullanılan kopya: https://raw.githubusercontent.com/Devimullapudi/Lead_Scoring_Case-Study/main/Leads.csv (herkese açık GitHub kopyası).
- Doğrulama: 9240 satır, 37 kolon, Converted = 1 olan 3561 satır (%38,54). Kaggle'daki orijinal sayfa otomatik erişimde istek sınırına takıldı; API'den yalnızca başlık, açıklama ve lisans (Unknown) okunabildi. Satır sayısı ve sınıf dağılımı (9240 kayıt; 0: 5679, 1: 3561), Kaggle'da aynı verinin başka bir kopyasının (abhishekks03/leads-conversion-logistic-regression, Leads.csv) veri gezgininde görünen değerlerle aynı; kolonlar ve problem tanımı da orijinal sayfadaki açıklamayla örtüşüyor. Ayrıca iki bağımsız GitHub kopyası (Devimullapudi ve BharatPanera) satır satır karşılaştırıldı; içerik birebir aynı, yalnızca satır sonu karakterleri (LF / CRLF) farklı. Dosya baytı Kaggle'daki toplam boyutla (2.380.888) doğrudan karşılaştırılamıyor, çünkü o değer veri kümesindeki tüm dosyaların toplamı olabilir.
- Lisans belirsiz olduğu için CSV bu repoya **commit edilmez**. `python scripts/download_real_data.py` dosyayı `data/real/Leads.csv` yoluna indirir (`.gitignore` içinde) ve satır/kolon/pozitif sayısını kontrol eder.

### Ön işleme (`src/real_data.py`)

- `Select` ve boş değerler eksik sayılır. Kategoriklerde eksik = ayrı bir "Missing" seviyesi; train'de 30'dan az görülen seviyeler "Other" altında toplanır; en sık seviye referans olarak düşürülür (one-hot).
- Sayısallar (TotalVisits, Total Time Spent on Website, Page Views Per Visit): log1p, eksikler train medyanı ile doldurulur ve eksiklik göstergesi eklenir; train istatistikleriyle standardize edilir.
- Yes/No kolonları 0/1.
- Train'de tek değer alan sabit kolonlar çıkarıldı: Magazine, Receive More Updates About Our Courses, Update me on Supply Chain Content, Get updates on DM Content, I agree to pay the amount through cheque.
- Sızıntı (leakage) nedeniyle çıkarılan kolonlar:

| Kolon | Neden |
|---|---|
| Prospect ID, Lead Number | Kimlik |
| Tags | Satış ekibinin temas sonrası yazdığı durum etiketleri (ör. "Will revert after reading the email", "Closed by Horizzon") |
| Lead Quality | Satış temsilcisinin temas sonrası değerlendirmesi |
| Lead Profile | Kalifikasyon sonrası atanan profil |
| Asymmetrique Activity/Profile Index ve Score (4 kolon) | Temas sonrası aktiviteden hesaplanan skorlar |
| Last Activity, Last Notable Activity | Son aktivite dönüşüm adımının kendisi olabilir (ör. "SMS Sent", "Had a Phone Conversation") |

Sonuç: 66 girdi kolonu. Bölme: katmanlı %70 train (6467) / %30 validation (2773), seed = 7. Ön işleme istatistikleri yalnızca train satırlarından.

### Sonuçlar (validation, n = 2773, 1069 pozitif, taban oran %38,55)

| Model | Accuracy | Log loss | ROC AUC | PR AUC | Precision@top-10% | Lift@top-10% |
|---|---|---|---|---|---|---|
| NN (2 katman, saf NumPy, 8 gizli nöron) | 0.8154 | 0.4192 | 0.8790 | 0.8310 | 0.9603 | 2.49 |
| Logistic Regression (scikit-learn, C=1.0) | 0.7948 | 0.4632 | 0.8498 | 0.7944 | 0.9278 | 2.41 |

ROC AUC farkı (NN - LR) = +0,0292, bootstrap %95 güven aralığı [+0,0213, +0,0367]: bu veride NN anlamlı biçimde daha iyi. En önemli özellik iki modelde de "Total Time Spent on Website"; olası açıklama (doğrulanmadı), bu değişkenin dönüşümle ilişkisinin doğrusal olmaması ve kaynak (Lead Origin) ile etkileşmesi. Not: bu, inbound bir veride web üzerindeki davranışın güçlü bir sinyal olduğunu gösteriyor; sentetik outbound veride bu tür engagement verisi bilerek yok.

![Loss eğrileri (gerçek)](figures/real/loss_curves.png)

![ROC ve PR (gerçek)](figures/real/roc_pr_curves.png)

![Özellik önemi (gerçek)](figures/real/feature_importance.png)

Açıklanan varyans: PC1 %88,07, PC2 %9,08, toplam %97,15.

![Kontur (gerçek)](figures/real/landscape_contour.png)

![3D yüzey (gerçek)](figures/real/landscape_surface3d.png)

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

Eğitim: full-batch gradient descent, öğrenme oranı 0,5, 3000 adım; her adımda tüm parametre vektörü (snapshot) ve train/validation kaybı kaydedilir. Gizli nöron sayısı {4, 8, 16} ve L2 {1e-3, 1e-2, 3e-2}, LR için C {0.01, 0.1, 1, 10, 100, 1e4}, validation setine dokunmadan, train satırlarının içinden ayrılan %25'lik bir alt bölmede log loss ile seçildi. Seçilenler: sentetik h=16, L2=1e-3; gerçek h=8, L2=1e-3; LR iki veride de C=1.0.

### Gradyan kontrolü

Her parametre için merkezi sonlu fark, h = 1e-5, float64, 300 train satırı. Relatif hata = `||g_analitik - g_sayısal|| / (||g_analitik|| + ||g_sayısal||)`. Kontrol geçmezse `main.py` durur.

| Veri | Parametre | Relatif hata | Maks. mutlak fark | Sonuç |
|---|---|---|---|---|
| Sentetik | 273 | 6.200e-11 | 1.591e-11 | PASS |
| X Education | 545 | 1.138e-10 | 1.285e-11 | PASS |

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
python scripts/download_real_data.py   # isteğe bağlı: gerçek veri (data/real/, commit edilmez)
python main.py
```

`main.py` sentetik veriyi üretir ve tüm sentetik deneyi çalıştırır; `data/real/Leads.csv` varsa gerçek veri deneyini de çalıştırır, yoksa uyarı verip atlar. Çıktılar: `figures/`, `figures/real/`, `results.json`. Süre: birkaç dakika (CPU).

## Dosya yapısı

```
main.py                       tek komutla tüm akış
scripts/download_real_data.py X Education verisini indirir ve doğrular
src/benchmarks.py             okunan benchmark oranları ve kaynakları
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

- Sentetik veri benchmark ortalamalarına kalibre ama gerçek bir pipeline'ın dağılımını, eksik veriyi ve korelasyonları yansıtmaz. Departman, büyüklük, ilan, fonlama ve tech_fit etkileri kaynaksız varsayımdır.
- Benchmark'lar farklı tanımlar kullanır (lemlist: cevap / gönderilen mesaj; B2B Data Index: iyi hedeflenmiş listelerde 10 ile 90 yüzdelik aralığının medyanı; Instantly: kampanya düzeyi). Bunlar lead düzeyinde birebir olasılık değildir.
- Sentetik validation setinde yalnızca 130 pozitif var; PR AUC ve precision@10% bu yüzden oynak.
- Sentetik NN eğitim kaybı 3000 adımda hâlâ hafifçe düşüyor; daha uzun eğitim sonucu değiştirmeyecek gibi görünse de test edilmedi.
- X Education verisi inbound ve B2C/B2B karışık bir eğitim satış verisidir; B2B outbound performansı hakkında doğrudan bir şey söylemez. Sızıntı kolonları elle seçildi; gizli sızıntı ihtimali tamamen dışlanamaz.
- Loss landscape, 273 veya 545 boyutlu yüzeyin PCA düzlemindeki 2 boyutlu bir kesitidir.
- Ağın kendisi yalnızca NumPy ile yazıldı; karşılaştırma modeli ve metrikler için scikit-learn kullanıldı.
