# nn-from-scratch: B2B lead scoring için saf NumPy sinir ağı

[English version: README.en.md](README.en.md)

> **UYARI: Bu projedeki tüm veriler SENTETİKTİR.** Gerçek bir şirkete, kişiye ya da CRM kaydına ait değildir. Veri, `src/data.py` içinde bilinen ağırlıklar, gürültü ve sabit bir seed ile üretilir. Amaç yöntemi göstermektir, gerçek bir dönüşüm oranını tahmin etmek değildir.

## Amaç (GTM / RevOps bağlamı)

B2B satış ekipleri her hafta yüzlerce lead ile karşılaşır ve hangisine önce dönüleceğine karar vermek zorundadır. Lead scoring, firmografik ve teknografik sinyallerden bir "cevap verme / kazanılma" olasılığı üretip listeyi sıralamaktır. Bu proje:

- 2 katmanlı bir sinir ağını kütüphane kullanmadan, yalnızca NumPy ile yazar ve geri yayılımı (backprop) elle türetir.
- Gradyanları sayısal olarak doğrular (gradient check).
- Eğitim yolunu PCA ile 2 boyuta indirip loss yüzeyini (loss landscape) çizer.
- Sonucu scikit-learn logistic regression ile karşılaştırır ve modelin bulduğu etkileri veri üretimindeki GERÇEK ağırlıklarla yan yana koyar.

Engagement verisi (e-posta açma/tıklama, web ziyareti) bilerek kullanılmadı: özellikler yalnızca outbound öncesi elde edilebilecek firmografik, teknografik ve kanal bilgileridir.

## Veri ve üretim kuralları

`data/synthetic_leads.csv`, 1000 satır, seed = 42.

| Kolon | Üretim |
|---|---|
| employees | 10^N(2.3, 0.6), [10, ~20000] aralığına kırpılır |
| industry | Manufacturing 0.20, SaaS 0.30, FinTech 0.15, E-commerce 0.20, Healthcare 0.15 |
| seniority | Manager 0.55, VP 0.30, C-level 0.15 |
| department | Finance 0.15, Sales 0.30, Marketing 0.25, RevOps 0.10, IT 0.20 |
| job_posts_90d | Poisson(exp(0.6 * (log10(employees) - 2.3) + 1.0)), son 90 günde açık ilan sayısı |
| recent_funding | Bernoulli(0.20), yeni fonlama |
| tech_fit | Beta(2, 2), 0 ile 1 arası teknoloji stack uyumu |
| channel | Outbound Email 0.45, LinkedIn 0.30, Referral 0.10, Event 0.15 |
| converted | Hedef: cevap verdi / kazanıldı (0/1) |

Hedef aşağıdaki logit ile üretilir (e = log10(employees) - 2.3, senior = 1 eğer VP veya C-level):

```
z = -2.7
    + 0.35 * e - 0.60 * e^2                                 # mid-market tatlı noktası (doğrusal değil)
    + 0.08 * job_posts_90d + 0.80 * 1[job_posts_90d >= 6]   # işe alım patlaması eşiği
    + 0.70 * recent_funding
    + 1.20 * (tech_fit - 0.5)
    + 1.50 * (tech_fit - 0.5) * senior                      # etkileşim: kıdemli kişi x teknoloji uyumu
    + industry:   Manufacturing 0, SaaS 0.9, FinTech 0.7, E-commerce 0.4, Healthcare 0.1
    + seniority:  Manager 0, VP 0.8, C-level 0.6
    + department: Finance 0, Sales 0.6, Marketing 0.3, RevOps 0.9, IT -0.2
    + channel:    Outbound Email 0, LinkedIn 0.3, Referral 1.0, Event 0.5
    + N(0, 0.6)                                             # logit gürültüsü
p = sigmoid(z),  converted ~ Bernoulli(p)
```

Pozitif oran: %29.5. Bernoulli örnekleme ve gürültü nedeniyle hiçbir model %100 başarıya ulaşamaz.

Ön işleme: kategorikler one-hot (ilk seviye referans olarak düşürülür), sayısallar (log10 employees, job_posts_90d, tech_fit) yalnızca train istatistikleriyle standardize edilir. Bölme: katmanlı %70 train (699) / %30 validation (301), seed = 7. Toplam 17 girdi kolonu.

## Mimari

Tam olarak 2 katman: `X (17) -> tanh gizli katman (8) -> sigmoid çıkış (1)`, toplam 153 parametre.

Kayıp: binary cross entropy + L2 (lambda = 0.01, yalnızca ağırlıklar):

```
L = -(1/n) * sum[ y log p + (1-y) log(1-p) ] + (lambda/2) * (||W1||^2 + ||W2||^2)
```

### Backprop denklemleri

```
Z1 = X W1 + b1,   H = tanh(Z1),   Z2 = H W2 + b2,   P = sigmoid(Z2)

dZ2 = (P - y) / n                  # sigmoid + BCE birlikte sadeleşir
dW2 = H^T dZ2 + lambda W2,   db2 = sum(dZ2)
dH  = dZ2 W2^T
dZ1 = dH * (1 - H^2)               # tanh'(z) = 1 - tanh(z)^2
dW1 = X^T dZ1 + lambda W1,   db1 = sum(dZ1)
```

Kod: `src/nn.py`. Parametreler `flatten` / `unflatten` ile tek vektöre çevrilir; bu hem gradyan kontrolü hem de loss landscape için gerekir.

## Gradyan kontrolü

`src/gradcheck.py`, her parametre için merkezi sonlu fark kullanır: `(L(theta + h) - L(theta - h)) / 2h`, h = 1e-5, float64, 200 train satırı üzerinde.

Relatif hata = `||g_analitik - g_sayısal|| / (||g_analitik|| + ||g_sayısal||)`

| Parametre sayısı | Relatif hata | Maks. mutlak fark | Sonuç |
|---|---|---|---|
| 153 | 1.074e-10 | 1.609e-11 | PASS (< 1e-6) |

## Eğitim

Full-batch gradient descent, öğrenme oranı 0.3, 1500 adım. Her adımda tüm parametre vektörü (snapshot) ve train/validation kaybı kaydedilir (1501 x 153 matris). Gizli katman boyutu (4 / 8) ve L2 (1e-3 ile 3e-2 arası), validation setine dokunmadan, train setinin içinden ayrılan bir alt bölmede küçük bir tarama ile seçildi.

![Loss eğrileri](figures/loss_curves.png)

Not: NN eğrisi BCE + L2 içerir, LR çizgileri saf log loss'tur.

## Sonuçlar (validation, n = 301, pozitif oran %29.6)

| Model | Accuracy | Log loss | ROC AUC | Precision@top-10% |
|---|---|---|---|---|
| NN (2 katman, saf NumPy) | 0.7608 | 0.5280 | 0.7358 | 0.7333 |
| Logistic Regression (scikit-learn) | 0.7674 | 0.5284 | 0.7338 | 0.7333 |

Precision@top-10%: model skoruna göre en üst %10'luk dilimdeki (30 lead) gerçek pozitif oranı. Rastgele sıralamada beklenen değer yaklaşık 0.30; iki model de bunu yaklaşık 2.5 katına çıkarıyor. Satış ekibi için anlamlı soru şu: "İlk 30 lead'e dönersek kaç tanesi olumlu döner?"

Yorum: Veride doğrusal olmayan terimler (e^2, işe alım eşiği, kıdem x tech_fit) olsa da 1000 satırlık veri ve logit gürültüsü ile NN, LR'ye karşı anlamlı bir üstünlük kurmuyor; farklar validation setinin istatistiksel hatası içinde. Küçük B2B veri setlerinde basit bir modelin çoğu zaman yeterli olduğunu gösteren dürüst bir sonuç. Tüm sayılar `python main.py` çıktısından ve `results.json` dosyasından alınmıştır.

![ROC](figures/roc_curves.png)

## Loss landscape

Yöntem (`src/landscape.py`):

1. Eğitim yolundaki her snapshot'tan final parametre çıkarılır: `D = theta_t - theta_final`.
2. `D` üzerinde NumPy SVD ile PCA yapılır, ilk 2 sağ tekil vektör yön olarak alınır.
3. `theta_final + a * d1 + b * d2` düzleminde 61 x 61 grid üzerinde train kaybı hesaplanır.
4. GD yolu bu düzleme izdüşürülüp kontur ve 3D yüzey üzerine çizilir.

Açıklanan varyans: PC1 = %92.56, PC2 = %6.00, toplam = %98.56. GD yolu neredeyse tamamen bu 2 boyutlu düzlemde ilerliyor.

![Kontur + GD yolu](figures/landscape_contour.png)

![3D yüzey + GD yolu](figures/landscape_surface3d.png)

## Özellik etkileri: model ne buldu, gerçek ne?

Sol panel: veri üretimindeki GERÇEK doğrusal ağırlıklar ile LR katsayıları (sayısallar 1 standart sapma başına ölçeklenmiş, one-hot'lar referans seviyeye göre). Doğrusal olmayan terimler (e^2, eşik, etkileşim) bu panelde yok. Sağ panel: NN ve LR için permutation importance (bir özelliğin tüm kolonları birlikte karıştırıldığında validation AUC'deki düşüş, 20 tekrar).

![Özellik etkileri](figures/feature_effects.png)

Gözlemler: tech_fit, job_posts_90d, department ve seniority iki modelde de en etkili gruplar; bu üretim kurallarıyla uyumlu. LR, RevOps, VP, Marketing ve Referral gibi etkileri gerçek değere yakın buluyor. Buna karşılık 699 satırlık train setinde Sales etkisini abartıyor (1.13 / gerçek 0.6), FinTech ve Event için ise işareti bile ters buluyor. ICP yorumu için pratik ders: küçük örneklemde tek tek katsayılara değil, grupların toplam etkisine bakmak daha güvenilir.

## Nasıl çalıştırılır

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

`main.py` sırasıyla: veriyi üretir ve `data/` altına yazar, gradyan kontrolünü çalıştırır (geçmezse durur), NN'i eğitir, LR'yi eğitir, metrikleri yazar, loss landscape'i hesaplar, `figures/` altına 5 PNG ve `results.json` yazar. Süre: birkaç saniye.

## Dosya yapısı

```
main.py              tek komutla tüm akış
src/data.py          sentetik veri üreteci, gerçek ağırlıklar, one-hot
src/nn.py            2 katmanlı MLP, forward/backward, flatten/unflatten, full-batch GD
src/gradcheck.py     merkezi sonlu fark gradyan kontrolü
src/landscape.py     PCA (SVD) yönleri ve loss grid
src/metrics.py       accuracy, log loss, ROC AUC, precision@top-10%, permutation importance
data/synthetic_leads.csv
figures/*.png
results.json         son çalıştırmanın tüm sayıları
```

## Sınırlamalar

- Veri sentetik; gerçek bir pipeline'ın dağılımını, eksik veriyi ve etiket gecikmesini yansıtmaz.
- Validation seti 301 satır; bu boyutta metrik farkları istatistiksel olarak anlamlı değil. Cross-validation veya bootstrap güven aralığı eklenmedi.
- Loss landscape yalnızca eğitim yolunun PCA düzlemindeki 2 boyutlu bir kesittir; 153 boyutlu yüzeyin tamamını temsil etmez.
- Precision@top-10% 30 lead üzerinden hesaplanır; tek bir lead 3.3 puan fark yaratır.
- Logistic regression yalnızca doğrusal terimleri yakalar; etkileşimler ve eşikler LR tarafından modellenmez.
- Ağın kendisi yalnızca NumPy ile yazıldı; karşılaştırma modeli ve metrikler için scikit-learn kullanıldı.
