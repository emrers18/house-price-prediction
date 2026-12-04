# Ev Fiyatı Tahmini (House Price Prediction)

Kaggle'ın [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) yarışması üzerinde, doğrusal regresyonla ev satış fiyatı tahmini. Veri, ABD'nin Iowa eyaletindeki Ames şehrinde satılan evlere ait.

Amaç karmaşık bir model kurmak değil; tek değişkenli basit bir modelden başlayıp her adımın hataya etkisini ölçerek ilerlemek. Tüm çalışma [house-price-prediction.ipynb](house-price-prediction.ipynb) dosyasında.

## Sonuç özeti

Hata ölçütü **log(SalePrice) üzerinden RMSE** (yarışmanın ölçütüyle aynı); düşük olan daha iyi.

| Adım | Model | Değerlendirme | RMSE (log) |
|---|---|---|---|
| 1 | Yalnızca `GrLivArea` | Tek bölme (%80/%20) | 0.2929 |
| 2 | 6 değişken | Tek bölme (%80/%20) | 0.1597 |
| 3 | 6 değişken | 5 katlı çapraz doğrulama | 0.1667 ± 0.0265 |
| 4 | + aykırı değerler eğitimden çıkarıldı | 5 katlı çapraz doğrulama | 0.1620 |
| 5 | + alan değişkenlerine log dönüşümü | 5 katlı çapraz doğrulama | **0.1573** |

1–2. adımlar ile 3–5. adımlar farklı yöntemlerle ölçüldüğü için doğrudan karşılaştırılmamalı.

## Veri

| Dosya | İçerik |
|---|---|
| `train.csv` | 1460 ev, 81 sütun (hedef: `SalePrice`) |
| `test.csv` | 1459 ev, `SalePrice` yok |
| `data_description.txt` | Sütun açıklamaları |
| `sample_submission.csv` | Örnek gönderim formatı |

Veri dosyaları yarışma kuralları gereği **bu depoda yer almıyor**. [Yarışmanın veri sayfasından](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) indirebilirsiniz (Kaggle hesabı ve yarışma kurallarının kabulü gerekir).

## Yaklaşım

### 1. Hedef değişken

Satış fiyatları 34.900 ile 755.000 dolar arasında (medyan 163.000, ortalama 180.921) ve dağılım sağa çarpık. Bu yüzden model `log(SalePrice)` tahmin ediyor. Böylece pahalı evlerdeki büyük mutlak hatalar sonuca hâkim olmuyor; hata kabaca oransal olarak ölçülüyor.

| Ham fiyat | Logaritması |
|---|---|
| ![SalePrice dağılımı](images/saleprice_dagilimi.png) | ![log(SalePrice) dağılımı](images/log_saleprice_dagilimi.png) |

### 2. Başlangıç modeli

Yalnızca yaşam alanı (`GrLivArea`) kullanan doğrusal regresyon: RMSE **0.2929**.

### 3. Değişken ekleme

| Değişken | Anlamı |
|---|---|
| `GrLivArea` | Zemin üstü yaşam alanı (ft²) |
| `OverallQual` | Genel malzeme ve işçilik kalitesi (1–10) |
| `TotalBsmtSF` | Toplam bodrum alanı (ft²) |
| `GarageCars` | Garajın araç kapasitesi |
| `YearBuilt` | Yapım yılı |
| `Neighborhood` | Mahalle (one-hot kodlanmış) |

Aynı bölme üzerinde RMSE **0.1597**'ye düştü.

### 4. Doğrulama

Tek bir eğitim/test bölmesinin skoru, seçilen `random_state` değerine çok bağlı:

| `random_state` | 0 | 1 | 2 | 3 | 42 |
|---|---|---|---|---|---|
| RMSE | 0.1946 | 0.1555 | 0.1532 | 0.1886 | 0.1597 |

Bu nedenle sonraki karşılaştırmalar 5 katlı çapraz doğrulamayla yapıldı (`KFold(n_splits=5, shuffle=True, random_state=42)`).

### 5. Hata analizi ve aykırı değerler

En büyük iki hata, 4000 ft²'den büyük olup çok ucuza satılmış iki eve ait (Id 524 ve 1299). İkisinde de `SaleCondition = Partial`, yani satış sırasında ev henüz tamamlanmamış.

![GrLivArea ve SalePrice ilişkisi](images/grlivarea_saleprice.png)

`GrLivArea > 4000` ve `SalePrice < 300000` koşulunu sağlayan evler **yalnızca eğitim katlarından** çıkarıldı. Doğrulama katlarında kaldıkları için skor olduğundan iyi görünmüyor. Ortalama RMSE: **0.1620**.

### 6. Log dönüşümü

Test setindeki 2550 numaralı ev (5095 ft², kalite 10) için model yaklaşık **1.300.000 dolar** tahmin etti; bu, eğitim setindeki en yüksek fiyatın (755.000) çok üstünde. Hedef logaritmik, alan değişkenleri doğrusal olduğunda büyük alanlar tahmini üstel olarak büyütüyor.

`GrLivArea` ve `TotalBsmtSF` değişkenlerine `log1p` uygulandığında:

- aynı evin tahmini yaklaşık **499.000 dolara** indi,
- çapraz doğrulama RMSE'si **0.1573** oldu.

### Katsayılardan gözlemler

3. adımdaki modelde (diğer değişkenler sabitken):

- `OverallQual` değerindeki 1 puanlık artış, fiyatta yaklaşık %9 artışla ilişkili.
- Garajdaki her ek araç kapasitesi yaklaşık %8,5 artışla ilişkili.
- Mahalle etkisi belirgin. Katsayılar referans mahalleye (`Blmngtn`) göre okunmalı.

Bunlar ilişkidir, nedensellik göstermez.

## Kurulum ve çalıştırma

Python 3.10+ gerekir.

```bash
git clone https://github.com/<kullanici-adi>/house-price-prediction.git
cd house-price-prediction

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Kaggle'dan indirdiğiniz `train.csv` ve `test.csv` dosyalarını proje klasörüne koyup notebook'u açın:

```bash
jupyter notebook house-price-prediction.ipynb
```

Hücreleri sırayla çalıştırın. Notebook Kaggle üzerinde de değişiklik yapmadan çalışacak şekilde yazıldı (veriyi `/kaggle/input` altında arar, bulamazsa proje klasörünü kullanır).

### Çıktılar

| Dosya | Model |
|---|---|
| `submission.csv` | Log dönüşümü olmayan model |
| `submission_log.csv` | Log dönüşümlü model (önerilen) |

## Proje yapısı

```
house-price-prediction/
├── house-price-prediction.ipynb   # Analiz ve modelleme
├── images/                        # README grafikleri
├── requirements.txt
├── .gitignore
└── README.md
```

## Sınırlamalar ve olası iyileştirmeler

- 79 açıklayıcı değişkenin yalnızca 6'sı kullanılıyor.
- Düzenlileştirmeli modeller (Ridge, Lasso) ve ağaç tabanlı modeller (Random Forest, Gradient Boosting) denenmedi.
- Test setindeki eksik değerler basitçe eğitim medyanıyla dolduruluyor.
- Aykırı değer eşiği ve log dönüşümü kararı hata incelemesine bakılarak verildi; bu yüzden çapraz doğrulama skoru bir miktar iyimser olabilir.
- Ön işleme adımları bir `scikit-learn` `Pipeline` yapısına taşınabilir.

## Kullanılan araçlar

Python, pandas, NumPy, scikit-learn, Matplotlib, Jupyter
