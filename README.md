# Relaxify AI

![Python](https://img.shields.io/badge/Python-3-3776AB.svg)
![Flask](https://img.shields.io/badge/Flask-API-black.svg)
![ML](https://img.shields.io/badge/ML-scikit--learn%20%2B%20XGBoost-orange.svg)

## Genel Bakış

Relaxify'ın makine öğrenmesi servisi — [`relaxify-backend`](https://github.com/mlhonbasi/relaxify-backend)'in
çağırdığı, iki ayrı modeli barındıran bir Flask API'si: kullanıcının içerik
kullanım geçmişine göre **içerik önerisi** ve geçmiş davranışına göre
**stres skoru tahmini**. Model eğitimi de bu repoda yaşar; backend, retrain
tetiklendiğinde bu repodaki script'leri doğrudan bir `python` process'i
olarak çalıştırır (bkz. `relaxify-backend`'in README'sindeki "AI/ML
Entegrasyonu" bölümü).

## İçindekiler

- [Özellikler](#özellikler)
- [Mimari](#mimari)
- [Teknoloji Yığını](#teknoloji-yığını)
- [Proje Yapısı](#proje-yapısı)
- [Gereksinimler](#gereksinimler)
- [Kurulum ve Çalıştırma](#kurulum-ve-çalıştırma)
- [Notlar](#notlar)

---

## Özellikler

- **`POST /predict`** — kategori, süre, saat/gün ve son stres skoruna göre
  bir içerik önerisi (`recommendedContentId`) döndürür.
- **`POST /predict-stress`** — benzer girdilerle (+ önceki stres skoru,
  günlük oturum sayısı, ortalama günlük stres) bir stres skoru tahmini
  döndürür.
- **`POST /reload-model`** / **`POST /reload-stress-model`** — modelleri
  diskten yeniden yükler; retrain sonrası uygulamayı yeniden başlatmadan
  güncel modele geçmeyi sağlar.
- **İki bağımsız eğitim hattı** (`content_recommendation/`,
  `stress_prediction/`) — her biri kendi `pull_data.py` →
  `prepare_dataset.py` → `train_model.py` sırasını izler.

## Mimari

```
pull_data.py        → veritabanından ham veriyi çekip CSV'ye yazar
prepare_dataset.py   → özellik mühendisliği yapar, X/y CSV'lerini üretir
train_model.py       → modeli eğitir, .pkl olarak kaydeder
app.py                → iki modeli de yükleyip Flask üzerinden servis eder
```

- **`content_recommendation/`** — `XGBClassifier` ile, kullanıcının
  geçmişine göre en olası içeriği (ContentId) sınıflandırır.
- **`stress_prediction/`** — `XGBRegressor` ile bir sonraki stres skorunu
  regresyon olarak tahmin eder.
- **`app.py`** — her iki modeli de başlangıçta `joblib` ile belleğe yükler;
  `/predict` ve `/predict-stress` bu modelleri kullanır, `/reload-*`
  uç noktaları retrain sonrası modelleri diskten tazeler.

Veri çekme script'leri veritabanına doğrudan `psycopg2` ile bağlanır;
üretilen CSV/`.pkl` dosyaları git'e dahil değildir (bkz. Notlar).

## Teknoloji Yığını

| Katman | Teknoloji |
|---|---|
| API | Flask |
| Model | scikit-learn (`LabelEncoder`), XGBoost (`XGBClassifier`, `XGBRegressor`) |
| Veri işleme | pandas, NumPy |
| Veritabanı erişimi | psycopg2 (PostgreSQL) |
| Konfigürasyon | python-dotenv (`.env`) |

## Proje Yapısı

```
relaxify-ml/
├── app.py                          # Flask API — /predict, /predict-stress, /reload-*
├── requirements.txt
├── .env.example                    # Beklenen ortam değişkenleri (gerçek .env git'e dahil değil)
├── content_recommendation/
│   ├── pull_data.py                  # DB'den ham veri çeker
│   ├── prepare_dataset.py             # X_features.csv / y_labels.csv üretir
│   └── train_model.py                 # recommendation_model.pkl / label_encoder.pkl üretir
└── stress_prediction/
    ├── pull_data.py
    ├── prepare_dataset.py
    └── train_model.py
```

## Gereksinimler

- **Python 3**
- Erişilebilir bir **PostgreSQL** instance'ı (veri çekmek için;
  [`relaxify-backend`](https://github.com/mlhonbasi/relaxify-backend) ile
  aynı veritabanı)

## Kurulum ve Çalıştırma

```sh
pip install -r requirements.txt
cp .env.example .env   # sonra .env içindeki DB bilgilerini gerçek değerlerle doldur
```

Modelleri ilk kez eğitmek için (her iki pipeline için de sırayla):

```sh
cd content_recommendation
python pull_data.py
python prepare_dataset.py
python train_model.py
cd ../stress_prediction
python pull_data.py
python prepare_dataset.py
python train_model.py
```

Ardından API'yi başlat:

```sh
cd ..
python app.py
```

Varsayılan olarak `http://localhost:5000` üzerinde ayağa kalkar —
`relaxify-backend`'in `StressPredictionService`/`RecommendationController`
tarafından beklenen adres budur.

## Notlar

- `*.csv` ve `*.pkl` dosyaları bilerek git'e dahil edilmemiştir: veri
  çekimi gerçek kullanıcı verisi içerir, modeller ise `train_model.py` ile
  yeniden üretilebilir. Reponun kendi kopyanda çalışması için yukarıdaki
  eğitim adımlarını bir kez çalıştırman gerekir.
- DB bağlantı bilgileri `.env` üzerinden okunur (`.env.example`'a bakınız);
  gerçek `.env` dosyası git'e dahil değildir.

