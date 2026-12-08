# Relaxify ML

![Python](https://img.shields.io/badge/Python-3-3776AB.svg)
![Flask](https://img.shields.io/badge/Flask-API-black.svg)
![ML](https://img.shields.io/badge/ML-scikit--learn%20%2B%20XGBoost-orange.svg)

## Genel Bakış

Relaxify'ın makine öğrenmesi servisi — [`relaxify-backend`](https://github.com/mlhonbasi/relaxify-backend)'in
çağırdığı, iki ayrı modeli barındıran bir Flask API'si: kullanıcının içerik
kullanım geçmişine göre **içerik önerisi** ve geçmiş davranışına göre
**stres skoru tahmini**. Model eğitimi de bu serviste yaşar: backend
retrain'i `/train` uçlarına bir HTTP isteğiyle tetikler; veri çekme, eğitim
ve yeni modelin belleğe yüklenmesi burada yapılır.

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
- **`GET /health`** — servisin ve hangi modellerin yüklü olduğunun durumu.
  Model dosyaları henüz yoksa servis yine açılır; ilgili tahmin uç noktası
  eğitim yapılana kadar `503` döner.
- **`POST /train`** / **`POST /train-stress`** — ilgili hattı baştan sona
  çalıştırır (veri çek → hazırla → eğit), yeni modeli belleğe yükler ve
  değerlendirme metriklerini döner. Veri yetersizse `422`, başka bir eğitim
  sürüyorsa `409` döner; bu durumlarda eski model (varsa) yerinde kalır.
- **`POST /reload-model`** / **`POST /reload-stress-model`** — modelleri
  diskten yeniden yükler; retrain sonrası uygulamayı yeniden başlatmadan
  güncel modele geçmeyi sağlar.
- **İki bağımsız eğitim hattı** (`content_recommendation/`,
  `stress_prediction/`) — her biri kendi `pull_data.py` →
  `prepare_dataset.py` → `train_model.py` sırasını izler.

## Mimari

```
pull_data.py         → veritabanından ham veriyi çekip CSV'ye yazar
prepare_dataset.py   → özellik mühendisliği yapar, X/y CSV'lerini üretir
train_model.py       → modeli eğitir, .pkl olarak kaydeder, metrikleri döner
pipeline.py          → üç adımı sırayla çalıştırır (her model için bir fonksiyon)
app.py               → modelleri servis eder; /train uçları pipeline.py'yi çağırır
train.py             → aynı hattı komut satırından çalıştırır
```

- **`content_recommendation/`** — `XGBClassifier` ile, kullanıcının
  geçmişine göre en olası içeriği (ContentId) sınıflandırır.
- **`stress_prediction/`** — `XGBRegressor` ile bir sonraki stres skorunu
  regresyon olarak tahmin eder.
- **`app.py`** — her iki modeli de başlangıçta `joblib` ile belleğe yükler;
  `/predict` ve `/predict-stress` bu modelleri kullanır. `/train` uçları
  eğitimi süreç içinde çalıştırır (aynı anda tek eğitim, bir kilitle) ve
  ardından yeni modeli yükler.

Çekilen CSV'ler ve eğitilmiş modeller `artifacts/` altında tutulur
(`ARTIFACTS_DIR` ile değiştirilebilir; Docker'da bir volume'a bağlıdır).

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
├── app.py                          # Flask API — /predict, /predict-stress, /train, /reload-*, /health
├── pipeline.py                     # Eğitim hatları (pull → prepare → train)
├── train.py                        # Eğitimi komut satırından çalıştırma
├── settings.py                     # Ortak ayarlar: artifacts klasörü, DB bağlantısı
├── synthetic_data.py               # Davranış varsayımlarıyla sentetik kullanıcı verisi üretir
├── Dockerfile
├── requirements.txt
├── .env.example                    # Beklenen ortam değişkenleri (gerçek .env git'e dahil değil)
├── content_recommendation/
│   ├── pull_data.py                  # DB'den ham veri çeker
│   ├── prepare_dataset.py             # X_features.csv / y_labels.csv üretir
│   └── train_model.py                 # recommendation_model.pkl / label_encoder.pkl üretir
├── stress_prediction/
│   ├── pull_data.py
│   ├── prepare_dataset.py
│   └── train_model.py
└── artifacts/                      # Üretilen CSV ve modeller (git'e dahil değil)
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

API'yi başlat:

```sh
python app.py
```

Modeller henüz yoksa servis yine açılır. Eğitmek için ya çalışan servise
istek at (`curl -X POST localhost:5000/train` ve `/train-stress`), ya da
komut satırından çalıştır:

```sh
python train.py              # iki model
python train.py stress       # sadece biri
```

Docker ile çalıştırmak için `relaxify-backend` reposundaki
`docker-compose.yml`'a bakın; ML servisi orada diğer servislerle birlikte
(`FLASK_HOST=0.0.0.0`) ayağa kalkar.

Varsayılan olarak `http://localhost:5000` üzerinde ayağa kalkar —
`relaxify-backend`'in `StressPredictionService`/`RecommendationController`
tarafından beklenen adres budur.

## Sentetik veri

Gerçek kullanıcı verisi olmadan modelleri eğitip değerlendirebilmek için
`synthetic_data.py` veritabanına sentetik kullanıcılar ve geçmişlerini yazar
(stres testleri, içerik kullanımları, geri bildirimler, meditasyon adım ve
odak kaybı logları, favoriler, hedefler).

Veri rastgele değil, açıkça yazılmış davranış varsayımlarıyla üretilir:

- Her kullanıcının bir **personası** var (yoğun çalışan, öğrenci, sabah
  meditasyonu yapan, uykusuz, ara sıra kullanan): temel stres seviyesi,
  aktif olduğu saatler, kategori tercihleri ve içeriklerden gördüğü fayda
  buna göre değişir.
- Günlük stres gizli bir değişkendir: kişisel taban + hafta içi/sonu etkisi +
  dönemsel yoğunluk (örn. sınav haftası) + gürültü − düzenli kullanımın
  birikmiş faydası. PSS-10 skoru bunun gürültülü bir ölçümüdür.
- İçerik seçimi bağlama bağlıdır: stres yüksekken nefes ve meditasyon, gece
  uyku içerikleri, mesai saatinde odak içerikleri, hafta sonu oyunlar.
  Kişisel zevk ve %10 keşif davranışı gürültü olarak eklenir.

Varsayımlar dosyanın başında tablolar halinde durur. Aynı `--seed` aynı veriyi
üretir. Sentetik hesapların e-postaları `@synthetic.relaxify` ile biter
(şifre `Test1234!`) ve tek komutla silinebilir.

```sh
python synthetic_data.py                  # 200 kullanıcı, 56 gün
python synthetic_data.py --users 300 --days 84 --seed 7
python synthetic_data.py --delete         # sentetik veriyi sil
```

Docker'daki veritabanına yerelden yazmak için `.env`'de `DB_HOST=localhost`,
`DB_PORT=5433`, `DB_USER=relaxify` kullanın.

## Notlar

- `*.csv` ve `*.pkl` dosyaları bilerek git'e dahil edilmemiştir: veri
  çekimi gerçek kullanıcı verisi içerir, modeller ise `train.py` veya
  `/train` uçlarıyla yeniden üretilebilir.
- DB bağlantı bilgileri `.env` üzerinden okunur (`.env.example`'a bakınız);
  gerçek `.env` dosyası git'e dahil değildir.

