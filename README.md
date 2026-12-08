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

- **`POST /predict`** — `{"userId": "..."}` alır; kullanıcının şu an en
  olası açacağı aktif içerikleri olasılıklarıyla, sıralı döner.
- **`POST /predict-stress`** — `{"userId": "..."}` alır; kullanıcı şimdi test
  çözse beklenen PSS-10 skorunu (0–40) döner. Hiç testi yoksa `422`.
- **`GET /metrics`** — son eğitimlerin metrikleri, baseline'larla birlikte.
- **`GET /health`** — servisin ve hangi modellerin yüklü olduğunun durumu.
  Model dosyaları henüz yoksa servis yine açılır; ilgili tahmin uç noktası
  eğitim yapılana kadar `503` döner.
- **`POST /train`** / **`POST /train-stress`** — ilgili hattı baştan sona
  çalıştırır (veriyi oku → özellikleri çıkar → eğit ve değerlendir), yeni modeli belleğe yükler ve
  değerlendirme metriklerini döner. Veri yetersizse `422`, başka bir eğitim
  sürüyorsa `409` döner; bu durumlarda eski model (varsa) yerinde kalır.
- **`POST /reload-model`** / **`POST /reload-stress-model`** — modelleri
  diskten yeniden yükler; retrain sonrası uygulamayı yeniden başlatmadan
  güncel modele geçmeyi sağlar.

## Mimari

```
data.py        → veritabanından okur, zamanları yerel saate, kategorileri sabit kodlara çevirir
features.py    → özellikler; eğitimde ve tahminde AYNI fonksiyonlar kullanılır
evaluation.py  → zamana göre bölme, top-k ve regresyon metrikleri
content_recommendation/model.py, stress_prediction/model.py → eğitim, değerlendirme, tahmin
pipeline.py    → oku → özellik çıkar → eğit/değerlendir → kaydet
app.py         → modelleri servis eder; /train uçları pipeline.py'yi çağırır
train.py       → aynı hattı komut satırından çalıştırır
```

### Tasarım kararları

- **Özellikler tek yerde hesaplanır.** Backend sadece kullanıcı kimliğini
  gönderir; servis kullanıcının geçmişini veritabanından okuyup özellikleri
  eğitimdeki kodla üretir. İlk sürümde tahmin girdileri backend'de (C#)
  ayrıca hesaplanıyordu ve kategori kodları, haftanın günü, saat dilimi iki
  tarafta farklıydı (training-serving skew).
- **Sızıntı yok.** Her özellik, hesaplandığı andan önceki veriden üretilir.
  İlk sürümde öneri modeli önerilecek içeriğin kendi kategorisini ve oturum
  bitince bilinen süreyi; stres modeli de hedef skoru içeren günlük
  ortalamayı girdi olarak görüyordu.
- **Zamana göre bölme.** Model eski kayıtlarla eğitilip en yeni %20'lik
  dönemde test edilir; gerçekte de geçmişten öğrenip geleceği tahmin eder.
- **Baseline kıyası.** Her eğitim, modelin sonucunu basit yöntemlerle yan
  yana raporlar; model bunları geçmiyorsa karmaşıklığa değmez.

### Modeller

- **İçerik önerisi (aday sıralama, `XGBClassifier`)** — her kullanım anı bir
  olay; olayda katalogdaki her içerik bir aday satırıdır (açılan = 1). Özellikler:
  bağlam (yerel saat, gün, son stres skoru, bugünkü oturum sayısı) ve
  kullanıcının o içerikle/kategorisiyle geçmişi (kullanım payı, aynı gün
  dilimindeki payı, son kullanımdan bu yana geçen süre, rahatladım oranı).
  Geçmişi olmayan kullanıcıya bağlamla öneri yapılır (cold start).
  Metrik: top-1/top-3. Baseline: en popüler içerik, kullanıcının en çok açtığı içerik.
- **Stres tahmini (`XGBRegressor`)** — hedef her zaman bir sonraki testin
  skorudur. Özellikler: önceki skorlar ve kullanıcı ortalaması, önceki testten
  bu yana geçen süre, aradaki kullanım (oturum, kategori bazında dakika,
  geri bildirim, meditasyonda odak kaybı), son 7 günün kullanımı, gün/saat.
  Metrik: MAE, RMSE, R². Baseline: önceki skor, kullanıcı ortalaması.

### Sonuçlar (sentetik veri, 200 kullanıcı, 8 hafta, zamana göre bölme)

| Model | Baseline | Model |
|---|---|---|
| Öneri (27 içerik) top-1 / top-3 | en popüler: 0.10 / 0.24 · kullanıcının en çok açtığı: 0.37 / 0.55 | **0.47 / 0.60** |
| Stres MAE / R² | önceki skor: 3.99 / 0.45 · kullanıcı ortalaması: 3.43 / 0.61 | **2.98 / 0.70** |

Sentetik veride kusursuz bir modelin (gerçek seçim olasılıklarını bilen)
ulaşabileceği top-1 ~0.49'dur; öneri modeli bu tavana yakındır.

Her eğitim `artifacts/<model>/` altına `model.pkl`, `metrics.json`,
`metrics_history.jsonl` (tüm eğitimlerin kaydı) ve incelemek için
`dataset.csv` yazar (`ARTIFACTS_DIR` ile değiştirilebilir; Docker'da bir
volume'a bağlıdır). Paket sürümleri `requirements.txt`'te sabitlidir;
farklı sürümler farklı sonuç ve hata üretebiliyordu.

## Teknoloji Yığını

| Katman | Teknoloji |
|---|---|
| API | Flask |
| Model | XGBoost (`XGBClassifier`, `XGBRegressor`), scikit-learn (metrikler) |
| Veri işleme | pandas, NumPy |
| Veritabanı erişimi | psycopg2 (PostgreSQL) |
| Konfigürasyon | python-dotenv (`.env`) |

## Proje Yapısı

```
relaxify-ml/
├── app.py                          # Flask API — /predict, /predict-stress, /train, /reload-*, /health
├── data.py                         # Veritabanından okuma, saat dilimi, kategori kodları
├── features.py                     # Özellikler (eğitim ve tahmin ortak)
├── evaluation.py                   # Zamana göre bölme ve metrikler
├── pipeline.py                     # Eğitim hatları (oku → özellik → eğit → kaydet)
├── train.py                        # Eğitimi komut satırından çalıştırma
├── settings.py                     # Ortak ayarlar: artifacts klasörü, DB bağlantısı
├── synthetic_data.py               # Davranış varsayımlarıyla sentetik kullanıcı verisi üretir
├── Dockerfile
├── requirements.txt
├── .env.example                    # Beklenen ortam değişkenleri (gerçek .env git'e dahil değil)
├── content_recommendation/model.py # Öneri modeli: eğitim, değerlendirme, tahmin
├── stress_prediction/model.py      # Stres modeli: eğitim, değerlendirme, tahmin
└── artifacts/                      # Modeller, metrikler, veri setleri (git'e dahil değil)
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
  Kişisel zevk ve %5 keşif davranışı gürültü olarak eklenir.
- İnsanların rutinleri vardır: her kullanıcının günün her dilimi (sabah,
  gündüz, akşam, gece) için bir alışkanlık içeriği olur ve personasına göre
  değişen bir olasılıkla o dilimde onu açar. (İlk sürümde rutin yoktu; veri o
  kadar rastgeleydi ki gerçek olasılıkları bilen kusursuz bir model bile
  top-1'de ancak 0.18'e ulaşabiliyordu.)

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

