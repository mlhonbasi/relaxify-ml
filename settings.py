"""Eğitim hattının ortak ayarları: dosya yolları ve veritabanı bağlantısı."""
import os

import psycopg2
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Yerelde repo kökündeki .env okunur; Docker'da değişkenler doğrudan ortamdan gelir
# (load_dotenv mevcut ortam değişkenlerini ezmez).
load_dotenv(os.path.join(BASE_DIR, ".env"))

# Çekilen veri (CSV) ve eğitilmiş modeller (PKL) burada tutulur. Docker'da bir volume'a
# bağlanır, böylece container yeniden oluşturulunca modeller kaybolmaz.
ARTIFACTS_DIR = os.environ.get("ARTIFACTS_DIR", os.path.join(BASE_DIR, "artifacts"))


def artifact_dir(name: str) -> str:
    """Bir eğitim hattının (örn. 'recommendation', 'stress') çalışma klasörü."""
    path = os.path.join(ARTIFACTS_DIR, name)
    os.makedirs(path, exist_ok=True)
    return path


def db_connect():
    return psycopg2.connect(
        host=os.environ["DB_HOST"],
        database=os.environ["DB_NAME"],
        user=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
        port=os.environ.get("DB_PORT", 5432),
    )


class InsufficientDataError(Exception):
    """Model eğitmek için yeterli veri yok (ör. hiç kullanım kaydı ya da stres testi yok)."""
