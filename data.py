"""Ham veriyi veritabanından okur ve modellerin kullanacağı ortak biçime getirir.

Eğitim (tüm kullanıcılar) ve tahmin (tek kullanıcı) aynı fonksiyonu kullanır; böylece
iki tarafta da kolon adları, kategori kodları ve saat dilimi aynıdır.
"""
import os
from dataclasses import dataclass

import pandas as pd

from settings import db_connect

# Davranışlar kullanıcının yerel saatine göre anlamlı (gece, mesai saati vb.).
# Veritabanındaki zamanlar UTC; özellikler bu saat dilimine çevrilerek hesaplanır.
LOCAL_TZ = os.environ.get("LOCAL_TZ", "Europe/Istanbul")

# Backend'deki ContentCategory enum'u ile aynı sıra (Domain/Enums/ContentCategory.cs).
# Kodlama açıkça yazılır; alfabetik sıraya (pandas cat.codes) bırakılmaz.
CATEGORIES = ["Breathing", "Music", "Meditation", "Game"]
CATEGORY_CODE = {name: code for code, name in enumerate(CATEGORIES)}

FEEDBACK_RELAXED, FEEDBACK_NEUTRAL, FEEDBACK_STRESSED = 0, 1, 2

# (sorgu, kullanıcı kolonu): tek kullanıcı için okurken WHERE'e eklenir.
_QUERIES = {
    "logs": ('SELECT l."UserId", l."ContentId", c."Category", l."DurationInSeconds", l."CreatedAt" '
             'FROM "UserContentLogs" l JOIN "Contents" c ON c."Id" = l."ContentId"', 'l."UserId"'),
    "tests": ('SELECT "UserId", "Score", "CreatedAt" FROM "StressTestResults"', '"UserId"'),
    "feedback": ('SELECT "UserId", "ContentId", "Feedback", "CreatedAt" FROM "ContentFeedbackLogs"', '"UserId"'),
    "focus": ('SELECT "UserId", "FocusLossRate", "CreatedAt" FROM "MeditationFocusLossLogs"', '"UserId"'),
}

_COLUMNS = {
    "logs": ["user_id", "content_id", "category", "duration", "ts"],
    "tests": ["user_id", "score", "ts"],
    "feedback": ["user_id", "content_id", "feedback", "ts"],
    "focus": ["user_id", "focus_loss_rate", "ts"],
}


@dataclass
class Snapshot:
    """Belirli bir anda veritabanından okunan veri. Tüm tablolar zamana göre sıralıdır."""
    logs: pd.DataFrame
    tests: pd.DataFrame
    feedback: pd.DataFrame
    focus: pd.DataFrame
    contents: pd.DataFrame

    @property
    def active_content_ids(self) -> set:
        return set(self.contents.loc[self.contents["is_active"], "content_id"])


def _read(cur, sql: str, params=None) -> list:
    cur.execute(sql, params)
    return cur.fetchall()


def _frame(name: str, rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=_COLUMNS[name])
    df["user_id"] = df["user_id"].astype(str)
    if "content_id" in df:
        df["content_id"] = df["content_id"].astype(str)
    # Mikrosaniyeli/mikrosaniyesiz karışık değerler gelebilir; datetime nesnesi olarak
    # okunduğu için metin ayrıştırma yok, sadece saat dilimi dönüşümü yapılır.
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_convert(LOCAL_TZ)
    if name == "logs":
        df["category"] = df["category"].map(CATEGORY_CODE).astype("Int64")
        df = df.dropna(subset=["category"])
        df["category"] = df["category"].astype(int)
    return df.sort_values("ts", kind="stable").reset_index(drop=True)


def load_snapshot(user_id: str | None = None) -> Snapshot:
    """Tüm kullanıcıların (eğitim) ya da tek kullanıcının (tahmin) verisini okur."""
    conn = db_connect()
    try:
        with conn.cursor() as cur:
            frames = {}
            for name, (sql, user_col) in _QUERIES.items():
                if user_id is None:
                    rows = _read(cur, sql)
                else:
                    rows = _read(cur, f"{sql} WHERE {user_col} = %s", (user_id,))
                frames[name] = _frame(name, rows)
            contents = pd.DataFrame(
                _read(cur, 'SELECT "Id", "Title", "Category", "IsActive" FROM "Contents"'),
                columns=["content_id", "title", "category", "is_active"],
            )
    finally:
        conn.close()
    contents["content_id"] = contents["content_id"].astype(str)
    contents["is_active"] = contents["is_active"].astype(bool)
    return Snapshot(contents=contents, **frames)


def now_local() -> pd.Timestamp:
    return pd.Timestamp.now(tz=LOCAL_TZ)
