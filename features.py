"""Modellerin özellikleri: eğitimde ve tahminde AYNI fonksiyonlar kullanılır.

Önceki sürümde eğitim özellikleri Python'da, tahmin girdileri ise backend'de (C#) ayrı
ayrı hesaplanıyordu; kategori kodları, haftanın günü ve saat dilimi iki tarafta farklı
olduğu için model tahmin anında eğitimde görmediği türde girdi alıyordu
(training-serving skew). Artık backend sadece kullanıcı kimliğini gönderir, özellikler
burada tek bir yerde hesaplanır.

Her özellik, hesaplandığı andan (ts) ÖNCEKİ veriden üretilir. Böylece eğitimde de
modelin, tahmin anında bilinmeyen bir bilgiyi görmesi (veri sızıntısı) engellenir.
"""
import numpy as np
import pandas as pd

from data import CATEGORIES, CATEGORY_CODE, FEEDBACK_RELAXED, FEEDBACK_STRESSED, Snapshot

NAN = float("nan")


def _ns(series: pd.Series) -> np.ndarray:
    """Zaman damgalarını (UTC, nanosaniye) sayıya çevirir; arama için."""
    utc = series.dt.tz_convert("UTC").dt.tz_localize(None).dt.as_unit("ns")
    return utc.to_numpy().view("int64")


class UserHistory:
    """Bir kullanıcının zamana göre sıralı geçmişi; verilen andan önceki kısmı hızlıca verir."""

    def __init__(self, logs: pd.DataFrame, tests: pd.DataFrame, feedback: pd.DataFrame, focus: pd.DataFrame):
        self.frames = {"logs": logs, "tests": tests, "feedback": feedback, "focus": focus}
        self.times = {name: _ns(df["ts"]) for name, df in self.frames.items()}
        self.log_dates = logs["ts"].dt.date.to_numpy()

    def _index(self, name: str, ts: pd.Timestamp) -> int:
        return int(np.searchsorted(self.times[name], ts.value, side="left"))

    def before(self, name: str, ts: pd.Timestamp) -> pd.DataFrame:
        """ts anından kesinlikle önceki kayıtlar."""
        return self.frames[name].iloc[: self._index(name, ts)]

    def between(self, name: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """[start, end) aralığındaki kayıtlar."""
        return self.frames[name].iloc[self._index(name, start): self._index(name, end)]


def build_histories(snapshot: Snapshot) -> dict:
    users = set(snapshot.logs["user_id"]) | set(snapshot.tests["user_id"])
    groups = {name: dict(tuple(getattr(snapshot, name).groupby("user_id", sort=False)))
              for name in ("logs", "tests", "feedback", "focus")}
    empty = {name: getattr(snapshot, name).iloc[0:0] for name in groups}
    return {
        u: UserHistory(*(groups[name].get(u, empty[name]) for name in ("logs", "tests", "feedback", "focus")))
        for u in users
    }


def _hours(a: pd.Timestamp, b: pd.Timestamp) -> float:
    return (a - b).total_seconds() / 3600


def _context(ts: pd.Timestamp) -> dict:
    return {"hour": ts.hour, "dayofweek": ts.dayofweek, "is_weekend": int(ts.dayofweek >= 5)}


# ---------------------------------------------------------------------------
# İçerik önerisi (aday sıralama)
# ---------------------------------------------------------------------------
# Her öneri anında, her aday içerik için bir satır üretilir: o anki bağlam + kullanıcının
# geçmişi + kullanıcının o içerikle/kategorisiyle geçmişi. Model her aday için "şimdi
# bunu açar mı?" olasılığını verir, öneri bu olasılığa göre sıralanır.
CONTEXT_FEATURES = [
    "hour", "dayofweek", "is_weekend",
    "last_stress", "hours_since_test",
    "sessions_total", "sessions_today", "hours_since_session", "last_category",
]
CANDIDATE_FEATURES = [
    "cand_category", "cand_item",
    "cand_user_share", "cand_category_share", "cand_is_last",
    "cand_hours_since_used", "cand_relaxed_ratio", "cand_slot_share",
]

# Gün dilimi: sabah (5-10), gündüz (11-17), akşam (18-21), gece (22-4).
_SLOT_OF_HOUR = np.array([3] * 5 + [0] * 6 + [1] * 7 + [2] * 4 + [3] * 2)
RECOMMENDATION_FEATURES = CONTEXT_FEATURES + CANDIDATE_FEATURES


def recommendation_context(h: UserHistory, ts: pd.Timestamp) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Bağlam özellikleri ve ts'den önceki log/geri bildirimler.

    Geçmişi olmayan kullanıcıda geçmişe dayalı alanlar boş (NaN) kalır; model yalnızca
    bağlam ve içeriğin genel özellikleriyle tahmin yapar (cold start).
    """
    logs, tests, feedback = h.before("logs", ts), h.before("tests", ts), h.before("feedback", ts)
    f = _context(ts)
    if len(tests):
        f["last_stress"] = float(tests["score"].iloc[-1])
        f["hours_since_test"] = _hours(ts, tests["ts"].iloc[-1])
    else:
        f["last_stress"] = f["hours_since_test"] = NAN
    n = len(logs)
    f["sessions_total"] = n
    f["sessions_today"] = int((h.log_dates[:n] == ts.date()).sum())
    f["hours_since_session"] = _hours(ts, logs["ts"].iloc[-1]) if n else NAN
    f["last_category"] = int(logs["category"].iloc[-1]) if n else NAN
    return f, logs, feedback


def recommendation_candidates(h: UserHistory, ts: pd.Timestamp, candidates: pd.DataFrame,
                              item_index: dict) -> pd.DataFrame:
    """Her aday içerik için bir satır. candidates: content_id ve category (kod) kolonları."""
    f, logs, feedback = recommendation_context(h, ts)
    rows = candidates[["content_id", "category"]].reset_index(drop=True).copy()
    for name, value in f.items():
        rows[name] = value

    rows["cand_category"] = rows["category"]
    rows["cand_item"] = rows["content_id"].map(item_index).fillna(-1).astype(int)
    n = len(logs)
    if n:
        per_item = logs["content_id"].value_counts()
        per_category = logs["category"].value_counts()
        last_used = logs.groupby("content_id")["ts"].max()
        rows["cand_user_share"] = rows["content_id"].map(per_item).fillna(0) / n
        rows["cand_category_share"] = rows["category"].map(per_category).fillna(0) / n
        rows["cand_is_last"] = (rows["content_id"] == logs["content_id"].iloc[-1]).astype(int)
        rows["cand_hours_since_used"] = rows["content_id"].map(last_used).map(
            lambda t: _hours(ts, t) if pd.notna(t) else NAN)
        # Aynı gün dilimindeki kullanımlar içinde bu içeriğin payı (zaman alışkanlığı).
        same_slot = logs[_SLOT_OF_HOUR[logs["ts"].dt.hour.to_numpy()] == _SLOT_OF_HOUR[ts.hour]]
        if len(same_slot):
            rows["cand_slot_share"] = rows["content_id"].map(same_slot["content_id"].value_counts()).fillna(0) / len(same_slot)
        else:
            rows["cand_slot_share"] = NAN
    else:
        rows["cand_user_share"] = rows["cand_category_share"] = NAN
        rows["cand_is_last"] = 0
        rows["cand_hours_since_used"] = NAN
        rows["cand_slot_share"] = NAN
    if len(feedback):
        relaxed = (feedback["feedback"] == FEEDBACK_RELAXED).groupby(feedback["content_id"]).mean()
        rows["cand_relaxed_ratio"] = rows["content_id"].map(relaxed).astype(float)
    else:
        rows["cand_relaxed_ratio"] = NAN
    return rows


def content_candidates(snapshot: Snapshot) -> pd.DataFrame:
    """Kataloğun aday tablosu (content_id, kategori kodu, aktiflik)."""
    c = snapshot.contents.copy()
    c["category"] = c["category"].map(CATEGORY_CODE)
    return c.dropna(subset=["category"]).astype({"category": int})


def recommendation_dataset(snapshot: Snapshot, histories: dict, item_index: dict) -> pd.DataFrame:
    """Her içerik kullanımı bir 'olay'; olay başına tüm adaylar, açılan içerik label=1."""
    candidates = content_candidates(snapshot)
    frames = []
    for event, log in enumerate(snapshot.logs.itertuples(index=False)):
        rows = recommendation_candidates(histories[log.user_id], log.ts, candidates, item_index)
        rows["label"] = (rows["content_id"] == log.content_id).astype(int)
        rows["event"] = event
        rows["user_id"] = log.user_id
        rows["ts"] = log.ts
        frames.append(rows)
    if not frames:
        return pd.DataFrame(columns=[*RECOMMENDATION_FEATURES, "content_id", "label", "event", "user_id", "ts"])
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Stres tahmini
# ---------------------------------------------------------------------------
STRESS_FEATURES = [
    "hour", "dayofweek", "is_weekend",
    "prev_score", "prev2_score", "user_mean_score", "n_prev_tests", "days_since_prev_test",
    "win_sessions", "win_minutes", "win_sessions_per_day",
    *[f"win_minutes_{c.lower()}" for c in CATEGORIES],
    "win_relaxed", "win_stressed", "win_focus_loss",
    "last7_sessions", "last7_minutes",
]


def stress_features(h: UserHistory, ts: pd.Timestamp) -> dict | None:
    """'Kullanıcı ts anında test çözse skoru ne olur?' sorusu için özellikler.

    Önceki test ile ts arasındaki uygulama kullanımı (pencere) stres değişimini açıklar.
    En az bir önceki test yoksa tahmin yapılamaz (None).
    """
    tests = h.before("tests", ts)
    if tests.empty:
        return None
    prev_ts = tests["ts"].iloc[-1]
    scores = tests["score"].astype(float)

    f = _context(ts)
    f["prev_score"] = scores.iloc[-1]
    f["prev2_score"] = scores.iloc[-2] if len(scores) >= 2 else NAN
    f["user_mean_score"] = scores.mean()
    f["n_prev_tests"] = len(scores)
    days = _hours(ts, prev_ts) / 24
    f["days_since_prev_test"] = days

    win = h.between("logs", prev_ts, ts)
    f["win_sessions"] = len(win)
    f["win_minutes"] = win["duration"].sum() / 60
    f["win_sessions_per_day"] = len(win) / max(days, 1.0)
    minutes = win.groupby("category")["duration"].sum() / 60
    for code, c in enumerate(CATEGORIES):
        f[f"win_minutes_{c.lower()}"] = float(minutes.get(code, 0.0))

    fb = h.between("feedback", prev_ts, ts)
    f["win_relaxed"] = int((fb["feedback"] == FEEDBACK_RELAXED).sum())
    f["win_stressed"] = int((fb["feedback"] == FEEDBACK_STRESSED).sum())
    focus = h.between("focus", prev_ts, ts)
    f["win_focus_loss"] = float(focus["focus_loss_rate"].mean()) if len(focus) else NAN

    last7 = h.between("logs", ts - pd.Timedelta(days=7), ts)
    f["last7_sessions"] = len(last7)
    f["last7_minutes"] = last7["duration"].sum() / 60
    return f


def stress_dataset(snapshot: Snapshot, histories: dict) -> pd.DataFrame:
    """Her stres testi (kullanıcının ilki hariç) bir örnek: önceki geçmiş → bu testin skoru."""
    rows = []
    for t in snapshot.tests.itertuples(index=False):
        f = stress_features(histories[t.user_id], t.ts)
        if f is None:
            continue
        f.update(user_id=t.user_id, ts=t.ts, score=float(t.score))
        rows.append(f)
    return pd.DataFrame(rows, columns=[*STRESS_FEATURES, "user_id", "ts", "score"])
