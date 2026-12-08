"""İçerik önerisi: 'Bu kullanıcı şu an hangi içeriği açar?' (aday sıralama).

Her kullanım anı bir olaydır; olayda katalogdaki her içerik bir aday satırıdır ve
açılan içerik 1, diğerleri 0 etiketlidir. İkili sınıflandırıcı her aday için bir
olasılık verir, öneri bu olasılığa göre sıralanır. Bu kurgu sayesinde model hem
bağlamı (saat, gün, stres) hem de kullanıcının tek tek içeriklerle geçmişini kullanır;
kataloğa sonradan eklenen içerik de aday olabilir.

Değerlendirme top-1/top-3 isabetle ve iki basit yöntemle kıyasla yapılır: herkese en
popüler içerik ve kullanıcının o ana kadar en çok açtığı içerik.
"""
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from evaluation import ranking_metrics, time_split
from features import (RECOMMENDATION_FEATURES, content_candidates, recommendation_candidates,
                      recommendation_dataset)
from settings import InsufficientDataError

MIN_EVENTS = 100


def _new_model() -> XGBClassifier:
    return XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
    )


def _rankings(df: pd.DataFrame, scores) -> tuple[list, list]:
    """Olay başına adayları skora göre sıralar; (sıralamalar, doğru cevaplar) döner."""
    df = df.assign(_score=scores).sort_values(["event", "_score"], ascending=[True, False])
    rankings, truth = [], []
    for _, g in df.groupby("event", sort=False):
        rankings.append(g["content_id"].tolist())
        truth.append(g.loc[g["label"] == 1, "content_id"].iloc[0])
    return rankings, truth


def train(snapshot, histories: dict) -> tuple[dict, dict, pd.DataFrame]:
    n_events = len(snapshot.logs)
    if n_events < MIN_EVENTS or snapshot.logs["content_id"].nunique() < 2:
        raise InsufficientDataError(
            f"Öneri modeli için en az {MIN_EVENTS} kullanım kaydı ve iki farklı içerik gerekli "
            f"({n_events} kayıt var).")

    item_index = {cid: i for i, cid in enumerate(sorted(snapshot.contents["content_id"]))}
    dataset = recommendation_dataset(snapshot, histories, item_index)

    train_df, test_df, cutoff = time_split(dataset)
    model = _new_model().fit(train_df[RECOMMENDATION_FEATURES], train_df["label"])

    rankings, truth = _rankings(test_df, model.predict_proba(test_df[RECOMMENDATION_FEATURES])[:, 1])
    popularity = train_df.loc[train_df["label"] == 1, "content_id"].value_counts()
    pop_score = test_df["content_id"].map(popularity).fillna(0)
    popular_rankings, _ = _rankings(test_df, pop_score)
    # Kullanıcının en çok açtığı içerik; eşitlikte (ör. hiç geçmişi yoksa) genel popülerlik.
    user_rankings, _ = _rankings(test_df, test_df["cand_user_share"].fillna(0) * 1e6 + pop_score)

    metrics = {
        "task": "next content (candidate ranking)",
        "split": f"time-based, test >= {cutoff.isoformat()}",
        "trainEvents": int(train_df["event"].nunique()),
        "testEvents": len(truth),
        "candidates": len(item_index),
        "model": ranking_metrics(rankings, truth),
        "baselines": {
            "mostPopular": ranking_metrics(popular_rankings, truth),
            "userMostFrequent": ranking_metrics(user_rankings, truth),
        },
        "featureImportance": {
            name: round(float(v), 3)
            for name, v in sorted(zip(RECOMMENDATION_FEATURES, model.feature_importances_), key=lambda x: -x[1])[:8]
        },
    }

    # Değerlendirmeden sonra servis edilecek model tüm veriyle yeniden eğitilir.
    final_model = _new_model().fit(dataset[RECOMMENDATION_FEATURES], dataset["label"])
    bundle = {"model": final_model, "features": RECOMMENDATION_FEATURES, "item_index": item_index}
    # İncelemek için olay başına sadece açılan içeriğin satırı saklanır.
    return bundle, metrics, dataset[dataset["label"] == 1]


def recommend(bundle: dict, history, ts: pd.Timestamp, snapshot, k: int = 5) -> list:
    """Aktif içerikler arasından en olası k içeriği (olasılıklarıyla) döner."""
    candidates = content_candidates(snapshot)
    candidates = candidates[candidates["is_active"]]
    if candidates.empty:
        return []
    rows = recommendation_candidates(history, ts, candidates, bundle["item_index"])
    rows["score"] = bundle["model"].predict_proba(rows[bundle["features"]])[:, 1]
    top = rows.sort_values("score", ascending=False).head(k)
    return [{"contentId": r.content_id, "score": round(float(r.score), 4)} for r in top.itertuples()]
