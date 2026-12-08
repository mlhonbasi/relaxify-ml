"""Stres tahmini: 'Kullanıcı şimdi test çözse PSS-10 skoru (0–40) ne olur?' (regresyon).

Hedef her zaman özelliklerden SONRA gelen testtir; özellikler önceki skorlar ve iki test
arasındaki uygulama kullanımıdır. Değerlendirme iki basit yöntemle kıyaslanır:
'bir önceki skorla aynı olur' ve 'kullanıcının ortalaması kadar olur'.
"""
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from evaluation import regression_metrics, time_split
from features import STRESS_FEATURES, stress_features
from settings import InsufficientDataError

MIN_SAMPLES = 50
SCORE_MIN, SCORE_MAX = 0, 40


def _new_model() -> XGBRegressor:
    return XGBRegressor(
        n_estimators=300, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
    )


def train(dataset: pd.DataFrame) -> tuple[dict, dict]:
    if len(dataset) < MIN_SAMPLES:
        raise InsufficientDataError(
            f"Stres modeli için önceki testi olan en az {MIN_SAMPLES} test gerekli "
            f"({len(dataset)} var; kullanıcı başına en az iki test gerekir).")

    train_df, test_df, cutoff = time_split(dataset)
    model = _new_model().fit(train_df[STRESS_FEATURES], train_df["score"])
    pred = np.clip(model.predict(test_df[STRESS_FEATURES]), SCORE_MIN, SCORE_MAX)
    y = test_df["score"]

    metrics = {
        "task": "next PSS-10 score (regression, 0-40)",
        "split": f"time-based, test >= {cutoff.isoformat()}",
        "trainSamples": int(len(train_df)),
        "testSamples": int(len(test_df)),
        "model": regression_metrics(y, pred),
        "baselines": {
            "previousScore": regression_metrics(y, test_df["prev_score"]),
            "userMean": regression_metrics(y, test_df["user_mean_score"]),
        },
        "featureImportance": {
            name: round(float(v), 3)
            for name, v in sorted(zip(STRESS_FEATURES, model.feature_importances_), key=lambda x: -x[1])[:8]
        },
    }

    final_model = _new_model().fit(dataset[STRESS_FEATURES], dataset["score"])
    return {"model": final_model, "features": STRESS_FEATURES}, metrics


def predict(bundle: dict, history, ts: pd.Timestamp) -> float | None:
    """Kullanıcının ts anındaki tahmini skoru; hiç testi yoksa None."""
    f = stress_features(history, ts)
    if f is None:
        return None
    X = pd.DataFrame([f])[bundle["features"]]
    return float(np.clip(bundle["model"].predict(X)[0], SCORE_MIN, SCORE_MAX))
