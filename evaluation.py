"""Değerlendirme yardımcıları: zamana göre bölme ve metrikler."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TEST_FRACTION = 0.2


def time_split(df: pd.DataFrame, test_fraction: float = TEST_FRACTION):
    """Zamana göre böler: eski kayıtlarla eğit, en yeni kayıtlarla test et.

    Rastgele bölmede model, test örneğinden SONRA olan olaylardan öğrenebilir ve
    sonuç iyimser çıkar. Gerçekte model geçmişle eğitilip geleceği tahmin eder;
    değerlendirme de bunu taklit etmeli.
    """
    cutoff = df["ts"].quantile(1 - test_fraction)
    return df[df["ts"] < cutoff], df[df["ts"] >= cutoff], cutoff


def topk_accuracy(rankings: list, truth, k: int) -> float:
    """Doğru cevabın ilk k öneri arasında olma oranı."""
    hits = [t in r[:k] for r, t in zip(rankings, truth)]
    return round(float(np.mean(hits)), 4) if hits else 0.0


def ranking_metrics(rankings: list, truth) -> dict:
    return {"top1": topk_accuracy(rankings, truth, 1), "top3": topk_accuracy(rankings, truth, 3)}


def regression_metrics(y_true, y_pred) -> dict:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "r2": round(float(r2_score(y_true, y_pred)), 3),
    }
