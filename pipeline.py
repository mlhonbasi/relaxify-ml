"""Eğitim hatları: veriyi oku → özellikleri çıkar → eğit ve değerlendir → kaydet.

Hem Flask'taki /train uçları hem de komut satırı (train.py) bu fonksiyonları kullanır.
Her eğitim, model klasörüne şunları yazar:
  model.pkl              servis edilen model (+ özellik listesi, sınıflar)
  metrics.json           son eğitimin metrikleri, baseline'larla birlikte
  metrics_history.jsonl  tüm eğitimlerin metrikleri (modeller zamanla kıyaslanabilsin)
  dataset.csv            eğitimde kullanılan özellik tablosu (incelemek için)
"""
import json
import os
from datetime import datetime, timezone

import joblib

from content_recommendation import model as rec_model
from data import load_snapshot
from features import build_histories, stress_dataset
from settings import artifact_dir
from stress_prediction import model as stress_model

RECOMMENDATION_DIR_NAME = "recommendation"
STRESS_DIR_NAME = "stress"
MODEL_FILE = "model.pkl"
METRICS_FILE = "metrics.json"


def model_path(name: str) -> str:
    return os.path.join(artifact_dir(name), MODEL_FILE)


def read_metrics(name: str) -> dict | None:
    path = os.path.join(artifact_dir(name), METRICS_FILE)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save(name: str, bundle: dict, metrics: dict, dataset) -> dict:
    work_dir = artifact_dir(name)
    metrics = {
        "trainedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataFrom": dataset["ts"].min().isoformat(),
        "dataTo": dataset["ts"].max().isoformat(),
        **metrics,
    }
    bundle = {**bundle, "trainedAt": metrics["trainedAt"]}

    dataset.to_csv(os.path.join(work_dir, "dataset.csv"), index=False)
    # Önce geçici dosyaya yaz, sonra yer değiştir: servis yarım yazılmış bir modeli okumasın.
    tmp = model_path(name) + ".tmp"
    joblib.dump(bundle, tmp)
    os.replace(tmp, model_path(name))
    with open(os.path.join(work_dir, METRICS_FILE), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(os.path.join(work_dir, "metrics_history.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(metrics, ensure_ascii=False) + "\n")
    return metrics


def train_recommendation() -> dict:
    snapshot = load_snapshot()
    histories = build_histories(snapshot)
    bundle, metrics, dataset = rec_model.train(snapshot, histories)
    return _save(RECOMMENDATION_DIR_NAME, bundle, metrics, dataset)


def train_stress() -> dict:
    snapshot = load_snapshot()
    histories = build_histories(snapshot)
    dataset = stress_dataset(snapshot, histories)
    bundle, metrics = stress_model.train(dataset)
    return _save(STRESS_DIR_NAME, bundle, metrics, dataset)
