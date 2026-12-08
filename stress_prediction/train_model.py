import os

import joblib
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from settings import InsufficientDataError

MODEL_FILE = "stress_model.pkl"

# Train/test bölmesinin anlamlı olması için gereken en az satır sayısı.
MIN_ROWS = 5


def run(work_dir: str) -> dict:
    """Stres modelini eğitip kaydeder, değerlendirme metriklerini döner."""
    # Verileri yükle
    X = pd.read_csv(os.path.join(work_dir, "X_stress.csv"))
    y = pd.read_csv(os.path.join(work_dir, "y_stress.csv"))

    if len(X) < MIN_ROWS:
        raise InsufficientDataError(f"Stres modeli için en az {MIN_ROWS} satır gerekli, {len(X)} var.")

    # Eğitim ve test setlerine ayır
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Model oluştur
    model = XGBRegressor(n_estimators=100, learning_rate=0.1)
    model.fit(X_train, y_train)

    # Tahmin yap
    y_pred = model.predict(X_test)

    # Performans ölç
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f" Mean Squared Error: {mse:.2f}")
    print(f" R2 Score (uyum oranı): {r2:.2f}")

    # Modeli kaydet
    joblib.dump(model, os.path.join(work_dir, MODEL_FILE))
    print("stress_model.pkl dosyası oluşturuldu.")

    return {
        "mse": round(float(mse), 4),
        "r2": round(float(r2), 4),
        "trainSamples": int(len(X_train)),
        "testSamples": int(len(X_test)),
    }
