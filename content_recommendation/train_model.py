import os

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from settings import InsufficientDataError

MODEL_FILE = "recommendation_model.pkl"
ENCODER_FILE = "label_encoder.pkl"


def run(work_dir: str) -> dict:
    """Öneri modelini eğitip kaydeder, değerlendirme metriklerini döner."""
    # Verileri oku
    X = pd.read_csv(os.path.join(work_dir, "X_features.csv"))
    y = pd.read_csv(os.path.join(work_dir, "y_labels.csv"))

    # Sınıf başına kaç örnek var?
    content_counts = y['ContentId'].value_counts()

    # 🔍 Yalnızca en az 2 kez kullanılanları al
    valid_contents = content_counts[content_counts >= 2].index
    mask = y['ContentId'].isin(valid_contents)

    X_filtered = X[mask].reset_index(drop=True)
    y_filtered = y[mask].reset_index(drop=True)

    if y_filtered['ContentId'].nunique() < 2:
        raise InsufficientDataError("En az iki kez kullanılmış en az iki farklı içerik gerekli.")

    # Encode
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_filtered['ContentId'])

    # Böl
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X_filtered, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
        )
    except ValueError as e:
        # Test setinde her sınıftan en az bir örnek olamayacak kadar az veri.
        raise InsufficientDataError(f"Veri, sınıf dengeli bölme için çok az: {e}") from e

    # Model
    model = XGBClassifier(
        objective='multi:softmax',
        num_class=len(label_encoder.classes_),
        eval_metric='mlogloss',
    )

    model.fit(X_train, y_train)

    # Tahmin ve doğruluk
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(" İçerik ID'lerine göre örnek sayısı:")
    print(y['ContentId'].value_counts().to_string())
    print(f"Model Dogruluk Orani: {acc:.2f}")

    # Kaydet
    joblib.dump(model, os.path.join(work_dir, MODEL_FILE))
    joblib.dump(label_encoder, os.path.join(work_dir, ENCODER_FILE))
    print("Model ve LabelEncoder başarıyla kaydedildi.")

    return {
        "accuracy": round(float(acc), 4),
        "trainSamples": int(len(X_train)),
        "testSamples": int(len(X_test)),
        "classes": int(len(label_encoder.classes_)),
    }
