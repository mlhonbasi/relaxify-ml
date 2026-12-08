import os

import pandas as pd

from settings import InsufficientDataError


def run(work_dir: str) -> None:
    """Birleştirilmiş veriden özellik (X) ve hedef (y) setlerini üretir."""
    # CSV dosyasını oku
    df = pd.read_csv(os.path.join(work_dir, "merged_stress_data.csv"))
    if df.empty:
        raise InsufficientDataError("Önceki stres skoru bulunan hiçbir kullanım kaydı yok (kullanıcı başına en az iki test gerekir).")

    # Tarih sütununu saat ve gün bilgisine ayır
    df['CreatedAt'] = pd.to_datetime(df['CreatedAt'])
    df['hour'] = df['CreatedAt'].dt.hour
    df['dayofweek'] = df['CreatedAt'].dt.dayofweek

    # Feature ve label ayır
    X = df[['CategoryEncoded', 'DurationInSeconds', 'hour', 'dayofweek', 'PreviousStressScore', 'sessionCountToday', 'averageDailyStress']]
    y = df['StressScore']

    # Kaydet
    X.to_csv(os.path.join(work_dir, "X_stress.csv"), index=False)
    y.to_csv(os.path.join(work_dir, "y_stress.csv"), index=False)

    print(f" X ve y veri setleri hazır: {len(X)} satır.")
