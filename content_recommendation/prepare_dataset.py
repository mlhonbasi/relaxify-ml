import os

import pandas as pd

from settings import InsufficientDataError


def run(work_dir: str) -> None:
    """Ham CSV'lerden özellik (X) ve hedef (y) setlerini üretir."""
    # Verileri oku
    logs = pd.read_csv(os.path.join(work_dir, "user_content_logs.csv"))
    stress = pd.read_csv(os.path.join(work_dir, "stress_test_results.csv"))
    contents = pd.read_csv(os.path.join(work_dir, "contents.csv"))

    if logs.empty or stress.empty:
        raise InsufficientDataError("İçerik kullanım kaydı veya stres testi sonucu yok.")

    # ----------------------------
    # 1. ZAMAN TEMELLİ ÖZELLİKLER
    # ----------------------------
    logs['CreatedAt'] = pd.to_datetime(logs['CreatedAt'])
    logs['hour'] = logs['CreatedAt'].dt.hour
    logs['dayofweek'] = logs['CreatedAt'].dt.dayofweek

    # ----------------------------
    # 2. İÇERİK KATEGORİLERİNİ BİRLEŞTİR
    # ----------------------------
    logs = logs.merge(contents[['Id', 'Category']], left_on='ContentId', right_on='Id', suffixes=('', '_content'))
    logs = logs.drop(columns=['Id_content'])

    # Category text → sayıya çevir
    logs['CategoryEncoded'] = logs['Category'].astype('category').cat.codes

    # ----------------------------
    # 3. STRES VERİSİYLE BİRLEŞTİR
    # ----------------------------
    stress['CreatedAt'] = pd.to_datetime(stress['CreatedAt'])

    # Kullanıcı bazında en yakın stres skorunu eşleştir (fuzzy join gibi basit versiyon)
    def get_last_stress(user_id, timestamp):
        user_stress = stress[stress['UserId'] == user_id]
        past_stress = user_stress[user_stress['CreatedAt'] <= timestamp]
        if not past_stress.empty:
            return past_stress.sort_values('CreatedAt').iloc[-1]['Score']
        return None

    logs['LastStressScore'] = logs.apply(
        lambda row: get_last_stress(row['UserId'], row['CreatedAt']),
        axis=1
    )

    # ----------------------------
    # 4. TEMİZLEME
    # ----------------------------
    logs = logs.dropna(subset=['LastStressScore'])
    if logs.empty:
        raise InsufficientDataError("Öncesinde stres testi bulunan hiçbir kullanım kaydı yok.")

    # ----------------------------
    # 5. X (özellikler) ve y (hedef) ayır
    # ----------------------------
    features = logs[['CategoryEncoded', 'DurationInSeconds', 'hour', 'dayofweek', 'LastStressScore']]
    labels = logs['ContentId']  # Modelin tahmin etmesini isteyeceğimiz şey: içerik ID'si

    features.to_csv(os.path.join(work_dir, "X_features.csv"), index=False)
    labels.to_csv(os.path.join(work_dir, "y_labels.csv"), index=False)
    print(f"Özellik seti hazır: {len(features)} satır.")
