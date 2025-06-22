import pandas as pd

# Verileri oku
logs = pd.read_csv("user_content_logs.csv")
stress = pd.read_csv("stress_test_results.csv")
contents = pd.read_csv("contents.csv")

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

# ----------------------------
# 5. X (özellikler) ve y (hedef) ayır
# ----------------------------
features = logs[['CategoryEncoded', 'DurationInSeconds', 'hour', 'dayofweek', 'LastStressScore']]
labels = logs['ContentId']  # Modelin tahmin etmesini isteyeceğimiz şey: içerik ID'si

print("Feature set:")
print(features.head())

print("\nLabel set:")
print(labels.head())

# Kaydet (opsiyonel)
features.to_csv("X_features.csv", index=False)
labels.to_csv("y_labels.csv", index=False)
