import pandas as pd

# CSV dosyasını oku
df = pd.read_csv("merged_stress_data.csv")

# Tarih sütununu saat ve gün bilgisine ayır
df['CreatedAt'] = pd.to_datetime(df['CreatedAt'])
df['hour'] = df['CreatedAt'].dt.hour
df['dayofweek'] = df['CreatedAt'].dt.dayofweek

# Feature ve label ayır
X = df[['CategoryEncoded', 'DurationInSeconds', 'hour', 'dayofweek', 'PreviousStressScore', 'sessionCountToday', 'averageDailyStress']]
y = df['StressScore']

# Kaydet
X.to_csv("X_stress.csv", index=False)
y.to_csv("y_stress.csv", index=False)

print(" X ve y veri setleri hazır: X_stress.csv / y_stress.csv")
