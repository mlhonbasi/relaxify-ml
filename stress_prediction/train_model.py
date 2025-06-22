import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor
import joblib

# Verileri yükle
X = pd.read_csv("X_stress.csv")
y = pd.read_csv("y_stress.csv")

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
joblib.dump(model, "stress_model.pkl")
print("stress_model.pkl dosyası oluşturuldu.")
