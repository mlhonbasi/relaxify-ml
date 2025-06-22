import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib

# Verileri oku
X = pd.read_csv("X_features.csv")
y = pd.read_csv("y_labels.csv")

# Sınıf başına kaç örnek var?
content_counts = y['ContentId'].value_counts()

# 🔍 Yalnızca en az 2 kez kullanılanları al
valid_contents = content_counts[content_counts >= 2].index
mask = y['ContentId'].isin(valid_contents)

X_filtered = X[mask].reset_index(drop=True)
y_filtered = y[mask].reset_index(drop=True)

# Encode
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y_filtered['ContentId'])

# Böl
X_train, X_test, y_train, y_test = train_test_split(
    X_filtered, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
)

# Model
model = XGBClassifier(
    objective='multi:softmax',
    num_class=len(label_encoder.classes_),
    eval_metric='mlogloss',
    use_label_encoder=False
)

model.fit(X_train, y_train)

# Tahmin ve doğruluk
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(" İçerik ID'lerine göre örnek sayısı:")
print(y['ContentId'].value_counts().to_string())
print(f"Model Dogruluk Orani: {acc:.2f}")


# Kaydet
joblib.dump(model, "recommendation_model.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")
print("Model ve LabelEncoder başarıyla kaydedildi.")
