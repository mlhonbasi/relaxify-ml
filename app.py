from flask import Flask, request, jsonify
import joblib
import numpy as np

# Flask uygulaması
app = Flask(__name__)

# Model ve encoder yükleniyor
model = joblib.load("content_recommendation/recommendation_model.pkl")
label_encoder = joblib.load("content_recommendation/label_encoder.pkl")
stress_model = joblib.load("stress_prediction/stress_model.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)  # 🔥 force=True ekle
    print("[Flask] Gelen veri:", data)  # 
    if not data:
        return jsonify({"error": "Veri alınamadı"}), 400

    try:
        # Gerekli alanlar
        category = int(data["categoryEncoded"])
        duration = int(data["durationInSeconds"])
        hour = int(data["hour"])
        day = int(data["dayofweek"])
        stress = int(data["lastStressScore"])


        # Feature array oluştur
        input_data = np.array([[category, duration, hour, day, stress]])

        # Tahmin et
        predicted_label = model.predict(input_data)[0]

        # Label index → ContentId çevir
        recommended_content_id = label_encoder.inverse_transform([predicted_label])[0]

        return jsonify({"recommendedContentId": recommended_content_id})

    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/reload-model", methods=["POST"])
def reload_model():
    global model, label_encoder

    try:
        model = joblib.load("content_recommendation/recommendation_model.pkl")
        label_encoder = joblib.load("content_recommendation/label_encoder.pkl")
        print("Model ve encoder yeniden yüklendi.")
        return jsonify({"message": "Model yeniden yüklendi."})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/predict-stress", methods=["POST"])
def predict_stress():
    data = request.get_json(force=True)
    print("[Flask] Gelen veri (predict-stress):", data)

    if not data:
        return jsonify({"error": "Veri alınamadı"}), 400

    try:
        input_data = np.array([[
            data["categoryEncoded"],
            data["durationInSeconds"],
            data["hour"],
            data["dayofweek"],
            data["previousStressScore"],
            data["sessionCountToday"],
            data["averageDailyStress"]
        ]])

        predicted_score = stress_model.predict(input_data)[0]
        return jsonify({"predictedStressScore": round(float(predicted_score), 2)})

    except Exception as e:
        return jsonify({"error": str(e)}), 400

# 🔁 Stres modeli reload
@app.route("/reload-stress-model", methods=["POST"])
def reload_stress_model():
    global stress_model
    try:
        stress_model = joblib.load("stress_prediction/stress_model.pkl")
        print("✅ Stres modeli yeniden yüklendi.")
        return jsonify({"message": "Stres modeli yeniden yüklendi."})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    
if __name__ == "__main__":
    app.run(debug=False)
