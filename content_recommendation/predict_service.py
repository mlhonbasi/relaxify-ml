from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Model ve LabelEncoder’ı yükle
model = joblib.load("recommendation_model.pkl")
encoder = joblib.load("label_encoder.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_data = request.json  # JSON olarak gelmeli
        df = pd.DataFrame([input_data])
        pred = model.predict(df)[0]
        uuid_result = encoder.inverse_transform([pred])[0]
        return jsonify({"recommended_content_id": uuid_result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(port=5001)
