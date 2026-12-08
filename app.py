import os
import threading

from flask import Flask, request, jsonify
import joblib
import numpy as np

import pipeline
from content_recommendation import train_model as rec_train
from settings import ARTIFACTS_DIR, InsufficientDataError
from stress_prediction import train_model as stress_train

# Flask uygulaması
app = Flask(__name__)

RECOMMENDATION_DIR = os.path.join(ARTIFACTS_DIR, pipeline.RECOMMENDATION_DIR_NAME)
STRESS_DIR = os.path.join(ARTIFACTS_DIR, pipeline.STRESS_DIR_NAME)
RECOMMENDATION_MODEL_PATH = os.path.join(RECOMMENDATION_DIR, rec_train.MODEL_FILE)
LABEL_ENCODER_PATH = os.path.join(RECOMMENDATION_DIR, rec_train.ENCODER_FILE)
STRESS_MODEL_PATH = os.path.join(STRESS_DIR, stress_train.MODEL_FILE)

# Aynı anda tek eğitim: iki istek aynı CSV/PKL dosyalarına yazmasın.
_training_lock = threading.Lock()

model = None
label_encoder = None
stress_model = None


def load_recommendation_model():
    """Öneri modelini diskten yükler. Model henüz eğitilmediyse None bırakır."""
    global model, label_encoder
    if os.path.exists(RECOMMENDATION_MODEL_PATH) and os.path.exists(LABEL_ENCODER_PATH):
        model = joblib.load(RECOMMENDATION_MODEL_PATH)
        label_encoder = joblib.load(LABEL_ENCODER_PATH)
        return True
    model, label_encoder = None, None
    return False


def load_stress_model():
    """Stres modelini diskten yükler. Model henüz eğitilmediyse None bırakır."""
    global stress_model
    if os.path.exists(STRESS_MODEL_PATH):
        stress_model = joblib.load(STRESS_MODEL_PATH)
        return True
    stress_model = None
    return False


# Model dosyaları yoksa servis yine de açılır; ilgili uç noktalar 503 döner.
if not load_recommendation_model():
    print("[Flask] Öneri modeli bulunamadı, /predict eğitim sonrasına kadar 503 döner.")
if not load_stress_model():
    print("[Flask] Stres modeli bulunamadı, /predict-stress eğitim sonrasına kadar 503 döner.")


def _run_training(train_fn, reload_fn, label):
    """Eğitimi çalıştırır, başarılıysa yeni modeli belleğe yükler ve HTTP yanıtı döner."""
    if not _training_lock.acquire(blocking=False):
        return jsonify({"error": "Zaten devam eden bir eğitim var."}), 409
    try:
        metrics = train_fn()
        reload_fn()
        print(f"[Flask] {label} eğitildi ve yüklendi: {metrics}")
        return jsonify({"message": f"{label} eğitildi ve yüklendi.", "metrics": metrics})
    except InsufficientDataError as e:
        # Veri henüz yok/az: hata değil, beklenen bir durum. Eski model (varsa) yerinde kalır.
        return jsonify({"error": f"Yetersiz veri: {e}"}), 422
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        _training_lock.release()


@app.route("/train", methods=["POST"])
def train_recommendation():
    return _run_training(pipeline.train_recommendation, load_recommendation_model, "Öneri modeli")


@app.route("/train-stress", methods=["POST"])
def train_stress():
    return _run_training(pipeline.train_stress, load_stress_model, "Stres modeli")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "recommendationModelLoaded": model is not None,
        "stressModelLoaded": stress_model is not None,
    })


@app.route("/predict", methods=["POST"])
def predict():
    if model is None or label_encoder is None:
        return jsonify({"error": "Öneri modeli henüz eğitilmedi."}), 503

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
    try:
        if not load_recommendation_model():
            return jsonify({"error": "Model dosyası bulunamadı."}), 404
        print("Model ve encoder yeniden yüklendi.")
        return jsonify({"message": "Model yeniden yüklendi."})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/predict-stress", methods=["POST"])
def predict_stress():
    if stress_model is None:
        return jsonify({"error": "Stres modeli henüz eğitilmedi."}), 503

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
    try:
        if not load_stress_model():
            return jsonify({"error": "Model dosyası bulunamadı."}), 404
        print("✅ Stres modeli yeniden yüklendi.")
        return jsonify({"message": "Stres modeli yeniden yüklendi."})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # Container içinde dışarıdan erişilebilmesi için varsayılan host 0.0.0.0 değil,
    # ortam değişkeniyle seçilir; yerelde eskisi gibi 127.0.0.1:5000.
    app.run(
        host=os.environ.get("FLASK_HOST", "127.0.0.1"),
        port=int(os.environ.get("FLASK_PORT", "5000")),
        debug=False,
    )
