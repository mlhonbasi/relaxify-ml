import os
import threading

import joblib
from flask import Flask, jsonify, request

import pipeline
from content_recommendation import model as rec_model
from data import load_snapshot, now_local
from features import UserHistory
from settings import InsufficientDataError
from stress_prediction import model as stress_model

app = Flask(__name__)

# Aynı anda tek eğitim: iki istek aynı model dosyalarına yazmasın.
_training_lock = threading.Lock()

# Belleğe yüklü modeller: {"model": ..., "features": [...], ...} ya da None.
_models = {pipeline.RECOMMENDATION_DIR_NAME: None, pipeline.STRESS_DIR_NAME: None}


def _load(name: str) -> bool:
    """Modeli diskten yükler. Henüz eğitilmediyse None bırakır."""
    path = pipeline.model_path(name)
    _models[name] = joblib.load(path) if os.path.exists(path) else None
    return _models[name] is not None


# Model dosyaları yoksa servis yine de açılır; ilgili tahmin uçları 503 döner.
for _name in _models:
    if not _load(_name):
        print(f"[Flask] '{_name}' modeli bulunamadı, eğitim sonrasına kadar tahmin 503 döner.")


def _run_training(train_fn, name: str, label: str):
    """Eğitimi çalıştırır, başarılıysa yeni modeli belleğe yükler ve metrikleri döner."""
    if not _training_lock.acquire(blocking=False):
        return jsonify({"error": "Zaten devam eden bir eğitim var."}), 409
    try:
        metrics = train_fn()
        _load(name)
        print(f"[Flask] {label} eğitildi ve yüklendi: {metrics}")
        return jsonify({"message": f"{label} eğitildi ve yüklendi.", "metrics": metrics})
    except InsufficientDataError as e:
        # Veri henüz yok/az: hata değil, beklenen bir durum. Eski model (varsa) yerinde kalır.
        return jsonify({"error": f"Yetersiz veri: {e}"}), 422
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        _training_lock.release()


def _user_history(user_id: str):
    """Tek kullanıcının geçmişi; özellikler eğitimdekiyle aynı koddan hesaplanır."""
    snapshot = load_snapshot(user_id)
    history = UserHistory(snapshot.logs, snapshot.tests, snapshot.feedback, snapshot.focus)
    return snapshot, history


def _user_id_from_request():
    data = request.get_json(silent=True) or {}
    return str(data.get("userId") or "").strip() or None


@app.route("/train", methods=["POST"])
def train_recommendation():
    return _run_training(pipeline.train_recommendation, pipeline.RECOMMENDATION_DIR_NAME, "Öneri modeli")


@app.route("/train-stress", methods=["POST"])
def train_stress():
    return _run_training(pipeline.train_stress, pipeline.STRESS_DIR_NAME, "Stres modeli")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "recommendationModelLoaded": _models[pipeline.RECOMMENDATION_DIR_NAME] is not None,
        "stressModelLoaded": _models[pipeline.STRESS_DIR_NAME] is not None,
    })


@app.route("/metrics", methods=["GET"])
def metrics():
    """Son eğitimlerin metrikleri (baseline kıyaslarıyla)."""
    return jsonify({
        "recommendation": pipeline.read_metrics(pipeline.RECOMMENDATION_DIR_NAME),
        "stress": pipeline.read_metrics(pipeline.STRESS_DIR_NAME),
    })


@app.route("/predict", methods=["POST"])
def predict():
    """Girdi: {"userId": "..."}. Çıktı: aktif içerikler arasından en olası öneriler."""
    bundle = _models[pipeline.RECOMMENDATION_DIR_NAME]
    if bundle is None:
        return jsonify({"error": "Öneri modeli henüz eğitilmedi."}), 503
    user_id = _user_id_from_request()
    if not user_id:
        return jsonify({"error": "userId gerekli."}), 400

    snapshot, history = _user_history(user_id)
    recommendations = rec_model.recommend(bundle, history, now_local(), snapshot)
    if not recommendations:
        return jsonify({"error": "Önerilebilecek aktif içerik yok."}), 404
    return jsonify({"recommendations": recommendations})


@app.route("/predict-stress", methods=["POST"])
def predict_stress():
    """Girdi: {"userId": "..."}. Çıktı: kullanıcı şimdi test çözse beklenen PSS-10 skoru."""
    bundle = _models[pipeline.STRESS_DIR_NAME]
    if bundle is None:
        return jsonify({"error": "Stres modeli henüz eğitilmedi."}), 503
    user_id = _user_id_from_request()
    if not user_id:
        return jsonify({"error": "userId gerekli."}), 400

    _, history = _user_history(user_id)
    score = stress_model.predict(bundle, history, now_local())
    if score is None:
        return jsonify({"error": "Tahmin için en az bir stres testi sonucu gerekli."}), 422
    return jsonify({"predictedStressScore": round(score, 1)})


@app.route("/reload-model", methods=["POST"])
def reload_model():
    if not _load(pipeline.RECOMMENDATION_DIR_NAME):
        return jsonify({"error": "Model dosyası bulunamadı."}), 404
    return jsonify({"message": "Öneri modeli yeniden yüklendi."})


@app.route("/reload-stress-model", methods=["POST"])
def reload_stress_model():
    if not _load(pipeline.STRESS_DIR_NAME):
        return jsonify({"error": "Model dosyası bulunamadı."}), 404
    return jsonify({"message": "Stres modeli yeniden yüklendi."})


if __name__ == "__main__":
    # Container içinde dışarıdan erişilebilmesi için host ortam değişkeniyle seçilir;
    # yerelde varsayılan 127.0.0.1:5000.
    app.run(
        host=os.environ.get("FLASK_HOST", "127.0.0.1"),
        port=int(os.environ.get("FLASK_PORT", "5000")),
        debug=False,
    )
