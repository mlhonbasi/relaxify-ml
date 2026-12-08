"""Eğitim hatları: veriyi çek → veri setini hazırla → modeli eğit.

Hem Flask'taki /train uçları hem de komut satırı (train.py) bu fonksiyonları kullanır.
"""
from content_recommendation import prepare_dataset as rec_prepare
from content_recommendation import pull_data as rec_pull
from content_recommendation import train_model as rec_train
from settings import artifact_dir
from stress_prediction import prepare_dataset as stress_prepare
from stress_prediction import pull_data as stress_pull
from stress_prediction import train_model as stress_train

RECOMMENDATION_DIR_NAME = "recommendation"
STRESS_DIR_NAME = "stress"


def train_recommendation() -> dict:
    work_dir = artifact_dir(RECOMMENDATION_DIR_NAME)
    rec_pull.run(work_dir)
    rec_prepare.run(work_dir)
    return rec_train.run(work_dir)


def train_stress() -> dict:
    work_dir = artifact_dir(STRESS_DIR_NAME)
    stress_pull.run(work_dir)
    stress_prepare.run(work_dir)
    return stress_train.run(work_dir)
