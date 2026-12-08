"""Modelleri komut satırından eğitir (Flask'ın /train uçlarıyla aynı hat).

Kullanım (repo kökünde):
    python train.py               # iki model
    python train.py recommendation
    python train.py stress

Çalışan bir Flask servisi varsa yeni modelleri yüklemesi için /reload-model ve
/reload-stress-model çağrılmalıdır; /train uçları bunu kendisi yapar.
"""
import sys

import pipeline
from settings import InsufficientDataError

TARGETS = {
    "recommendation": pipeline.train_recommendation,
    "stress": pipeline.train_stress,
}


def main(argv: list[str]) -> int:
    names = argv or list(TARGETS)
    unknown = [n for n in names if n not in TARGETS]
    if unknown:
        print(f"Bilinmeyen model: {', '.join(unknown)}. Seçenekler: {', '.join(TARGETS)}")
        return 2

    exit_code = 0
    for name in names:
        print(f"=== {name} ===")
        try:
            print(TARGETS[name]())
        except InsufficientDataError as e:
            print(f"Eğitilemedi, yetersiz veri: {e}")
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
