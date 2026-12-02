"""Entrena el modelo y lo guarda en models/intent_model.joblib.

Uso:  python -m scripts.train
"""
from app import config
from app.model import train


def main():
    _, report = train(save=True, evaluate=True)
    print("=== Evaluacion (25% de los datos como prueba) ===")
    print(report)
    print(f"Modelo guardado en: {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
