"""Modelo de clasificacion de intenciones (machine learning).

Pipeline: TF-IDF (palabras + caracteres) -> Regresion Logistica.
Los n-gramas de caracteres hacen al modelo tolerante a errores de ortografia.
"""
import json
import random
from dataclasses import dataclass

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from app import config
from app.nlp import normalize

FALLBACK_INTENT = "no_entendido"


@dataclass
class Prediction:
    intent: str
    confidence: float
    reply: str


def load_intents(path=config.INTENTS_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_pipeline() -> Pipeline:
    features = FeatureUnion(
        [
            ("palabras", TfidfVectorizer(ngram_range=(1, 2), preprocessor=normalize)),
            (
                "caracteres",
                TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), preprocessor=normalize),
            ),
        ]
    )
    clf = LogisticRegression(C=10, max_iter=1000)
    return Pipeline([("features", features), ("clf", clf)])


def training_data(intents: dict):
    texts, labels = [], []
    for item in intents["intents"]:
        for example in item["examples"]:
            texts.append(example)
            labels.append(item["tag"])
    return texts, labels


def train(save: bool = True, evaluate: bool = True):
    intents = load_intents()
    texts, labels = training_data(intents)

    report = None
    if evaluate:
        x_tr, x_te, y_tr, y_te = train_test_split(
            texts, labels, test_size=0.25, random_state=42, stratify=labels
        )
        eval_model = build_pipeline().fit(x_tr, y_tr)
        report = classification_report(y_te, eval_model.predict(x_te), zero_division=0)

    model = build_pipeline().fit(texts, labels)  # modelo final con todos los datos
    if save:
        joblib.dump(model, config.MODEL_PATH)
    return model, report


class Chatbot:
    def __init__(self, threshold: float = config.CONFIDENCE_THRESHOLD):
        if not config.MODEL_PATH.exists():
            raise FileNotFoundError(
                "No existe el modelo entrenado. Ejecuta: python -m scripts.train"
            )
        self.model = joblib.load(config.MODEL_PATH)
        self.threshold = threshold
        intents = load_intents()
        self.responses = {i["tag"]: i["responses"] for i in intents["intents"]}
        self.fallback = intents["fallback"]

    def predict(self, message: str) -> Prediction:
        if not normalize(message):
            return Prediction(FALLBACK_INTENT, 0.0, random.choice(self.fallback))
        probs = self.model.predict_proba([message])[0]
        best = probs.argmax()
        intent, confidence = self.model.classes_[best], float(probs[best])
        if confidence < self.threshold:
            return Prediction(FALLBACK_INTENT, confidence, random.choice(self.fallback))
        return Prediction(intent, confidence, random.choice(self.responses[intent]))
