"""Modelo de clasificación de intenciones (machine learning).

Pipeline: TF-IDF (palabras + caracteres) -> Regresión Logística.
Los n-gramas de caracteres y la corrección contra el vocabulario hacen al
modelo tolerante a errores de ortografía y a mensajes informales.
"""
import json
import random
import re
from dataclasses import dataclass

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from app import config
from app.nlp import build_vocabulary, correct_spelling, normalize
from app.responses import ResponseComposer
from app.session import SessionStore, extract_name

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


def _drop_h(word: str) -> str:
    index = word.find("h")
    return word[:index] + word[index + 1 :] if index > 0 else word


def _seseo(word: str) -> str:
    word = re.sub(r"c([ei])", r"s\1", word)
    return word.replace("z", "s")


def _qu_to_k(word: str) -> str:
    return word.replace("qu", "k")


def _swap_adjacent(word: str, rng: random.Random) -> str:
    if len(word) < 5:
        return word
    index = rng.randrange(1, len(word) - 1)
    return word[:index] + word[index + 1] + word[index] + word[index + 2 :]


def _delete_char(word: str, rng: random.Random) -> str:
    if len(word) < 5:
        return word
    index = rng.randrange(1, len(word) - 1)
    return word[:index] + word[index + 1 :]


def _double_letter(word: str, rng: random.Random) -> str:
    if len(word) < 5:
        return word
    index = rng.randrange(1, len(word) - 1)
    return word[:index] + word[index] * 2 + word[index:]


TYPO_OPERATIONS = (_drop_h, _seseo, _qu_to_k, _swap_adjacent, _delete_char, _double_letter)


def typo_variant(text: str, rng: random.Random) -> str:
    """Genera una variante con errores típicos de escritura rápida."""
    words = normalize(text).split()
    if not words:
        return text

    candidates = [i for i, word in enumerate(words) if len(word) >= 4]
    if not candidates:
        return text

    rng.shuffle(candidates)
    touches = min(len(candidates), max(1, round(len(words) * 0.35)))
    for index in candidates[:touches]:
        word = words[index]
        operations = list(TYPO_OPERATIONS)
        rng.shuffle(operations)
        for operation in operations:
            if operation in (_swap_adjacent, _delete_char, _double_letter):
                variant = operation(word, rng)
            else:
                variant = operation(word)
            if variant and variant != word:
                words[index] = variant
                break
    return " ".join(words)


def augment_examples(texts, labels, copies: int = 2, seed: int = 42):
    """Crea ejemplos sintéticos con errores para entrenar robustez ortográfica."""
    rng = random.Random(seed)
    extra_texts, extra_labels = [], []
    for text, label in zip(texts, labels):
        for _ in range(copies):
            variant = typo_variant(text, rng)
            if variant and variant != normalize(text):
                extra_texts.append(variant)
                extra_labels.append(label)
    return extra_texts, extra_labels


def train(save: bool = True, evaluate: bool = True):
    intents = load_intents()
    texts, labels = training_data(intents)

    report = None
    if evaluate:
        # La evaluación se hace con texto limpio, sin aumentación, para no inflar métricas.
        x_tr, x_te, y_tr, y_te = train_test_split(
            texts, labels, test_size=0.25, random_state=42, stratify=labels
        )
        eval_model = build_pipeline().fit(x_tr, y_tr)
        report = classification_report(y_te, eval_model.predict(x_te), zero_division=0)

    aug_texts, aug_labels = augment_examples(texts, labels)
    model = build_pipeline().fit(texts + aug_texts, labels + aug_labels)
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
        self.vocabulary = build_vocabulary(training_data(intents)[0])
        self.composer = ResponseComposer(self.responses, self.fallback)
        self.sessions = SessionStore()

    @property
    def reply_combinations(self) -> int:
        """Cantidad de respuestas distintas que puede construir el motor."""
        return self.composer.combination_count

    def _best_prediction(self, text: str):
        probs = self.model.predict_proba([text])[0]
        index = probs.argmax()
        return str(self.model.classes_[index]), float(probs[index])

    def classify(self, message: str) -> tuple[str, float]:
        """Devuelve la intención y la confianza, sin construir la respuesta."""
        if not normalize(message):
            return FALLBACK_INTENT, 0.0

        # Clasificamos el mensaje original y una versión con la ortografía
        # corregida; nos quedamos con la interpretación de mayor confianza.
        candidates = [message]
        corrected = correct_spelling(message, self.vocabulary)
        if corrected and corrected != normalize(message):
            candidates.append(corrected)

        intent, confidence = max(
            (self._best_prediction(candidate) for candidate in candidates),
            key=lambda prediction: prediction[1],
        )
        if confidence < self.threshold:
            return FALLBACK_INTENT, confidence
        return intent, confidence

    def predict(self, message: str, session_id: str | None = None) -> Prediction:
        """Clasifica y responde, opcionalmente con memoria de conversación."""
        intent, confidence = self.classify(message)

        if intent == FALLBACK_INTENT:
            return Prediction(FALLBACK_INTENT, confidence, self.composer.compose(FALLBACK_INTENT))

        state = self.sessions.get(session_id) if session_id else None
        if state is not None:
            name = extract_name(message)
            if name:
                state.name = name

        reply = self.composer.compose(
            intent,
            name=state.name if state else None,
            recent=state.recent_replies if state else None,
        )
        if state is not None:
            state.remember(intent, reply)
        return Prediction(intent, confidence, reply)
