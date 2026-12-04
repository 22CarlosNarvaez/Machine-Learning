import random

import pytest

from app import config
from app.model import Chatbot, train
from app.nlp import normalize
from app.responses import ResponseComposer
from app.session import extract_name


@pytest.fixture(scope="module")
def bot():
    if not config.MODEL_PATH.exists():
        train(save=True, evaluate=False)
    return Chatbot()


def test_normalize():
    assert normalize("  ¡Hola, ¿Cómo ESTÁS?! ") == "hola como estas"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("hola buenas", "saludo"),
        ("a q hora abren mañana", "horarios"),
        ("cuanto vale eso", "precios"),
        ("donde queda el local", "ubicacion"),
        ("quiero hablar con un asesor", "asesor"),
        ("muchas gracias", "agradecimiento"),
        ("me llamo carlos", "nombre"),
    ],
)
def test_intents(bot, text, expected):
    assert bot.predict(text).intent == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("ola, nesecito savr el orario", "horarios"),
        ("kuanto bale el serbicio", "precios"),
        ("nesesito un asesor", "asesor"),
        ("donde estan uvicados", "ubicacion"),
        ("kiero aser una devolusion", "garantia"),
        ("me manda la fatura", "factura"),
        ("no funsiona la app", "soporte"),
    ],
)
def test_typos(bot, text, expected):
    assert bot.predict(text).intent == expected


def test_fallback_on_nonsense(bot):
    assert bot.predict("xkcd qwerty zzzz").intent == "no_entendido"


def test_empty_message(bot):
    assert bot.predict("   ").intent == "no_entendido"
