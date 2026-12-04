from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_index_serves_chat_ui():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "CHATIA" in response.text
    assert "Sofía" in response.text
    assert "Centro de ayuda" in response.text


def test_static_assets():
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_info_lists_intents():
    body = client.get("/info").json()
    assert body["threshold"] == 0.45
    assert body["brand"] == "CHATIA"
    assert body["assistant"] == "Sofía"
    assert body["reply_combinations"] > 10000
    assert "horarios" in body["intents"]
    assert "no_entendido" not in body["intents"]


def test_chat_returns_intent_and_reply():
    response = client.post("/chat", json={"message": "a que hora abren"})
    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "horarios"
    assert body["reply"]
    assert 0 <= body["confidence"] <= 1


def test_chat_fallback_for_unknown_message():
    response = client.post("/chat", json={"message": "xkcd qwerty zzzz"})
    assert response.status_code == 200
    assert response.json()["intent"] == "no_entendido"


def test_chat_rejects_empty_message():
    assert client.post("/chat", json={"message": ""}).status_code == 422
