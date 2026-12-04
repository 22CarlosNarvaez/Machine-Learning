"""API del chatbot de WhatsApp.

Ejecutar:  uvicorn app.main:app --reload
"""
import logging
import json
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import config
from app.model import Chatbot, train
from app.whatsapp import extract_text_messages, send_text, valid_signature

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("bot")

STATIC_DIR = Path(__file__).resolve().parent / "static"

# El modelo se entrena en el build de Docker. Si falta (por ejemplo en una
# ejecucion local limpia), se entrena al arrancar para que la API nunca quede
# caida por un artefacto ausente.
if not config.MODEL_PATH.exists():
    log.warning("Modelo no encontrado en %s; entrenando al arrancar...", config.MODEL_PATH)
    train(save=True, evaluate=False)

app = FastAPI(
    title="CHATIA · Asistente virtual",
    description=(
        "Sofía, la asistente virtual de CHATIA. Clasifica la intencion de cada "
        "mensaje con TF-IDF + regresion logistica, tolera errores ortograficos y "
        "construye respuestas naturales con memoria de conversacion."
    ),
    version="2.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
bot = Chatbot()


class ChatIn(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000, examples=["a que hora abren"])
    session_id: str | None = Field(
        default=None,
        max_length=120,
        examples=["web-123e4567"],
        description="Identificador para recordar el nombre y no repetir respuestas.",
    )


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}


@app.get("/info", tags=["modelo"])
def info():
    """Metadatos utiles del modelo y de las intenciones reconocidas."""
    return {
        "brand": "CHATIA",
        "assistant": "Sofía",
        "model": "TF-IDF (palabras + caracteres) + LogisticRegression",
        "typo_tolerant": True,
        "session_memory": True,
        "reply_combinations": bot.reply_combinations,
        "threshold": bot.threshold,
        "intents": sorted(bot.responses),
    }


@app.get("/", include_in_schema=False)
def index():
    """Interfaz web de chat incluida en el mismo servicio."""
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.post("/chat")
def chat(body: ChatIn):
    """Clasifica el mensaje y devuelve una respuesta natural."""
    p = bot.predict(body.message, session_id=body.session_id)
    return {"intent": p.intent, "confidence": round(p.confidence, 3), "reply": p.reply}


@app.get("/webhook")
def verify_webhook(
    mode: str = Query(None, alias="hub.mode"),
    token: str = Query(None, alias="hub.verify_token"),
    challenge: str = Query(None, alias="hub.challenge"),
):
    """Meta llama a este endpoint una vez para verificar tu webhook."""
    if mode == "subscribe" and token and token == config.WHATSAPP_VERIFY_TOKEN:
        return PlainTextResponse(challenge)
    raise HTTPException(status_code=403, detail="Verify token invalido")


async def handle_message(sender: str, text: str):
    p = bot.predict(text, session_id=sender)
    log.info("from=%s intent=%s conf=%.2f", sender, p.intent, p.confidence)
    await send_text(sender, p.reply)


@app.post("/webhook")
async def receive_webhook(request: Request, background: BackgroundTasks):
    """Meta envia aqui cada mensaje entrante. Responder 200 rapido es obligatorio."""
    raw = await request.body()
    if not valid_signature(raw, request.headers.get("X-Hub-Signature-256")):
        raise HTTPException(status_code=403, detail="Firma invalida")
    payload = json.loads(raw)
    for sender, text in extract_text_messages(payload):
        background.add_task(handle_message, sender, text)
    return {"status": "received"}
