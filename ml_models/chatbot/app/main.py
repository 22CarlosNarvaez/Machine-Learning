"""API del chatbot de WhatsApp.

Ejecutar:  uvicorn app.main:app --reload
"""
import logging
import json

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from app import config
from app.model import Chatbot
from app.whatsapp import extract_text_messages, send_text, valid_signature

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("bot")

app = FastAPI(title="WhatsApp ML Bot")
bot = Chatbot()


class ChatIn(BaseModel):
    message: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
def chat(body: ChatIn):
    """Prueba el modelo por HTTP sin WhatsApp (Etapa 2)."""
    p = bot.predict(body.message)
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
    p = bot.predict(text)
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
