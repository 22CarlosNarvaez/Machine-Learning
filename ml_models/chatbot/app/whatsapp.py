"""Cliente minimo de la WhatsApp Cloud API (Meta)."""
import hashlib
import hmac
import logging

import httpx

from app import config

log = logging.getLogger("whatsapp")


def valid_signature(raw_body: bytes, signature_header: str | None) -> bool:
    """Verifica la firma X-Hub-Signature-256. Si no hay APP_SECRET, no valida."""
    if not config.WHATSAPP_APP_SECRET:
        return True
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    expected = hmac.new(
        config.WHATSAPP_APP_SECRET.encode(), raw_body, hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(expected, signature_header.removeprefix("sha256="))


def extract_text_messages(payload: dict) -> list[tuple[str, str]]:
    """Devuelve [(numero_remitente, texto)] de un webhook de WhatsApp."""
    found = []
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            for msg in change.get("value", {}).get("messages", []):
                if msg.get("type") == "text":
                    found.append((msg["from"], msg["text"]["body"]))
    return found


async def send_text(to: str, body: str) -> None:
    url = (
        f"https://graph.facebook.com/{config.GRAPH_API_VERSION}/"
        f"{config.WHATSAPP_PHONE_NUMBER_ID}/messages"
    )
    headers = {"Authorization": f"Bearer {config.WHATSAPP_TOKEN}"}
    data = {
        "messaging_product": "whatsapp",
        "to": to,
        "type": "text",
        "text": {"body": body},
    }
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.post(url, headers=headers, json=data)
    if resp.status_code >= 400:
        log.error("Error enviando mensaje: %s %s", resp.status_code, resp.text)
