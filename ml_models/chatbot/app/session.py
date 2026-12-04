"""Memoria de conversación por sesión.

Permite que el bot recuerde el nombre del usuario, no repita la misma respuesta
y adapte el saludo a quienes ya conversaron antes. Es memoria en proceso: si el
servicio se reinicia, las sesiones se reinician también, lo cual es aceptable
para un asistente informativo.
"""
from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional

# Patrones explícitos para no confundir el nombre con cualquier palabra.
NAME_PATTERNS = (
    re.compile(r"\bme llamo ([a-záéíóúüñ]{2,20})"),
    re.compile(r"\bmi nombre es ([a-záéíóúüñ]{2,20})"),
    re.compile(r"\bpuedes llamarme ([a-záéíóúüñ]{2,20})"),
    re.compile(r"\bllamame ([a-záéíóúüñ]{2,20})"),
    re.compile(r"\bte habla ([a-záéíóúüñ]{2,20})"),
    re.compile(r"\baqui habla ([a-záéíóúüñ]{2,20})"),
    re.compile(r"\bsoy ([a-záéíóúüñ]{2,20})"),
)

# Palabras que nunca deben tomarse como nombre propio.
NAME_STOPWORDS = {
    "cliente", "clienta", "nuevo", "nueva", "un", "una", "el", "la", "los",
    "las", "de", "del", "persona", "usuario", "usuaria", "interesado",
    "interesada", "quien", "que", "usted", "tu", "su", "yo", "aqui", "el",
    "ella", "muy", "solo", "todo", "nada", "claro", "si", "no", "bueno",
    "hola", "gracias", "por", "para", "con", "sin", "mas", "pero", "como",
    "cuando", "donde", "porque", "este", "esta", "esto", "eso", "esa", "ese",
}


def extract_name(text: str) -> Optional[str]:
    """Extrae un nombre propio de frases como 'me llamo carlos'."""
    lowered = text.lower()
    for pattern in NAME_PATTERNS:
        match = pattern.search(lowered)
        if not match:
            continue
        candidate = match.group(1)
        if candidate in NAME_STOPWORDS:
            continue
        return candidate.capitalize()
    return None


@dataclass
class SessionState:
    name: Optional[str] = None
    last_intent: Optional[str] = None
    turns: int = 0
    recent_replies: list[str] = field(default_factory=list)

    def remember(self, intent: str, reply: str) -> None:
        self.last_intent = intent
        self.turns += 1
        self.recent_replies.append(reply)
        if len(self.recent_replies) > 12:
            del self.recent_replies[0]


class SessionStore:
    """Sesiones en memoria con límite para no crecer sin control."""

    def __init__(self, max_sessions: int = 5000):
        self.max_sessions = max_sessions
        self._sessions: "OrderedDict[str, SessionState]" = OrderedDict()

    def get(self, session_id: str) -> SessionState:
        if session_id in self._sessions:
            self._sessions.move_to_end(session_id)
            return self._sessions[session_id]

        state = SessionState()
        self._sessions[session_id] = state
        if len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)
        return state

    def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
