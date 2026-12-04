"""Motor de respuestas naturales para que el chat se sienta humano.

En lugar de devolver siempre una de cinco frases fijas, el bot combina tres
piezas: una entrada conversacional (lead), el contenido principal (core) y un
cierre o pregunta de seguimiento (tail). Con decenas de leads, varias cores por
intención y decenas de cierres, se generan decenas de miles de respuestas
distintas sin sonar repetitivo.

Además evita repetir la última respuesta de la sesión y personaliza con el
nombre del usuario cuando lo conoce.
"""
from __future__ import annotations

import random
import re
from typing import Iterable, Optional

# Entradas neutrales que funcionan con casi cualquier intención.
GENERIC_LEADS = [
    "Claro que sí.",
    "Con mucho gusto.",
    "Con gusto te ayudo.",
    "Perfecto.",
    "Entiendo.",
    "De acuerdo.",
    "Muy bien.",
    "Gracias por escribirnos.",
    "Qué buena pregunta.",
    "Te cuento.",
    "Por supuesto.",
    "Sin problema.",
    "Claro.",
    "Con gusto.",
    "Dale.",
    "Vale.",
]

# Entradas que usan el nombre. Solo se usan cuando la sesión ya lo conoce.
NAME_LEADS = [
    "Claro, {name}.",
    "Con gusto, {name}.",
    "Perfecto, {name}.",
    "De acuerdo, {name}.",
    "Muy bien, {name}.",
    "Gracias por escribirme, {name}.",
    "Encantada, {name}.",
    "Aquí estoy, {name}.",
]

# Entradas con carga emocional según el tema.
INTENT_LEADS = {
    "saludo": [
        "¡Hola de nuevo!",
        "¡Qué gusto tenerte por aquí!",
        "¡Hola! Me alegra verte.",
        "¡Buenas!",
    ],
    "despedida": [
        "Gracias a ti por escribirnos.",
        "Fue un gusto atenderte.",
        "Un placer ayudarte.",
        "Gracias por tu visita.",
    ],
    "agradecimiento": [
        "¡Gracias a ti!",
        "Me alegra mucho.",
        "Es un placer.",
        "¡Qué amable!",
    ],
    "horarios": [
        "Claro, te cuento.",
        "Con gusto te explico.",
        "Te doy el detalle.",
    ],
    "precios": [
        "Con gusto te ayudo con eso.",
        "Te explico cómo funciona.",
        "Buena pregunta.",
    ],
    "ubicacion": [
        "Con gusto te ubico.",
        "Claro, te cuento.",
        "Te comparto la información.",
    ],
    "asesor": [
        "Claro que sí.",
        "Con gusto.",
        "Por supuesto.",
        "Entendido.",
    ],
    "ayuda": [
        "Claro, aquí estoy.",
        "Con gusto.",
        "Estoy para eso.",
    ],
    "identidad": [
        "Con gusto te cuento.",
        "Claro.",
        "Te explico.",
    ],
    "servicios": [
        "Con gusto te cuento.",
        "Claro.",
        "Te explico.",
    ],
    "cita": [
        "Perfecto.",
        "Claro, agendemos.",
        "Con gusto.",
        "Dale.",
    ],
    "pagos": [
        "Sin problema.",
        "Claro.",
        "Con gusto.",
    ],
    "garantia": [
        "Qué pena que te haya pasado.",
        "Vamos a revisarlo con calma.",
        "Entiendo tu preocupación.",
        "No te preocupes.",
    ],
    "soporte": [
        "Lamento mucho el inconveniente.",
        "Entiendo tu frustración.",
        "Vamos a resolverlo.",
        "No te preocupes.",
    ],
    "envio": [
        "Sí, claro.",
        "Con gusto.",
        "Te confirmo.",
    ],
    "factura": [
        "Claro que sí.",
        "Con gusto.",
        "Sin problema.",
    ],
    "promociones": [
        "¡Buenas noticias!",
        "Sí, tenemos.",
        "Con gusto te cuento.",
    ],
    "charla": [
        "Entiendo.",
        "Ya veo.",
        "Comprendo.",
        "Mmm.",
    ],
    "nombre": [
        "¡Mucho gusto!",
        "¡Qué gusto conocerte!",
        "¡Encantada!",
        "¡Hola!",
    ],
}

# Cierres suaves que pueden ir después de cualquier respuesta.
SOFT_CLOSERS = [
    "Quedo atenta a lo que necesites.",
    "Aquí sigo si necesitas algo más.",
    "Estoy para ayudarte.",
    "Cuando quieras seguimos.",
    "No dudes en escribirme.",
    "Para eso estoy.",
    "Seguimos cuando quieras.",
    "Cuenta conmigo.",
]

# Cierres y preguntas de seguimiento por tema. Se usan cuando la respuesta
# principal no termina en pregunta, para no encadenar dos preguntas.
INTENT_TAILS = {
    "saludo": [
        "¿En qué te ayudo hoy?",
        "Cuéntame qué necesitas.",
        "Estoy lista para ayudarte.",
        "¿Qué te gustaría saber?",
    ],
    "despedida": [
        "Aquí estaré cuando me necesites.",
        "Que tengas un excelente día.",
        "Te esperamos pronto.",
        "Cuídate mucho.",
    ],
    "agradecimiento": [
        "¿Algo más en lo que te ayude?",
        "Aquí estaré.",
        "Que tengas buen día.",
        "Cuando quieras, seguimos.",
    ],
    "horarios": [
        "¿Te ayudo a agendar una visita?",
        "Si quieres, te agendo una cita.",
        "Quedo atenta a tu mensaje.",
    ],
    "precios": [
        "¿Quieres que te pase con un asesor para la cotización?",
        "Cuéntame un poco más y te oriento.",
        "Sin compromiso.",
    ],
    "ubicacion": [
        "¿Necesitas indicaciones para llegar?",
        "También te atiendo de forma virtual.",
        "Quedo atenta.",
        "¿Te comparto el punto exacto?",
    ],
    "asesor": [
        "¿Prefieres que te llamen o te escriban por aquí?",
        "Mientras tanto, cuéntame un poco más.",
        "Ya mismo te atienden.",
        "Gracias por tu paciencia.",
    ],
    "ayuda": [
        "¿Con cuál te ayudo primero?",
        "Pregúntame con confianza.",
        "Estoy aquí para lo que necesites.",
        "Dime y lo revisamos.",
    ],
    "identidad": [
        "¿Y tú, cómo te llamas?",
        "¿En qué te puedo ayudar?",
        "Puedes pedirme lo que necesites.",
    ],
    "servicios": [
        "¿Te cuento el detalle de alguno?",
        "¿Qué necesita tu empresa?",
        "Te asesoro sin compromiso.",
    ],
    "cita": [
        "¿Qué día te queda mejor?",
        "Te confirmo apenas me digas.",
        "¿La prefieres virtual o presencial?",
    ],
    "pagos": [
        "¿Cuál te gustaría usar?",
        "Si necesitas factura, también te ayudo.",
        "Cualquier duda me dices.",
    ],
    "garantia": [
        "Cuéntame el caso y lo revisamos.",
        "¿Quieres que te pase con un asesor?",
        "Estoy para ayudarte.",
    ],
    "soporte": [
        "Cuéntame el error exacto y lo revisamos.",
        "¿Quieres que lo escale a soporte técnico?",
        "No te preocupes, lo solucionamos.",
    ],
    "envio": [
        "¿A qué ciudad sería?",
        "Te confirmo tiempo y costo.",
        "Quedo atenta.",
    ],
    "factura": [
        "¿A nombre de quién va la factura?",
        "Te acompaño en el proceso.",
        "Envíame el número de compra cuando puedas.",
    ],
    "promociones": [
        "¿Qué servicio te interesa?",
        "Te cuento cuál aplica.",
        "Aprovecha este mes.",
    ],
    "charla": [
        "¿Te ayudo con algo de la empresa?",
        "¿Qué necesitas saber?",
        "Aquí sigo para lo que necesites.",
        "Mejor te ayudo con lo que sí manejo.",
    ],
    "nombre": [
        "¿En qué te puedo ayudar, {name}?",
        "¿Qué necesitas hoy, {name}?",
        "Cuéntame, {name}.",
        "¿Con qué empezamos, {name}?",
    ],
}


# Intenciones cuyas respuestas ya abren la conversación por sí solas: agregar
# un "Claro que sí." delante sonaría artificial.
NO_LEAD = {"saludo", "despedida", "agradecimiento", "charla", "nombre"}


def _dedupe(items: Iterable[str]) -> list[str]:
    seen = set()
    result = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _tidy(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"([.!?])([A-ZÁÉÍÓÚÑ¡¿])", r"\1 \2", text)
    text = re.sub(r"\.{2,}", ".", text)
    return text


class ResponseComposer:
    """Compone respuestas variadas a partir de leads, cores y cierres."""

    def __init__(self, cores: dict[str, list[str]], fallback: list[str]):
        self.cores = cores
        self.fallback = fallback
        self.leads = {tag: _dedupe(items) for tag, items in INTENT_LEADS.items()}
        self.tails = {tag: _dedupe(items) for tag, items in INTENT_TAILS.items()}

    def _lead_pool(self, intent: str, name: Optional[str]) -> list[str]:
        pool = _dedupe(GENERIC_LEADS + self.leads.get(intent, []))
        if name:
            pool += [lead.format(name=name) for lead in NAME_LEADS]
        return pool

    def _tail_pool(self, intent: str, name: Optional[str], core_asks: bool) -> list[str]:
        if core_asks:
            # Evita dos preguntas seguidas: tras una pregunta solo cierres suaves.
            return list(SOFT_CLOSERS)
        pool = _dedupe(SOFT_CLOSERS + self.tails.get(intent, []))
        if name:
            pool = [tail.format(name=name) if "{name}" in tail else tail for tail in pool]
        else:
            pool = [tail for tail in pool if "{name}" not in tail]
        return pool

    def compose(
        self,
        intent: str,
        rng: Optional[random.Random] = None,
        name: Optional[str] = None,
        recent: Optional[list[str]] = None,
        attempts: int = 14,
    ) -> str:
        rng = rng or random
        cores = self.cores.get(intent) or self.fallback
        leads = self._lead_pool(intent, name)
        recent_set = set(recent or [])

        for _ in range(attempts):
            core = rng.choice(cores).strip()
            parts = []

            if intent not in NO_LEAD and rng.random() < 0.52:
                parts.append(rng.choice(leads))

            parts.append(core)

            core_asks = core.rstrip().endswith("?")
            tails = self._tail_pool(intent, name, core_asks)
            if tails and rng.random() < (0.72 if intent in {"despedida"} else 0.5):
                parts.append(rng.choice(tails))

            text = _tidy(" ".join(part for part in parts if part))
            if text and text not in recent_set:
                return text

        return _tidy(rng.choice(cores))

    @property
    def combination_count(self) -> int:
        """Cota de combinaciones distintas que puede generar el motor."""
        total = 0
        for intent, cores in self.cores.items():
            leads = 1 if intent in NO_LEAD else 1 + len(self._lead_pool(intent, name="Ana"))
            tails = 1 + len(SOFT_CLOSERS + self.tails.get(intent, []))
            total += leads * len(cores) * tails
        return total
