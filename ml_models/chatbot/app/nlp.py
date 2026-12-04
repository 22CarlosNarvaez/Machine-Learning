"""Normalización de texto y corrección tolerante de errores ortográficos.

El clasificador usa n-gramas de caracteres, pero además corregimos palabras
desconocidas contra el vocabulario del propio dataset. Así el bot entiende
mensajes como "ola, nesecito savr el orario" sin necesidad de reglas rígidas.
"""
import re
import unicodedata
from difflib import get_close_matches

# Palabras españolas frecuentes que no siempre aparecen en los ejemplos.
# Evitan que la corrección "arregle" palabras válidas que el modelo no vio.
COMMON_WORDS = {
    "a", "al", "algo", "algun", "alguna", "algunas", "alguno", "algunos",
    "alla", "alli", "antes", "aqui", "asi", "aun", "ayer", "bien", "bueno",
    "cada", "casi", "como", "con", "contra", "cual", "cuales", "cuando",
    "cuanto", "de", "del", "desde", "donde", "dos", "el", "ella", "ellas",
    "ellos", "en", "entre", "era", "eres", "es", "esa", "ese", "eso", "esta",
    "estaba", "estado", "estan", "estar", "estas", "este", "esto", "estos",
    "fue", "gracias", "ha", "hasta", "hay", "la", "las", "le", "les", "lo",
    "los", "mas", "me", "mi", "mis", "mucho", "muy", "no", "nos", "o", "os",
    "otra", "otro", "para", "pero", "poco", "por", "porque", "que", "quien",
    "quienes", "se", "ser", "si", "sin", "sobre", "son", "su", "sus", "tal",
    "tambien", "te", "tiene", "tienen", "todo", "todos", "tu", "tus", "un",
    "una", "uno", "unos", "y", "ya", "yo", "favor", "hola", "buenas", "dias",
    "tardes", "noches", "senor", "senora", "senorita", "usted", "ustedes",
    "lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "sabados",
    "domingo", "domingos", "enero", "febrero", "marzo", "abril", "mayo",
    "junio", "julio", "agosto", "septiembre", "octubre", "noviembre",
    "diciembre", "hoy", "manana", "tarde", "noche", "semana", "mes", "ano",
    "hora", "horas", "minuto", "minutos", "dia", "dias", "aqui", "alla",
    "numero", "telefono", "correo", "email", "pagina", "web", "app",
    "servicio", "servicios", "producto", "productos", "empresa", "cliente",
    "clientes", "precio", "precios", "costo", "costos", "pago", "pagos",
    "factura", "facturas", "garantia", "soporte", "envio", "envios",
    "cita", "citas", "asesor", "asesores", "ayuda", "informacion", "duda",
    "pregunta", "respuesta", "problema", "error", "gracias", "porfa",
    "porfavor", "ok", "okay", "vale", "listo", "claro", "perfecto",
}


# Errores y abreviaturas frecuentes en español. Se aplican antes de comparar
# contra el vocabulario para que el modelo reciba la palabra correcta.
TYPO_MAP = {
    "ola": "hola", "olaa": "hola", "holaa": "hola", "olaas": "hola",
    "grasias": "gracias", "grasiass": "gracias", "grasia": "gracias",
    "adio": "adios", "asta": "hasta", "savados": "sabados",
    "orario": "horario", "orarios": "horarios", "ora": "hora",
    "nesecito": "necesito", "nesesito": "necesito", "nesesitamos": "necesitamos",
    "savr": "saber", "presio": "precio", "presios": "precios",
    "kuanto": "cuanto", "kanto": "cuanto", "bale": "vale", "balen": "valen",
    "uvicacion": "ubicacion", "uvicados": "ubicados", "ubicasion": "ubicacion",
    "direcsion": "direccion", "direcion": "direccion", "yego": "llego",
    "aseror": "asesor", "asesora": "asesor", "yamar": "llamar",
    "ayda": "ayuda", "ayada": "ayuda", "aser": "hacer",
    "kien": "quien", "kiero": "quiero", "kieres": "quieres",
    "yamas": "llamas", "yamo": "llamo", "servisios": "servicios",
    "servisio": "servicio", "sita": "cita", "sitas": "citas",
    "neki": "nequi", "fatura": "factura", "faktura": "factura",
    "faturas": "facturas", "conprovante": "comprobante",
    "funsiona": "funciona", "funcsiona": "funciona", "funiona": "funciona",
    "deskuento": "descuento", "deskuentos": "descuentos",
    "promosion": "promocion", "promosiones": "promociones",
    "q": "que", "k": "que", "xq": "porque", "pq": "porque",
    "xfa": "porfavor", "porfa": "porfavor", "bn": "bien",
    "tb": "tambien", "dnd": "donde", "kmo": "como", "salu2": "saludos",
}


def normalize(text: str) -> str:
    """Minúsculas, sin tildes, sin signos y con espacios simples."""
    text = text.lower().strip()
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def collapse_repeats(word: str) -> str:
    """Convierte 'holaaaa' en 'hola' sin tocar dobles letras válidas."""
    return re.sub(r"(.)\1{2,}", r"\1", word)


def build_vocabulary(texts, extra=None) -> set:
    """Vocabulario de palabras conocidas a partir de los ejemplos de entrenamiento."""
    vocabulary = set(COMMON_WORDS)
    if extra:
        vocabulary.update(normalize(word) for word in extra if word)
    for text in texts:
        vocabulary.update(
            token for token in normalize(text).split() if len(token) >= 3
        )
    return vocabulary


def correct_spelling(text: str, vocabulary: set, cutoff: float = 0.8) -> str:
    """Corrige palabras desconocidas por similitud con el vocabulario.

    Solo actúa sobre palabras que el modelo no conoce, así que no altera
    mensajes que ya están bien escritos.
    """
    if not vocabulary:
        return normalize(text)

    fixed = []
    for token in normalize(text).split():
        token = TYPO_MAP.get(token, token)

        if len(token) < 4 or token.isdigit() or token in vocabulary:
            fixed.append(token)
            continue

        candidate = collapse_repeats(token)
        if candidate in vocabulary:
            fixed.append(candidate)
            continue

        matches = get_close_matches(candidate, vocabulary, n=1, cutoff=cutoff)
        fixed.append(matches[0] if matches else candidate)
    return " ".join(fixed)
