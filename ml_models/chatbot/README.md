# WhatsApp ML Bot

Chatbot para WhatsApp que usa un **modelo de machine learning** (TF-IDF + Regresión Logística, con scikit-learn) para clasificar la intención de cada mensaje y responder.

```
Usuario → WhatsApp → Meta Cloud API → /webhook (FastAPI) → Modelo ML → respuesta → WhatsApp
```

## Estructura

```
app/
  main.py        API FastAPI (/health, /chat, /webhook)
  model.py       entrenamiento y predicción del modelo
  nlp.py         normalización de texto
  whatsapp.py    envío de mensajes y validación de firma
  config.py      variables de entorno
data/intents.json   intenciones, ejemplos de entrenamiento y respuestas  <- AQUÍ editas el bot
scripts/train.py    entrena y guarda el modelo
scripts/chat_cli.py chatear por terminal
tests/              pruebas del modelo
```

## Etapa 0 · Instalación

Requiere Python 3.10 o superior.

```bash
unzip whatsapp-ml-bot.zip && cd whatsapp-ml-bot
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
git init
git add . && git commit -m "chore: initial project scaffold"
```

## Etapa 1 · El modelo funcionando (sin WhatsApp)

```bash
python -m scripts.train      # entrena, muestra métricas y guarda models/intent_model.joblib
python -m scripts.chat_cli   # habla con el bot en la terminal
pytest                       # pruebas
```

Debes ver la intención y la confianza de cada respuesta. Si la confianza es menor a `CONFIDENCE_THRESHOLD` (0.45), el bot responde con un mensaje de "no entendí".

> Las métricas iniciales son modestas (~60 % en el conjunto de prueba) porque solo hay ~10 ejemplos por intención. Es normal: la calidad sube agregando ejemplos reales a `data/intents.json` (Etapa 5).

## Etapa 2 · API local

```bash
uvicorn app.main:app --reload
```

- Documentación interactiva: http://127.0.0.1:8000/docs
- Prueba: `curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" -d '{"message":"a que hora abren"}'`

## Etapa 3 · Conectar WhatsApp (Meta Cloud API)

1. Entra a https://developers.facebook.com → **Crear app** → tipo **Empresa (Business)** → añade el producto **WhatsApp**.
2. En *WhatsApp → API Setup* obtienes un **número de prueba**, el **Phone number ID** y un **token temporal** (dura ~24 h). Cópialos al `.env` como `WHATSAPP_PHONE_NUMBER_ID` y `WHATSAPP_TOKEN`.
3. En la misma pantalla agrega tu propio número como **destinatario de prueba** y confírmalo con el código que te llega.
4. Define `WHATSAPP_VERIFY_TOKEN` en el `.env` (cualquier texto secreto tuyo).
5. Expón tu servidor local con un túnel (por ejemplo `ngrok http 8000`) y copia la URL https que te da.
6. En *WhatsApp → Configuration → Webhook*: Callback URL = `https://TU-URL/webhook`, Verify token = el de tu `.env`. Pulsa **Verify and save**.
7. En esa misma sección, suscríbete al campo **messages**.
8. Escríbele al número de prueba desde tu WhatsApp. El bot debe responder.

Nota: puedes responder libremente durante las 24 h siguientes al último mensaje del usuario; fuera de esa ventana WhatsApp exige plantillas aprobadas.

## Etapa 4 · Despliegue online (ejemplo con Render)

1. Sube el proyecto a GitHub (el `.env` y el modelo `.joblib` están ignorados a propósito).
2. En Render crea un **Web Service** desde tu repo:
   - Build command: `pip install -r requirements.txt && python -m scripts.train`
   - Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
3. Agrega las variables de entorno del `.env` en el panel de Render.
4. Cambia la Callback URL del webhook en Meta por la URL pública de Render.
5. Producción: genera un **token permanente** (usuario del sistema en Meta Business) y agrega `WHATSAPP_APP_SECRET` para que se valide la firma de cada mensaje.

## Etapa 5 · Mejorar el modelo

- Agrega frases reales de tus usuarios a `examples` en `data/intents.json` y crea nuevas intenciones con su `tag` y `responses`.
- Reentrena con `python -m scripts.train` y revisa las métricas.
- Ajusta `CONFIDENCE_THRESHOLD`: más alto = más prudente (más "no entendí"), más bajo = responde más pero se equivoca más.
- Siguientes pasos naturales: guardar los mensajes `no_entendido` para etiquetarlos, memoria de conversación, y una base de datos de historial.
