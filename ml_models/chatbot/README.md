# WhatsApp ML Bot

Chatbot que usa un **modelo de machine learning** (TF-IDF + Regresión Logística, con scikit-learn) para clasificar la intención de cada mensaje y responder.

```
Usuario → Web de chat / WhatsApp / CLI
        → FastAPI (/chat o /webhook)
        → Modelo ML (intención + confianza)
        → Respuesta
```

## Demo desplegada

| Recurso | URL |
|---|---|
| 💬 Interfaz web de chat | <https://machine-learning-production-ca2acba2.up.railway.app/> |
| 📚 Swagger / docs | <https://machine-learning-production-ca2acba2.up.railway.app/docs> |
| ❤️ Healthcheck | <https://machine-learning-production-ca2acba2.up.railway.app/health> |
| 🧠 Info del modelo | <https://machine-learning-production-ca2acba2.up.railway.app/info> |
| 📲 Webhook de WhatsApp | <https://machine-learning-production-ca2acba2.up.railway.app/webhook> |

El servicio corre en **Railway** dentro de un único contenedor Docker que sirve la web, la API y el webhook. El modelo se entrena durante el build de la imagen.

## Estructura

```
app/
  main.py        API FastAPI (/, /health, /info, /chat y /webhook)
  model.py       entrenamiento y predicción del modelo
  nlp.py         normalización de texto
  whatsapp.py    envío de mensajes y validación de firma
  config.py      variables de entorno
  static/        interfaz web de chat (index.html, styles.css, app.js)
data/intents.json   intenciones, ejemplos de entrenamiento y respuestas  <- AQUÍ editas el bot
scripts/train.py    entrena y guarda el modelo
scripts/chat_cli.py chatear por terminal
tests/              pruebas del modelo y de la API
Dockerfile          imagen para Railway (entrena durante el build)
railway.json        builder, healthcheck y política de reinicio
```

## Etapa 0 · Instalación

Requiere Python 3.10 o superior.

```bash
cd ml_models/chatbot
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

## Etapa 1 · El modelo funcionando (sin WhatsApp)

```bash
python -m scripts.train      # entrena, muestra métricas y guarda models/intent_model.joblib
python -m scripts.chat_cli   # habla con el bot en la terminal
pytest                       # 23 pruebas: modelo, errores ortográficos, NLP y API
```

Debes ver la intención y la confianza de cada respuesta. Si la confianza es menor a `CONFIDENCE_THRESHOLD` (0.45), el bot responde con un mensaje de "no entendí".

> El dataset incluye **18 intenciones**, **~680 ejemplos** en lenguaje natural y **94 respuestas** alternativas. La exactitud ronda el **82 %** en el conjunto de prueba. Además, el bot tolera errores de ortografía, abreviaturas y mensajes informales mediante n-gramas de caracteres, un mapa de errores frecuentes y corrección por similitud.

## Etapa 2 · API y web local

```bash
uvicorn app.main:app --reload
```

- Interfaz web de chat: <http://127.0.0.1:8000/>
- Documentación interactiva: <http://127.0.0.1:8000/docs>
- Info del modelo: <http://127.0.0.1:8000/info>
- Prueba: `curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" -d '{"message":"a que hora abren"}'`

La interfaz es un centro de ayuda a pantalla completa con la identidad visual de **ANDINA**: logo corporativo, navegación lateral, panel de horarios y contacto, tarjetas de temas, preguntas sugeridas, indicador de escritura, intención detectada y porcentaje de confianza.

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

## Etapa 4 · Despliegue online en Railway

El chatbot ya está desplegado en <https://machine-learning-production-ca2acba2.up.railway.app/>.

| Parámetro | Valor |
|---|---|
| Proyecto | `believable-consideration` |
| Servicio | `Machine-Learning` |
| Directorio | `ml_models/chatbot/` |
| Puerto | `8000` / `${PORT}` |
| Healthcheck | `GET /health` |
| Build | `Dockerfile` (ejecuta `python -m scripts.train`) |

Para volver a desplegar desde la CLI:

```bash
npm i -g @railway/cli        # o instala el binario de Railway
railway login
cd ml_models/chatbot
railway link                 # elige proyecto, entorno y servicio
railway up -d
railway domain               # genera/consulta el dominio público
```

Variables recomendadas en Railway para WhatsApp: `WHATSAPP_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID`, `WHATSAPP_VERIFY_TOKEN` y `WHATSAPP_APP_SECRET`. No subas `.env` ni compartas tokens.

Con el dominio público, la Callback URL del webhook en Meta queda así:

```text
https://machine-learning-production-ca2acba2.up.railway.app/webhook
```

> La web y `/chat` funcionan sin credenciales de WhatsApp. Para enviar respuestas reales por WhatsApp sí se necesitan las variables de Meta.

## Etapa 5 · Mejorar el modelo

- Agrega frases reales de tus usuarios a `examples` en `data/intents.json` y crea nuevas intenciones con su `tag` y `responses`.
- Reentrena con `python -m scripts.train` y revisa las métricas.
- Ajusta `CONFIDENCE_THRESHOLD`: más alto = más prudente (más "no entendí"), más bajo = responde más pero se equivoca más.
- Siguientes pasos naturales: guardar los mensajes `no_entendido` para etiquetarlos, memoria de conversación, y una base de datos de historial.
