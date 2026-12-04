# 🧠 Machine Learning — De la ingesta de datos al despliegue en la nube

Repositorio de trabajo del trimestre con **cuatro proyectos de machine learning**:

- 🏠 **Regresión lineal**: estimador del precio de viviendas, expuesto como API REST y consumido por una web estática en **Railway**.
- 🩺 **Random forest**: clasificador demostrativo de condiciones a partir de 34 variables sintéticas, servido como app **Streamlit Cloud**.
- 👁️ **Visión por computador**: detector de rostros Haar Cascade, ejecutable desde un cuaderno de Python o en el navegador, con frontend desplegado en **Railway**.
- 💬 **Chatbot**: clasificador de intenciones con TF-IDF y regresión logística, con interfaz web de chat, API REST y, opcionalmente, WhatsApp.

> Los despliegues públicos documentados corresponden a regresión lineal, random forest, visión por computador y el chatbot. El chatbot está desplegado en **Railway** con su interfaz web y su API.

> 🔄 **Última actualización del README:** 4 de diciembre de 2026.
> 🐙 Repositorio: <https://github.com/22CarlosNarvaez/Machine-Learning> · rama `master`.

---

## 📌 Enlaces desplegados (fijados / pinned)

| Proyecto | Plataforma | 📅 Fecha de despliegue | 🔗 Enlace público | Estado |
|---|---|---|---|---|
| 🏠 **Frontend — Tasador de viviendas** | Railway | **26 de noviembre de 2026** | <https://frontend-production-c05c3d55.up.railway.app/> | ✅ HTTP 200 |
| ⚙️ **Backend — API de tasación** | Railway | **26 de noviembre de 2026** | <https://backend-production-6fde794d.up.railway.app/> | ✅ HTTP 200 |
| 📚 **Documentación interactiva (FastAPI)** | Railway | **26 de noviembre de 2026** | <https://backend-production-6fde794d.up.railway.app/docs> | ✅ HTTP 200 |
| 🩺 **App Streamlit — Diagnóstico clínico** | Streamlit Community Cloud | **27 de noviembre de 2026** (15:33 UTC) | <https://random-forest-diagnostico.streamlit.app/> | ✅ En producción |
| 👁️ **Detector de rostros — Visión por computador** | Railway | **3 de diciembre de 2026** | <https://computer-vision-production-e51d65a0.up.railway.app/> | ✅ HTTP 200 |
| 💬 **Chatbot — Interfaz web de chat** | Railway | **4 de diciembre de 2026** | <https://machine-learning-production-ca2acba2.up.railway.app/> | ✅ HTTP 200 |
| 📚 **Chatbot — API y Swagger** | Railway | **4 de diciembre de 2026** | <https://machine-learning-production-ca2acba2.up.railway.app/docs> | ✅ HTTP 200 |

### 🔗 Lista rápida de enlaces

```text
🏠 Frontend tasador      https://frontend-production-c05c3d55.up.railway.app/
⚙️ Backend API           https://backend-production-6fde794d.up.railway.app/
📚 Swagger / docs        https://backend-production-6fde794d.up.railway.app/docs
🩺 Streamlit diagnóstico https://random-forest-diagnostico.streamlit.app/
👁️ Detector de rostros   https://computer-vision-production-e51d65a0.up.railway.app/
💬 Chatbot web           https://machine-learning-production-ca2acba2.up.railway.app/
📚 Chatbot API / docs    https://machine-learning-production-ca2acba2.up.railway.app/docs
```

### 🔎 Verificación rápida de los enlaces

```bash
curl -s -o /dev/null -w 'frontend %{http_code}\n' https://frontend-production-c05c3d55.up.railway.app/
curl -s -o /dev/null -w 'backend  %{http_code}\n' https://backend-production-6fde794d.up.railway.app/
curl -s -o /dev/null -w 'docs     %{http_code}\n' https://backend-production-6fde794d.up.railway.app/docs
curl -s -o /dev/null -w 'vision   %{http_code}\n' https://computer-vision-production-e51d65a0.up.railway.app/
curl -s -o /dev/null -w 'chatbot  %{http_code}\n' https://machine-learning-production-ca2acba2.up.railway.app/
curl -s -o /dev/null -w 'bot docs %{http_code}\n' https://machine-learning-production-ca2acba2.up.railway.app/docs
curl -s -X POST https://machine-learning-production-ca2acba2.up.railway.app/chat \
  -H 'Content-Type: application/json' -d '{"message":"a que hora abren"}'
```

> 💡 La URL de Streamlit pasa por el flujo de autenticación de Streamlit Cloud; ábrela en el navegador para usar la app.

---

## 🗂️ Índice

1. [Visión general](#1-visión-general)
2. [Arquitectura](#2-arquitectura)
3. [Estructura del repositorio](#3-estructura-del-repositorio)
4. [Despliegues: fechas y configuración](#4-despliegues-fechas-y-configuración)
5. [Capa 1 — Ingesta y preparación de datos](#5-capa-1--ingesta-y-preparación-de-datos)
6. [Capa 2 — Modelo de regresión lineal](#6-capa-2--modelo-de-regresión-lineal)
7. [Capa 3 — API de inferencia](#7-capa-3--api-de-inferencia)
8. [Capa 4 — Interfaz web del tasador](#8-capa-4--interfaz-web-del-tasador)
9. [Capa 5 — Random forest y Streamlit](#9-capa-5--random-forest-y-streamlit)
10. [Modelo 3 — Visión por computador](#10-modelo-3--visión-por-computador)
11. [Modelo 4 — Chatbot de intenciones](#11-modelo-4--chatbot-de-intenciones)
12. [Contenedores Docker](#12-contenedores-docker)
13. [Puesta en marcha local](#13-puesta-en-marcha-local)
14. [Validación y pruebas](#14-validación-y-pruebas)
15. [Decisiones de diseño](#15-decisiones-de-diseño)
16. [Limitaciones y próximos pasos](#16-limitaciones-y-próximos-pasos)
17. [Prueba rápida de los cuatro modelos](#17-prueba-rápida-de-los-cuatro-modelos)

---

## 1. Visión general

El repositorio contiene **cuatro modelos/pipelines** con enfoques distintos:

| Proyecto | Objetivo | Modelo | Servicio | Despliegue |
|---|---|---|---|---|
| 🏠 Regresión lineal | Tasar viviendas según superficie | `LinearRegression` (scikit-learn) | FastAPI + HTML/CSS/JS | 🚂 Railway (2 servicios) |
| 🩺 Random forest | Clasificar una condición a partir de 34 variables sintéticas | `RandomForestClassifier` | Streamlit | ☁️ Streamlit Community Cloud |
| 👁️ Visión por computador | Detectar rostros en imágenes o video | Haar Cascade (OpenCV en notebook; implementación JS en navegador) | Cuaderno Jupyter o frontend estático | 🚂 Railway (frontend) |
| 💬 Chatbot | Clasificar la intención de mensajes y elegir una respuesta | TF-IDF + `LogisticRegression` (scikit-learn) | CLI + FastAPI + web de chat; integración opcional con WhatsApp Cloud API | 🚂 Railway (1 servicio) |

Cada proyecto se ejecuta por separado. La regresión tiene API y frontend en contenedores distintos; random forest usa Streamlit; visión por computador procesa en el navegador (desplegado en Railway) o en Jupyter; el chatbot sirve su interfaz web, su API y el webhook de WhatsApp desde un único contenedor en Railway, y también puede usarse por terminal.

---

## 2. Arquitectura

### 🗺️ Mapa global de los cuatro modelos

```mermaid
flowchart TB
    subgraph DATOS[📊 Capa de datos]
        XLSX[(dataset_ventas.xlsx)]
        CSV[(dataset_ventas.csv)]
        APIEXT[(Rick and Morty API)]
        WEB[(books.toscrape.com)]
        RFCSV[(dataset_medico_ampliado.csv)]
    end

    subgraph LOAD[📓 data_load/ — ingesta exploratoria]
        N1[1.load_excel.ipynb]
        N2[2.load_csv.ipynb]
        N3[3.load_api.ipynb]
        N4[4.load_webscraping.ipynb]
    end

    subgraph LR[🏠 linear_regression/ — Railway]
        TRAIN[train.py] --> JOBLIB[(linear_model.joblib)]
        JOBLIB --> FASTAPI[FastAPI · main.py]
        UI[index.html + app.js] -->|POST /calcular-precio| FASTAPI
        FASTAPI -->|JSON · precio COP| UI
    end

    subgraph RF[🩺 random_forest/ — Streamlit Cloud]
        CREATE[1.Crear_dataset.py] --> RFCSV
        RFCSV --> ENT[2.Entrenar_modelo.py]
        ENT --> PKL[(modelo_random_forest_ampliado.pkl)]
        PKL --> ST[3.Predecir_enfermedad.py]
    end

    subgraph CV[👁️ computer_vision/ — Railway, navegador o Jupyter]
        CASCADE[(Haar Cascade XML)] --> CVJS[haar.js + Web Worker]
        CVJS --> CVUI[frontend: imagen o cámara]
        CASCADE --> CVNB[main.ipynb + OpenCV]
    end

    subgraph BOT[💬 chatbot/ — Railway, CLI o API]
        INTENTS[intents.json] --> TRAINBOT[scripts/train.py]
        TRAINBOT --> BOTMODEL[(intent_model.joblib)]
        BOTMODEL --> CHATCLI[scripts/chat_cli.py]
        BOTMODEL --> BOTAPI[FastAPI: /chat y /webhook]
        BOTUI[app/static: chat web] -->|POST /chat| BOTAPI
        BOTAPI --> META[WhatsApp Cloud API opcional]
    end

    XLSX --> N1
    CSV --> N2
    APIEXT --> N3
    WEB --> N4

    GH[(🐙 GitHub · master)] -->|webhook| RAILWAY[🚂 Railway · Docker]
    RAILWAY --> FASTAPI
    RAILWAY --> UI
    RAILWAY --> BOTAPI
    RAILWAY --> BOTUI
    GH -->|deploy app| CLOUD[☁️ Streamlit Cloud]
    CLOUD --> ST
```

### 🔄 Flujo de una predicción de vivienda

1. El usuario elige una superficie en m² en el navegador.
2. `app.js` valida el valor y envía `POST /calcular-precio` al backend de Railway.
3. FastAPI valida el cuerpo con Pydantic (`metros_cuadrados > 0`).
4. `obtener_modelo()` carga el artefacto `joblib` una sola vez y lo cachea.
5. El modelo devuelve el precio estimado en COP.
6. El frontend formatea el resultado, lo anima y actualiza el gráfico comparativo.

### 🔄 Flujo de un diagnóstico clínico

1. El usuario completa 34 variables clínicas en el formulario de Streamlit.
2. `3.Predecir_enfermedad.py` carga el `.pkl` desde `models/` usando una ruta absoluta basada en `__file__`.
3. El modelo devuelve la clase predicha y las probabilidades por enfermedad.
4. La app muestra diagnóstico, nivel de urgencia, confianza, gráfico de probabilidades y recomendación.

---

## 3. Estructura del repositorio

```text
Machine-Learning/
├── README.md                                   # 📖 Esta documentación
├── .gitignore                                  # 🚫 Excluye .venv, cachés, secretos
│
├── data_load/                                  # 📊 Capa 1 — ingesta exploratoria
│   ├── 1.load_excel.ipynb                      # Excel → limpieza y codificación
│   ├── 2.load_csv.ipynb                        # CSV → limpieza y escalado
│   ├── 3.load_api.ipynb                        # API REST → characters.csv
│   ├── 4.load_webscraping.ipynb                # Scraping → libros.csv
│   └── data/
│       ├── characters.csv                      # 20 filas · 12 columnas
│       ├── dataset_ventas.csv                  # 1000 filas · 7 columnas
│       ├── dataset_ventas.xlsx                 # 1000 filas · 7 columnas
│       └── web_scraping_libros.csv             # 880 filas · 4 columnas
│
├── ml_models/
│   ├── linear_regression/                      # 🏠 Proyecto 1 — Railway
│   │   ├── backend/
│   │   │   ├── Dockerfile                      # 🐳 Imagen API · puerto 8001
│   │   │   ├── main.py                         # ⚙️ FastAPI + CORS + caché
│   │   │   ├── train.py                        # 🧮 Entrenamiento
│   │   │   ├── requirements.txt                # 📦 Dependencias API
│   │   │   └── model/
│   │   │       └── linear_model.joblib         # 💾 Artefacto versionado
│   │   └── frontend/
│   │       ├── Dockerfile                      # 🐳 Imagen web · puerto 8001
│   │       ├── index.html                      # 🖥️ Estructura y accesibilidad
│   │       ├── styles.css                      # 🎨 Diseño responsive
│   │       ├── app.js                          # 🔌 Lógica y consumo de API
│   │       └── requirements.txt                # 📦 Dependencias del frontend
│   │
│   └── random_forest/                          # 🩺 Proyecto 2 — Streamlit Cloud
│       ├── 1.Crear_dataset.py                  # 🧬 Genera el CSV (5000 × 35)
│       ├── 2.Entrenar_modelo.py                 # 🌲 Entrena y guarda el PKL
│       ├── 3.Predecir_enfermedad.py             # 🚀 Entrypoint de Streamlit
│       ├── requirements.txt                    # 📦 Dependencias de la app
│       ├── data/
│       │   └── dataset_medico_ampliado.csv     # 5000 filas · 35 columnas
│       └── models/
│           └── modelo_random_forest_ampliado.pkl  # 💾 RandomForestClassifier · 34 features
│
├── computer_vision/                            # 👁️ Proyecto 3 — detección facial Haar
│   ├── main.ipynb                              # Experimento original con OpenCV
│   ├── faces.webp                              # Imagen usada por el cuaderno
│   ├── haarcascade_frontalface_default.xml     # Clasificador Haar
│   └── frontend/                               # Aplicación estática desplegada en Railway
│       ├── index.html / styles.css / app.js    # Interfaz, imagen y cámara
│       ├── haar.js / haar-worker.js            # Detector JS y procesamiento en worker
│       ├── assets/                             # XML, imagen de ejemplo y cuaderno
│       ├── server.py                           # Servidor estático con MIME correctos
│       └── Dockerfile                          # Imagen de despliegue en Railway
│
└── chatbot/                                    # 💬 Proyecto 4 — Railway
    ├── app/
    │   ├── main.py                             # ⚙️ FastAPI: /health, /chat, /info y /webhook
    │   ├── model.py                            # 🧠 Pipeline TF-IDF + regresión logística
    │   ├── nlp.py                              # 🧹 Normalización de texto
    │   ├── whatsapp.py                         # 📲 Cliente de WhatsApp Cloud API
    │   ├── config.py                           # 🔧 Rutas y variables de entorno
    │   └── static/                             # 🖥️ Interfaz web de chat (HTML/CSS/JS)
    ├── data/intents.json                       # Intenciones, ejemplos y respuestas
    ├── models/intent_model.joblib              # Pipeline entrenado
    ├── scripts/train.py                        # Entrenamiento y evaluación
    ├── scripts/chat_cli.py                     # Conversación interactiva por terminal
    ├── tests/                                  # Pruebas del modelo y de la API
    ├── Dockerfile                              # 🐳 Imagen de despliegue en Railway
    ├── railway.json                            # 🚂 Build Docker y healthcheck
    ├── requirements.txt
    ├── .env.example                            # Plantilla de configuración, sin secretos
    └── README.md                               # Detalles de integración y despliegue
```

---

## 4. Despliegues: fechas y configuración

### 🚂 4.1 Regresión lineal en Railway — 📅 26 de noviembre de 2026

| Servicio | Imagen | Puerto | Enlace |
|---|---|---:|---|
| ⚙️ Backend (API) | `backend/Dockerfile` | `8001` / `${PORT}` | <https://backend-production-6fde794d.up.railway.app/> |
| 🖥️ Frontend (web) | `frontend/Dockerfile` | `8001` / `${PORT}` | <https://frontend-production-c05c3d55.up.railway.app/> |
| 📚 Swagger UI | generada por FastAPI | — | <https://backend-production-6fde794d.up.railway.app/docs> |

- El frontend apunta al backend desplegado mediante `return "https://backend-production-6fde794d.up.railway.app"` en `app.js`.
- Ambos contenedores declaran `EXPOSE 8001` y usan `--port ${PORT:-8001}`, por lo que respetan el `PORT` inyectado por Railway.
- ✅ **Los servicios de Railway no se modificaron durante el despliegue de Streamlit.**

### ☁️ 4.2 Random forest en Streamlit Cloud — 📅 27 de noviembre de 2026

| Parámetro | Valor |
|---|---|
| Repositorio | `22CarlosNarvaez/Machine-Learning` |
| Rama | `master` |
| Archivo principal | `ml_models/random_forest/3.Predecir_enfermedad.py` |
| Dependencias | `ml_models/random_forest/requirements.txt` |
| Python en la nube | `3.14.10` |
| Dominio | <https://random-forest-diagnostico.streamlit.app/> |
| Commit desplegado | `86d9ebd` — *Fix random forest requirements for Streamlit deployment* |

**Evidencia del despliegue (logs de Streamlit Cloud, 27 nov 2026):**

```text
[15:32:58] 🚀 Starting up repository: 'machine-learning', branch: 'master',
            main module: 'ml_models/random_forest/3.Predecir_enfermedad.py'
[15:33:15] 📦 Processed dependencies!
[15:33:17] Uvicorn server started on :::8501
```

> 📝 Se corrigió `sckikit-learn` → `scikit-learn` y se añadió `joblib` en `requirements.txt`; sin ese cambio Streamlit Cloud no podía construir el entorno. La app pasó pruebas reales en producción: el botón **“Realizar Diagnóstico Integral”** devolvió `Gripe Estacional` con `30.5%` de confianza y su gráfico de probabilidades.

### 👁️ 4.3 Visión por computador en Railway — 📅 3 de diciembre de 2026

| Parámetro | Valor |
|---|---|
| Proyecto Railway | `comfortable-recreation` |
| Servicio | `computer-vision` |
| Directorio desplegado | `ml_models/computer_vision/frontend/` |
| Imagen | `python:3.12-slim` + `Dockerfile` |
| Servidor | `server.py` (`ThreadingHTTPServer`, respeta `${PORT}`) |
| Dominio | <https://computer-vision-production-e51d65a0.up.railway.app/> |

- El sitio es **100 % estático**: el detector Haar se ejecuta en el navegador y las imágenes no se envían a ningún servidor.
- `server.py` registra los tipos MIME que faltan en `python:*-slim` (`.webp`, `.ipynb`, `.js`, `.css`, `.xml`, `.ico`); sin ese ajuste el botón **Usar imagen de ejemplo** rechazaba el archivo.
- ✅ Verificado en producción: la imagen de ejemplo detecta **6 rostros** en ~916 ms, sin errores en consola y con todos los recursos en HTTP 200.

### 💬 4.4 Chatbot en Railway — 📅 4 de diciembre de 2026

| Parámetro | Valor |
|---|---|
| Proyecto Railway | `believable-consideration` |
| Servicio | `Machine-Learning` (reutilizado; tenía un despliegue fallido y detenido) |
| Directorio desplegado | `ml_models/chatbot/` |
| Imagen | `python:3.12-slim` + `Dockerfile` |
| Entrenamiento | `python -m scripts.train` durante el build |
| Puerto | `8000` / `${PORT}` |
| Healthcheck | `GET /health` |
| Dominio | <https://machine-learning-production-ca2acba2.up.railway.app/> |

- Un solo contenedor sirve la **interfaz web de chat** (`/`), la **API** (`/chat`, `/info`), la **documentación interactiva** (`/docs`) y el **webhook** de WhatsApp (`/webhook`).
- La interfaz es un **centro de ayuda a pantalla completa** con identidad visual **ANDINA**, logo corporativo, navegación lateral, panel de horarios/contacto, tarjetas de temas, preguntas sugeridas, indicador de escritura, intención detectada y porcentaje de confianza.
- El modelo cubre **18 intenciones** y ~680 ejemplos en lenguaje natural (servicios, citas, pagos, garantías, soporte, envíos, facturación, promociones y charla general), con **94 respuestas** alternativas y tolerancia a errores ortográficos.
- El modelo se entrena dentro de la imagen para que use exactamente la versión de `scikit-learn` instalada y el contenedor arranque listo.
- ✅ Verificado en producción: `/health` y `/info` responden `200`; `POST /chat` clasifica correctamente horarios, precios y asesor; los mensajes desconocidos caen en `no_entendido`; `/`, `/docs`, `/static/styles.css` y `/static/app.js` responden `200`.

```bash
curl -s https://machine-learning-production-ca2acba2.up.railway.app/health
curl -s https://machine-learning-production-ca2acba2.up.railway.app/info
curl -s -X POST https://machine-learning-production-ca2acba2.up.railway.app/chat \
  -H 'Content-Type: application/json' -d '{"message":"a que hora abren"}'
```

> 📲 El webhook de WhatsApp queda expuesto, pero **enviar respuestas reales requiere** `WHATSAPP_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID` y `WHATSAPP_VERIFY_TOKEN` configurados en Railway y en Meta. La web y `/chat` funcionan sin esas credenciales.

---

## 5. Capa 1 — Ingesta y preparación de datos

Los cuadernos de `data_load/` son una **bitácora exploratoria** de técnicas de carga y preparación. Cada uno parte de una fuente distinta.

| Cuaderno | Fuente | Salida | Técnicas principales |
|---|---|---|---|
| `1.load_excel.ipynb` | `dataset_ventas.xlsx` | `DataFrame` | `read_excel`, nulos, duplicados, `LabelEncoder`, `get_dummies`, `MinMaxScaler`, `StandardScaler`, SMOTE |
| `2.load_csv.ipynb` | `dataset_ventas.csv` | `DataFrame` | `read_csv`, limpieza, codificación categórica, normalización, SMOTE |
| `3.load_api.ipynb` | Rick and Morty REST API | `characters.csv` | `requests.get`, paginación con `info.next`, `raise_for_status`, exportación UTF-8-SIG |
| `4.load_webscraping.ipynb` | `books.toscrape.com` | `web_scraping_libros.csv` | `requests` + `BeautifulSoup`, `article.product_pod`, mapeo `One…Five → 1…5` |

### 📊 Datasets incluidos

| Archivo | Filas | Columnas | Uso |
|---|---:|---|---|
| `dataset_ventas.xlsx` / `.csv` | 1000 | `fecha, ciudad, categoria, producto, cantidad, precio_unitario, total_venta` | Ejercicios de limpieza y escalado |
| `characters.csv` | 20 | `id, name, status, species, ...` | Resultado de la ingesta desde API |
| `web_scraping_libros.csv` | 880 | `nombre, precio, disponibilidad, calificacion` | Resultado del scraping |
| `dataset_medico_ampliado.csv` | 5000 | 34 predictoras + `diagnostico` | Entrenamiento del random forest |

> **Nota:** los cuadernos son demostrativos y no alimentan directamente los modelos de producción; cada modelo tiene su propio pipeline reproducible.

---

## 6. Capa 2 — Modelo de regresión lineal

### 🧮 Entrenamiento

`train.py` entrena un `LinearRegression` de scikit-learn con pares **superficie (m²) → precio (COP)**:

| Superficie (m²) | Precio (COP) |
|---:|---:|
| 70 | 420.000.000 |
| 80 | 800.000.000 |
| 90 | 1.700.000.000 |
| 110 | 1.900.000.000 |
| 120 | 2.500.000.000 |
| 130 | 3.000.000.000 |
| 140 | 3.500.000.000 |
| 150 | 4.000.000.000 |

```python
model = LinearRegression()
model.fit(x, y)
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_PATH)
```

### 💾 Artefacto y comportamiento

| Métrica | Valor |
|---|---:|
| Coeficiente (pendiente) | `42.959.660,30` COP / m² |
| Intercepto | `-2.551.762.208,07` COP |
| R² sobre entrenamiento | `0,9769` |
| Estimación para 100 m² | `1.744.203.821,66` COP |

El artefacto `backend/model/linear_model.joblib` está versionado: **el contenedor no entrena en el arranque**.

---

## 7. Capa 3 — API de inferencia

Implementada en `backend/main.py` con FastAPI.

| Método | Ruta | Descripción | Respuesta |
|---|---|---|---|
| `GET` | `/` | Información y disponibilidad del modelo | `{ mensaje, endpoint, ejemplo_body, modelo_disponible }` |
| `POST` | `/calcular-precio` | Estima el precio para una superficie | `{ metros_cuadrados, precio_estimado, moneda }` |
| `GET` | `/docs` | Documentación interactiva (Swagger) | HTML |

### 📦 Contrato

```json
// Request
{ "metros_cuadrados": 100 }

// Response 200
{
  "metros_cuadrados": 100.0,
  "precio_estimado": 1744203821.66,
  "moneda": "COP"
}
```

- ✅ **Validación:** Pydantic rechaza valores `<= 0` con HTTP `422`.
- 🌐 **CORS:** `allow_origins=["*"]`, necesario porque UI y API están en dominios distintos.
- ⚡ **Carga cacheada:** `@lru_cache(maxsize=1)` evita releer el `.joblib`.
- 🛡️ **Degradación controlada:** sin artefacto responde `503` con mensaje accionable.

---

## 8. Capa 4 — Interfaz web del tasador

Frontend estático sin frameworks: `index.html`, `styles.css`, `app.js`.

- 🎯 **Presets** de 70 a 150 m² alineados con el entrenamiento.
- ✅ **Validación client-side** accesible (`aria-invalid`, `role="alert"`).
- 🔧 **Endpoint configurable** con `localStorage` (`tasador.apiBaseUrl`), apuntando por defecto a Railway.
- ⏱️ **Manejo de errores:** timeout de 10 s con `AbortController` y mensajes para `503`, red y respuestas inválidas.
- 💰 **Presentación:** formato COP con `Intl.NumberFormat("es-CO")`, animación y marcador SVG.
- ♿ **Accesibilidad y responsive.**

🔗 Producción: <https://frontend-production-c05c3d55.up.railway.app/>

---

## 9. Capa 5 — Random forest y Streamlit

### 🌲 Pipeline en tres pasos

| Script | Responsabilidad | Ruta explícita usada |
|---|---|---|
| `1.Crear_dataset.py` | Genera 5000 registros sintéticos con semilla `42` | `BASE_DIR / "data" / "dataset_medico_ampliado.csv"` |
| `2.Entrenar_modelo.py` | Lee el CSV, entrena `RandomForestClassifier` (34 features) | `BASE_DIR / "data" / ...` → `BASE_DIR / "models" / "modelo_random_forest_ampliado.pkl"` |
| `3.Predecir_enfermedad.py` | App Streamlit: formulario, predicción, probabilidades y recomendación | `BASE_DIR / "models" / "modelo_random_forest_ampliado.pkl"` |

> 📌 `BASE_DIR = Path(__file__).resolve().parent` → `.../ml_models/random_forest`.  
> No se usan alias `DATA_DIR` ni `MODEL_DIR`: las rutas están escritas literalmente con `data/` y `models/` para que funcionen desde cualquier directorio de ejecución.

### 🧬 Artefactos

| Archivo | Tamaño | Detalle |
|---|---:|---|
| `data/dataset_medico_ampliado.csv` | 440.516 bytes | 5000 filas × 35 columnas (34 predictoras + `diagnostico`) |
| `models/modelo_random_forest_ampliado.pkl` | 998.641 bytes | `RandomForestClassifier`, 34 `feature_names_in_` |

### 📦 Dependencias (`requirements.txt`)

```text
numpy
pandas
scikit-learn
joblib
streamlit
plotly
```

### 🚀 Ejecución local

```bash
cd ml_models/random_forest
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run 3.Predecir_enfermedad.py
# → http://localhost:8501
```

> En servidores o SSH añade `--server.headless true`.  
> 🔗 Producción: <https://random-forest-diagnostico.streamlit.app/>

> ⚠️ Este es un ejercicio educativo entrenado con datos sintéticos, no una herramienta clínica. No debe usarse para diagnosticar ni decidir tratamientos.

---

## 10. Modelo 3 — Computer Vision

Detecta rostros frontales en imágenes o video mediante un clasificador **Haar Cascade** ya entrenado (`haarcascade_frontalface_default.xml`). No se entrena un modelo nuevo en este proyecto. Hay dos formas de probarlo:

1. **Frontend web** — implementación JavaScript del detector, **desplegada en Railway**: <https://computer-vision-production-e51d65a0.up.railway.app/>. No hay API ni paquetes Python en el cliente; las imágenes y el video se procesan en el dispositivo.
2. **Cuaderno Jupyter** — experimento original que usa OpenCV, `CascadeClassifier` y `detectMultiScale` con `faces.webp`.

### 🧱 Arquitectura y carpetas

```text
ml_models/computer_vision/
├── main.ipynb                              # Experimento Python/OpenCV
├── faces.webp                              # Imagen que usa el notebook
├── haarcascade_frontalface_default.xml     # Modelo Haar preentrenado
└── frontend/
    ├── index.html                          # UI de imagen y cámara
    ├── styles.css                          # Estilos responsive
    ├── app.js                              # Interacción, cámara y resultados
    ├── haar.js                             # Carga del XML y detector en JavaScript
    ├── haar-worker.js                      # Detección fuera del hilo principal
    ├── assets/
    │   ├── haarcascade_frontalface_default.xml
    │   ├── ejemplo.webp                    # Imagen para una primera prueba
    │   └── main.ipynb                      # Copia del cuaderno para consultarlo
    └── Dockerfile                           # Servidor estático opcional
```

El frontend descarga el XML desde `assets/`, crea el detector y delega el cálculo al Web Worker para no bloquear la interfaz. Permite cargar una imagen, usar `ejemplo.webp` o activar la cámara; dibuja rectángulos sobre los rostros detectados. La cámara requiere `localhost` o HTTPS. El XML duplicado en `frontend/assets/` permite servir la aplicación de forma independiente.

### ▶️ Probar el frontend (sin instalación de ML)

Desde la raíz del repositorio:

```bash
cd ml_models/computer_vision/frontend
python3 server.py
# Abrir http://localhost:8001
```

En producción no hace falta ejecutar nada: abre directamente
<https://computer-vision-production-e51d65a0.up.railway.app/>.

No abras `index.html` con `file://`: el navegador necesita HTTP para cargar el XML y el Web Worker. Pulsa **Usar imagen de ejemplo** para probar sin cámara, o carga una imagen propia.

### ▶️ Probar el cuaderno Python/OpenCV

```bash
cd ml_models/computer_vision
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install opencv-python matplotlib notebook
jupyter notebook main.ipynb
```

Ejecuta las celdas en orden. El notebook busca `faces.webp` en la carpeta actual, por eso el comando se ejecuta desde `ml_models/computer_vision`.

---

## 11. Modelo 4 — Chatbot de intenciones

Clasifica el texto de entrada y escoge una respuesta asociada a la intención. El pipeline combina TF-IDF de palabras (unigramas/bigramas) y caracteres (n-gramas 2–4) con `LogisticRegression`. La normalización de texto y los ejemplos están en `app/nlp.py` y `data/intents.json`.

La interfaz usa la identidad corporativa **ANDINA** y el asistente se llama **Andi**. El diseño incluye logo empresarial, navegación lateral, panel de horarios y contacto, tarjetas de temas y preguntas sugeridas.

El dataset cubre **18 intenciones** (saludo, despedida, agradecimiento, horarios, precios, ubicación, asesor, ayuda, identidad, servicios, citas, pagos, garantía, soporte, envíos, facturación, promociones y charla general) con **~680 ejemplos** escritos en lenguaje natural y **94 respuestas** alternativas.

La tolerancia a errores ortográficos combina tres capas: n-gramas de caracteres en el TF-IDF, un mapa de errores/abreviaturas frecuentes (`ola` → `hola`, `nesesito` → `necesito`, `orario` → `horario`) y corrección por similitud contra el vocabulario del dataset. Además, el entrenamiento genera variantes sintéticas con errores para robustecer el modelo. Si la confianza está bajo `CONFIDENCE_THRESHOLD` (por defecto `0.45`), responde con el fallback `no_entendido`.

### 🧱 Arquitectura y carpetas

```text
ml_models/chatbot/
├── app/
│   ├── main.py           # FastAPI: /, /health, /info, /chat y webhook de Meta
│   ├── model.py          # Dataset de intents, pipeline, entrenamiento y predicción
│   ├── nlp.py            # Normalización compartida entre entrenamiento e inferencia
│   ├── whatsapp.py       # Validación de firma y envío/lectura de mensajes
│   ├── config.py         # Rutas del proyecto, umbral y variables de entorno
│   └── static/           # Interfaz web: index.html, styles.css y app.js
├── data/intents.json     # Intenciones, ejemplos de entrenamiento y respuestas
├── models/               # Artefacto joblib generado por el entrenamiento
├── scripts/
│   ├── train.py          # Entrena/evalúa y guarda intent_model.joblib
│   └── chat_cli.py       # Prueba interactiva sin WhatsApp ni API
├── tests/                # test_model.py + test_api.py
├── Dockerfile            # Imagen para Railway (entrena dentro del build)
├── railway.json          # Builder, healthcheck y política de reinicio
├── requirements.txt
├── .env.example          # Variables documentadas; no contiene credenciales
└── README.md             # Pasos adicionales de configuración y despliegue
```

### 🌐 Demo desplegada

| Recurso | URL |
|---|---|
| 💬 Interfaz web de chat | <https://machine-learning-production-ca2acba2.up.railway.app/> |
| 📚 Swagger / docs | <https://machine-learning-production-ca2acba2.up.railway.app/docs> |
| ❤️ Healthcheck | <https://machine-learning-production-ca2acba2.up.railway.app/health> |
| 🧠 Info del modelo | <https://machine-learning-production-ca2acba2.up.railway.app/info> |

La interfaz consume `POST /chat` en el mismo origen y muestra la intención y la confianza de cada respuesta. El contenedor entrena el modelo durante el build, así que no depende de un artefacto versionado.

### ▶️ Entrenar y conversar desde la terminal (modo recomendado para empezar)

Los comandos del módulo se ejecutan **desde su carpeta**; así funcionan los imports `app` y `scripts`:

```bash
cd ml_models/chatbot
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m scripts.train          # evalúa y genera models/intent_model.joblib
python -m scripts.chat_cli       # conversa; escribe "salir" para terminar
```

El paso de entrenamiento debe completarse antes de iniciar el CLI. Para volver a entrenar después de editar `data/intents.json`, repite `python -m scripts.train`. Las métricas se imprimen en terminal; con pocos ejemplos por intención son orientativas, así que agrega frases variadas y representativas antes de evaluar el desempeño.

### ▶️ Probar la API local

Con el entorno virtual activado y el modelo ya entrenado, ejecuta desde `ml_models/chatbot`:

```bash
uvicorn app.main:app --reload --port 8000
```

En otra terminal, desde cualquier directorio:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"¿A qué hora abren?"}'
```

`/chat` devuelve la intención, la confianza y la respuesta. La interfaz web de chat queda en <http://127.0.0.1:8000/>, la información del modelo en `/info` y la documentación interactiva en <http://127.0.0.1:8000/docs>. Pruebas unitarias: ejecuta `pytest` desde `ml_models/chatbot` (23 pruebas: modelo, errores ortográficos, NLP y API).

### 📲 WhatsApp (opcional)

`/webhook` conecta la API con Meta Cloud API; requiere credenciales y una URL HTTPS accesible desde Meta. En local, copia `.env.example` a `.env`; en Railway, define `WHATSAPP_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID`, `WHATSAPP_VERIFY_TOKEN` y, recomendado, `WHATSAPP_APP_SECRET` como variables del servicio. No subas `.env` ni compartas tus tokens. La URL pública para configurar el webhook en Meta es <https://machine-learning-production-ca2acba2.up.railway.app/webhook>. Sigue la guía específica de [ml_models/chatbot/README.md](./ml_models/chatbot/README.md) para crearlo, verificarlo y enviar mensajes de prueba. La web, la conversación por terminal y el endpoint `/chat` no requieren WhatsApp.

---

## 12. Contenedores Docker

| Servicio | Ruta | Base | Puerto por defecto | Comando |
|---|---|---|---:|---|
| ⚙️ API | `ml_models/linear_regression/backend/Dockerfile` | `python:3.12-slim` | `8001` | `uvicorn main:app --host 0.0.0.0 --port ${PORT:-8001}` |
| 🖥️ Web | `ml_models/linear_regression/frontend/Dockerfile` | `python:3.12-slim` | `8001` | `python -m http.server ${PORT:-8001} --bind 0.0.0.0` |
| 💬 Chatbot | `ml_models/chatbot/Dockerfile` | `python:3.12-slim` | `8000` | `uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}` |

Todos declaran su puerto y respetan `PORT`:

- 🏠 Local: escuchan en `8001` sin configuración extra.
- 🚂 Railway: la plataforma inyecta `PORT` y el contenedor se adapta automáticamente.

```mermaid
flowchart LR
    DEV[💻 Desarrollo local] -->|git commit| LOCAL[✍️ Commit en inglés]
    LOCAL -->|git push origin master| GH[(🐙 GitHub)]
    GH -->|webhook| RAILWAY[🚂 Railway]
    RAILWAY -->|docker build| IMG[🐳 Imágenes backend + frontend]
    IMG --> PROD[🌐 API + Web en producción]
    GH -->|deploy| CLOUD[☁️ Streamlit Cloud]
```

---

## 13. Puesta en marcha local

### 🏠 A — Regresión lineal sin Docker

```bash
# Backend
cd ml_models/linear_regression/backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train.py                       # solo si falta el artefacto
uvicorn main:app --host 0.0.0.0 --port 8001
```

```bash
# Frontend (otra terminal)
cd ml_models/linear_regression/frontend
python -m http.server 8002 --bind 0.0.0.0
```

Abre <http://localhost:8002> y configura la URL base de la API como `http://localhost:8001`.

### 🐳 B — Regresión lineal con Docker

```bash
docker build -t tasador-backend -f ml_models/linear_regression/backend/Dockerfile ml_models/linear_regression/backend
docker run --rm -p 8001:8001 tasador-backend

docker build -t tasador-frontend -f ml_models/linear_regression/frontend/Dockerfile ml_models/linear_regression/frontend
docker run --rm -p 8002:8001 tasador-frontend

# Simular PORT inyectado
docker run --rm -p 8003:8002 -e PORT=8002 tasador-backend
```

### 🩺 C — Random forest

```bash
cd ml_models/random_forest
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python 2.Entrenar_modelo.py      # opcional: regenera models/modelo_random_forest_ampliado.pkl
streamlit run 3.Predecir_enfermedad.py
```

### 💬 D — Chatbot (local o Docker)

```bash
cd ml_models/chatbot
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.train
uvicorn app.main:app --reload --port 8000
# Interfaz web: http://127.0.0.1:8000/
# API:         http://127.0.0.1:8000/chat
# Docs:        http://127.0.0.1:8000/docs
```

```bash
# Docker (igual que en Railway)
docker build -t chatbot-ml ml_models/chatbot
docker run --rm -p 8000:8000 chatbot-ml
```

---

## 14. Validación y pruebas

### ✅ Regresión lineal

```bash
curl http://localhost:8001/
# → "modelo_disponible": true

curl -X POST http://localhost:8001/calcular-precio \
  -H 'Content-Type: application/json' -d '{"metros_cuadrados": 100}'
# → {"metros_cuadrados":100.0,"precio_estimado":1744203821.66,"moneda":"COP"}

curl -o /dev/null -w '%{http_code}' -X POST http://localhost:8001/calcular-precio \
  -H 'Content-Type: application/json' -d '{"metros_cuadrados": 0}'
# → 422
```

- [x] Sintaxis de `main.py` y `train.py`.
- [x] Carga del artefacto `linear_model.joblib`.
- [x] `GET /` y `POST /calcular-precio` correctos.
- [x] Validación (`422`) y CORS (`*`).
- [x] Frontend sirve `index.html`, `app.js` y `styles.css`.
- [x] Contenedores en `8001` respetando `PORT`.

### ✅ Random forest (20 comprobaciones en local + prueba en producción)

- [x] Estructura: 3 scripts + `data/` + `models/`.
- [x] Rutas literales con `data/` y `models/`, sin alias.
- [x] Scripts ejecutados desde `/tmp` → `BASE_DIR` resuelve bien.
- [x] CSV regenerado (5000 × 35) y restaurado byte por byte.
- [x] `.pkl` cargado como `RandomForestClassifier` con 34 features.
- [x] Predicción válida (`neumonia` en fila de prueba local; `Gripe Estacional` en la app desplegada).
- [x] Logs de Streamlit Cloud sin errores; solo aviso de `use_container_width`.

### ✅ Chatbot (23 pruebas + verificación en producción)

```bash
cd ml_models/chatbot
python -m pytest -q          # 16 passed
curl -s http://127.0.0.1:8000/health
```

```bash
BASE=https://machine-learning-production-ca2acba2.up.railway.app
curl -s "$BASE/health"
curl -s -X POST "$BASE/chat" -H 'Content-Type: application/json' \
  -d '{"message":"a que hora abren"}'
# → {"intent":"horarios","confidence":0.828,"reply":"Nuestro horario..."}
```

- [x] `GET /health` → `{"status":"ok","model_loaded":true}`.
- [x] `GET /info` lista las 18 intenciones y el umbral `0.45`.
- [x] `POST /chat` responde con intención, confianza y respuesta.
- [x] Mensajes desconocidos → `no_entendido`; mensajes vacíos → `422`.
- [x] `/`, `/docs` y los recursos estáticos responden `200`.
- [x] La imagen Docker entrena el modelo y arranca con el `PORT` inyectado.
- [x] Interfaz web verificada en producción: envía mensajes, muestra intención/confianza y reinicia la conversación.

---

## 15. Decisiones de diseño

1. 💾 **Artefactos versionados.** `linear_model.joblib` y `modelo_random_forest_ampliado.pkl` viajan en el repo: arranque determinista, sin entrenamiento en producción.
2. 🧩 **Separación de capas.** Ingesta, entrenamiento, API y UI evolucionan de forma independiente.
3. ⚡ **Caché de modelo.** `lru_cache` reduce latencia en la API.
4. 🌐 **CORS abierto.** Necesario porque la UI y la API están en dominios distintos de Railway.
5. 🔌 **Puerto configurable.** `${PORT:-8001}` unifica local y entorno administrado.
6. 🪶 **Frontend sin build step.** HTML/CSS/JS servidos con `server.py` (MIME explícitos) y desplegados como servicio independiente en Railway.
7. 📍 **Rutas explícitas.** `BASE_DIR / "data" / ...` y `BASE_DIR / "models" / ...` funcionan sin importar el directorio actual.
8. ✍️ **Commits en inglés.** Convención consistente, p. ej. `Fix random forest requirements for Streamlit deployment`.
9. 🚀 **Despliegues aislados.** El alta de Streamlit Cloud no modificó los Dockerfiles ni los servicios de Railway.

---

## 16. Limitaciones y próximos pasos

- 📉 El conjunto de entrenamiento de la regresión está embebido en `train.py`, no derivado de `data_load/`.
- 🧪 El chatbot sí incluye pruebas `pytest`; para regresión lineal, random forest y la interfaz de visión la validación se realiza con los comandos y comprobaciones de este README.
- 📲 El webhook de WhatsApp está desplegado, pero el envío real de mensajes requiere las credenciales de Meta (`WHATSAPP_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID` y `WHATSAPP_VERIFY_TOKEN`). Sin ellas, la web y `/chat` siguen siendo plenamente funcionales.
- 🎚️ El frontend limita la entrada a ocho valores predefinidos.
- ⚠️ Los cuadernos usan SMOTE sobre una variable categórica con fines didácticos.
- 🔜 Mejoras posibles: pipeline reproducible, CI con métricas, split train/test, MLflow y `docker compose`.
- 🧹 El log de Streamlit avisa de que `use_container_width` será removido; se eligió **no cambiar el código** para preservar la lógica original.

---

## 17. Prueba rápida de los cuatro modelos

| Proyecto | Comando o acción |
|---|---|
| Regresión lineal | Sigue [la puesta en marcha de la API](#13-puesta-en-marcha-local), luego envía un `POST /calcular-precio` como en [Validación y pruebas](#14-validación-y-pruebas). |
| Random forest | Desde `ml_models/random_forest`, instala `requirements.txt` en un entorno virtual y ejecuta `streamlit run 3.Predecir_enfermedad.py`. |
| Visión por computador | Abre <https://computer-vision-production-e51d65a0.up.railway.app/> y pulsa **Usar imagen de ejemplo** (o sirve `frontend/` con `python3 server.py` en local). |
| Chatbot | Abre <https://machine-learning-production-ca2acba2.up.railway.app/> o, en local, ejecuta `python -m scripts.train` y después `python -m scripts.chat_cli`. |

## 📝 Resumen

Este repositorio reúne cuatro modelos de ML y sus formas de prueba:

- 🏠 **Regresión lineal → API FastAPI → web → Docker → Railway**.
- 🩺 **Dataset sintético → random forest → app Streamlit → Streamlit Cloud**.
- 👁️ **Clasificador Haar → notebook OpenCV o frontend JavaScript → Docker → Railway**.
- 💬 **Intenciones → TF-IDF + regresión logística → web/CLI/API → Docker → Railway → WhatsApp opcional**.

Cada capa está documentada, es ejecutable por separado y conserva una configuración compatible con desarrollo local y despliegue administrado.

**🔗 Enlaces fijados:**

- <https://frontend-production-c05c3d55.up.railway.app/>
- <https://backend-production-6fde794d.up.railway.app/>
- <https://backend-production-6fde794d.up.railway.app/docs>
- <https://random-forest-diagnostico.streamlit.app/>
- <https://computer-vision-production-e51d65a0.up.railway.app/>
- <https://machine-learning-production-ca2acba2.up.railway.app/>
- <https://machine-learning-production-ca2acba2.up.railway.app/docs>
