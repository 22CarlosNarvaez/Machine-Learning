# 🧠 Machine Learning — De la ingesta de datos al despliegue en la nube

Repositorio de trabajo del trimestre con **dos proyectos desplegados y funcionando**:

- 🏠 **Regresión lineal**: estimador del precio de viviendas, expuesto como API REST y consumido por una web estática en **Railway** (📅 **26 de noviembre de 2026**).
- 🩺 **Random forest**: sistema de diagnóstico clínico con 34 variables, servido como app **Streamlit Cloud** (📅 **27 de noviembre de 2026**).

> 🔄 **Última actualización del README:** 27 de noviembre de 2026.  
> 🐙 Repositorio: <https://github.com/22CarlosNarvaez/Machine-Learning> · rama `master`.

---

## 📌 Enlaces desplegados (fijados / pinned)

| Proyecto | Plataforma | 📅 Fecha de despliegue | 🔗 Enlace público | Estado |
|---|---|---|---|---|
| 🏠 **Frontend — Tasador de viviendas** | Railway | **26 de noviembre de 2026** | <https://frontend-production-c05c3d55.up.railway.app/> | ✅ HTTP 200 |
| ⚙️ **Backend — API de tasación** | Railway | **26 de noviembre de 2026** | <https://backend-production-6fde794d.up.railway.app/> | ✅ HTTP 200 |
| 📚 **Documentación interactiva (FastAPI)** | Railway | **26 de noviembre de 2026** | <https://backend-production-6fde794d.up.railway.app/docs> | ✅ HTTP 200 |
| 🩺 **App Streamlit — Diagnóstico clínico** | Streamlit Community Cloud | **27 de noviembre de 2026** (15:33 UTC) | <https://random-forest-diagnostico.streamlit.app/> | ✅ En producción |

### 🔎 Verificación rápida de los enlaces

```bash
curl -s -o /dev/null -w 'frontend %{http_code}\n' https://frontend-production-c05c3d55.up.railway.app/
curl -s -o /dev/null -w 'backend  %{http_code}\n' https://backend-production-6fde794d.up.railway.app/
curl -s -o /dev/null -w 'docs     %{http_code}\n' https://backend-production-6fde794d.up.railway.app/docs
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
10. [Contenedores Docker](#10-contenedores-docker)
11. [Puesta en marcha local](#11-puesta-en-marcha-local)
12. [Validación y pruebas](#12-validación-y-pruebas)
13. [Decisiones de diseño](#13-decisiones-de-diseño)
14. [Limitaciones y próximos pasos](#14-limitaciones-y-próximos-pasos)

---

## 1. Visión general

El repositorio contiene **dos pipelines independientes** que comparten la filosofía de separar datos, modelo, servicio y presentación:

| Proyecto | Objetivo | Modelo | Servicio | Despliegue |
|---|---|---|---|---|
| 🏠 Regresión lineal | Tasar viviendas según superficie | `LinearRegression` (scikit-learn) | FastAPI + HTML/CSS/JS | 🚂 Railway (2 servicios) |
| 🩺 Random forest | Predecir enfermedad a partir de 34 variables clínicas | `RandomForestClassifier` | Streamlit | ☁️ Streamlit Community Cloud |

Cada capa puede ejecutarse por separado. La API y el frontend de la regresión se empaquetan en **imágenes Docker distintas**; la app de random forest se despliega directamente desde GitHub sin contenedores propios.

---

## 2. Arquitectura

### 🗺️ Mapa global de ambos pipelines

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

    XLSX --> N1
    CSV --> N2
    APIEXT --> N3
    WEB --> N4

    GH[(🐙 GitHub · master)] -->|webhook| RAILWAY[🚂 Railway · Docker]
    RAILWAY --> FASTAPI
    RAILWAY --> UI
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
cd "/home/carlos/Escritorio/Trimestre 3/Machine Learning"
.venv/bin/streamlit run ml_models/random_forest/3.Predecir_enfermedad.py
# → http://localhost:8501
```

> En servidores o SSH añade `--server.headless true`.  
> 🔗 Producción: <https://random-forest-diagnostico.streamlit.app/>

---

## 10. Contenedores Docker

| Servicio | Ruta | Base | Puerto por defecto | Comando |
|---|---|---|---:|---|
| ⚙️ API | `ml_models/linear_regression/backend/Dockerfile` | `python:3.12-slim` | `8001` | `uvicorn main:app --host 0.0.0.0 --port ${PORT:-8001}` |
| 🖥️ Web | `ml_models/linear_regression/frontend/Dockerfile` | `python:3.12-slim` | `8001` | `python -m http.server ${PORT:-8001} --bind 0.0.0.0` |

Ambos declaran `EXPOSE 8001` y respetan `PORT`:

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

## 11. Puesta en marcha local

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
python -m http.server 8001 --bind 0.0.0.0
```

Abre <http://localhost:8001> y apunta la API a `http://localhost:8000`.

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
cd "/home/carlos/Escritorio/Trimestre 3/Machine Learning"
.venv/bin/pip install -r ml_models/random_forest/requirements.txt
.venv/bin/python ml_models/random_forest/2.Entrenar_modelo.py   # opcional: ya existe el PKL
.venv/bin/streamlit run ml_models/random_forest/3.Predecir_enfermedad.py
```

---

## 12. Validación y pruebas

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

---

## 13. Decisiones de diseño

1. 💾 **Artefactos versionados.** `linear_model.joblib` y `modelo_random_forest_ampliado.pkl` viajan en el repo: arranque determinista, sin entrenamiento en producción.
2. 🧩 **Separación de capas.** Ingesta, entrenamiento, API y UI evolucionan de forma independiente.
3. ⚡ **Caché de modelo.** `lru_cache` reduce latencia en la API.
4. 🌐 **CORS abierto.** Necesario porque la UI y la API están en dominios distintos de Railway.
5. 🔌 **Puerto configurable.** `${PORT:-8001}` unifica local y entorno administrado.
6. 🪶 **Frontend sin build step.** HTML/CSS/JS servidos con `http.server`.
7. 📍 **Rutas explícitas.** `BASE_DIR / "data" / ...` y `BASE_DIR / "models" / ...` funcionan sin importar el directorio actual.
8. ✍️ **Commits en inglés.** Convención consistente, p. ej. `Fix random forest requirements for Streamlit deployment`.
9. 🚀 **Despliegues aislados.** El alta de Streamlit Cloud no modificó los Dockerfiles ni los servicios de Railway.

---

## 14. Limitaciones y próximos pasos

- 📉 El conjunto de entrenamiento de la regresión está embebido en `train.py`, no derivado de `data_load/`.
- 🧪 No hay suite `pytest`; la validación es manual con `curl` y comprobaciones directas.
- 🎚️ El frontend limita la entrada a ocho valores predefinidos.
- ⚠️ Los cuadernos usan SMOTE sobre una variable categórica con fines didácticos.
- 🔜 Mejoras posibles: pipeline reproducible, CI con métricas, split train/test, MLflow y `docker compose`.
- 🧹 El log de Streamlit avisa de que `use_container_width` será removido; se eligió **no cambiar el código** para preservar la lógica original.

---

## 📝 Resumen

Este repositorio cubre dos recorridos completos:

- 🏠 **Ingesta → regresión lineal → API FastAPI → web → Docker → Railway** (📅 26 nov 2026).
- 🩺 **Generación de dataset → random forest → app Streamlit → Streamlit Cloud** (📅 27 nov 2026).

Cada capa está documentada, es ejecutable por separado y conserva una configuración compatible con desarrollo local y despliegue administrado.

**🔗 Enlaces fijados:**

- <https://frontend-production-c05c3d55.up.railway.app/>
- <https://backend-production-6fde794d.up.railway.app/>
- <https://backend-production-6fde794d.up.railway.app/docs>
- <https://random-forest-diagnostico.streamlit.app/>
