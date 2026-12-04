# Detector de rostros — front end estático

Interfaz web de `../main.ipynb`. Ejecuta el mismo clasificador Haar Cascade
directamente en el navegador: **no hay backend, ni API, ni dependencias Python**.

```text
frontend/
├── index.html                         # interfaz
├── styles.css                         # diseño responsive
├── app.js                             # UI, cámara y llamadas al detector
├── HaarFaceDetector / haar.js         # motor Haar puro en JavaScript
├── haar-worker.js                     # Web Worker (detección fuera del hilo principal)
├── assets/
│   ├── haarcascade_frontalface_default.xml  # el modelo del cuaderno
│   ├── ejemplo.webp                   # imagen de prueba
│   └── main.ipynb                     # cuaderno original, enlazado en el pie
├── server.py                          # servidor estático con MIME explícitos
└── Dockerfile                         # despliegue como sitio estático
```

## Características

- Dos modos: **imagen** (arrastrar/subir o imagen de ejemplo) y **cámara en vivo**.
- Parámetros del cuaderno: `scaleFactor`, `minNeighbors` y `minSize`.
- Resultados con número de rostros, rectángulos numerados, tiempo de inferencia,
  resolución y descarga del dibujo en PNG.
- Procesamiento 100 % local: las fotos y el video no salen del navegador.
- Enlace a `assets/main.ipynb` en el pie de la tarjeta.

## Probar en local

Los Web Workers y `fetch` no funcionan abriendo el HTML con `file://`, así que hay
que servir la carpeta por HTTP:

```bash
cd ml_models/computer_vision/frontend
python3 server.py
# → http://localhost:8001
```

`server.py` registra los tipos MIME que necesita el sitio (por ejemplo `.webp`),
que `python3 -m http.server` no reconoce en algunas imágenes de Python.

## Desplegar

Es un sitio estático: GitHub Pages, Netlify, Vercel, Railway (servicio estático)
o cualquier servidor que sirva archivos. Publica **toda la carpeta `frontend/`**
(incluidos `assets/` y los `.js`). El `Dockerfile` incluido ejecuta `server.py`,
que sirve el mismo contenido en el puerto indicado por `PORT` (por defecto `8001`)
y registra los MIME que `python:*-slim` no trae (por ejemplo `.webp`).

Despliegue actual en Railway:
<https://computer-vision-production-e51d65a0.up.railway.app/>

```bash
docker build -t detector-rostros-web .
docker run --rm -p 8001:8001 detector-rostros-web
```

La cámara requiere `localhost` o HTTPS.
