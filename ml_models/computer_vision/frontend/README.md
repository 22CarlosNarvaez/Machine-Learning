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
python3 -m http.server 8001 --bind 0.0.0.0
# → http://localhost:8001
```

## Desplegar

Es un sitio estático: GitHub Pages, Netlify, Vercel, Railway (servicio estático)
o cualquier servidor que sirva archivos. Publica **toda la carpeta `frontend/`**
(incluidos `assets/` y los `.js`). El `Dockerfile` incluido sirve el mismo contenido
en el puerto `8001` (respeta `PORT` si la plataforma lo inyecta).

```bash
docker build -t detector-rostros-web .
docker run --rm -p 8001:8001 detector-rostros-web
```

La cámara requiere `localhost` o HTTPS.
