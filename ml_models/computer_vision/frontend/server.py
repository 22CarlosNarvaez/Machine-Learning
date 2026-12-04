"""Servidor estático mínimo para el detector de rostros.

`python -m http.server` no reconoce algunos tipos MIME en la imagen
`python:*-slim` (por ejemplo `.webp` se sirve como `application/octet-stream`),
y el frontend rechaza el archivo de ejemplo por ese motivo. Aquí registramos
las extensiones que usa el sitio antes de arrancar el servidor.
"""

import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

MIME_TYPES = {
    ".webp": "image/webp",
    ".ipynb": "application/x-ipynb+json",
    ".js": "text/javascript",
    ".css": "text/css",
    ".xml": "application/xml",
    ".ico": "image/x-icon",
}


class StaticHandler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, **MIME_TYPES}


def main() -> None:
    port = int(os.environ.get("PORT", "8001"))
    server = ThreadingHTTPServer(("0.0.0.0", port), StaticHandler)
    print(f"Sirviendo detector de rostros en http://0.0.0.0:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
