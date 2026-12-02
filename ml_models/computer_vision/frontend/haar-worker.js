/* Ejecuta el detector Haar fuera del hilo principal para no congelar la interfaz. */
importScripts("haar.js");

var cascade = null;

self.onmessage = function (event) {
  var message = event.data;

  if (message.type === "init") {
    fetch(message.url, { cache: "no-store" })
      .then(function (response) {
        if (!response.ok) {
          throw new Error("No se pudo cargar el modelo (HTTP " + response.status + ").");
        }
        return response.text();
      })
      .then(function (xml) {
        cascade = self.HaarFaceDetector.parseCascade(xml);
        self.postMessage({
          type: "ready",
          features: cascade.featureTotal,
          stages: cascade.stageThresholds.length,
        });
      })
      .catch(function (error) {
        self.postMessage({
          type: "fatal",
          message: error && error.message ? error.message : String(error),
        });
      });
    return;
  }

  if (message.type === "detect") {
    if (!cascade) {
      self.postMessage({
        type: "error",
        id: message.id,
        message: "El modelo aún no está listo.",
      });
      return;
    }

    try {
      var start = performance.now();
      var boxes = self.HaarFaceDetector.detectImageData(
        cascade,
        message.imageData,
        message.options
      );
      self.postMessage({
        type: "result",
        id: message.id,
        boxes: boxes,
        ms: performance.now() - start,
        width: message.imageData.width,
        height: message.imageData.height,
      });
    } catch (error) {
      self.postMessage({
        type: "error",
        id: message.id,
        message: error && error.message ? error.message : String(error),
      });
    }
  }
};
