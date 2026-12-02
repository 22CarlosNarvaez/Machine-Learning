(function () {
  "use strict";

  var CASCADE_URL = "assets/haarcascade_frontalface_default.xml";
  var MAX_DETECT_SIDE = 1280;
  var MAX_DISPLAY_SIDE = 1600;
  var MAX_BYTES = 12 * 1024 * 1024;
  var CAMERA_CAPTURE_WIDTH = 400;
  var CAMERA_INTERVAL_MS = 260;
  var CAMERA_MAX_FAILS = 3;

  /* ---------- Referencias del DOM ---------- */

  var tabs = Array.prototype.slice.call(document.querySelectorAll(".tab"));
  var panelImagen = document.getElementById("panel-imagen");
  var panelCamara = document.getElementById("panel-camara");

  var dropzone = document.getElementById("dropzone");
  var fileInput = document.getElementById("file-input");
  var exampleButton = document.getElementById("use-example");
  var exampleRow = document.getElementById("example-row");
  var stageImagen = document.getElementById("stage-imagen");
  var canvasImagen = document.getElementById("canvas-imagen");
  var loadingImagen = document.getElementById("loading-imagen");
  var badgeImagen = document.getElementById("badge-imagen");
  var accionesImagen = document.getElementById("acciones-imagen");
  var analizarButton = document.getElementById("analizar");
  var descargarButton = document.getElementById("descargar");
  var quitarButton = document.getElementById("quitar");

  var video = document.getElementById("video");
  var canvasCamara = document.getElementById("canvas-camara");
  var camaraPlaceholder = document.getElementById("camara-placeholder");
  var loadingCamara = document.getElementById("loading-camara");
  var badgeCamara = document.getElementById("badge-camara");
  var camaraButton = document.getElementById("btn-camara");
  var camaraButtonLabel = document.getElementById("btn-camara-label");

  var scaleFactorInput = document.getElementById("scale-factor");
  var minNeighborsInput = document.getElementById("min-neighbors");
  var minSizeInput = document.getElementById("min-size");
  var scaleFactorValue = document.getElementById("scale-factor-value");
  var minNeighborsValue = document.getElementById("min-neighbors-value");
  var minSizeValue = document.getElementById("min-size-value");
  var paramsSummary = document.getElementById("params-summary");

  var result = document.getElementById("result");
  var resultCount = document.getElementById("result-count");
  var resultStatus = document.getElementById("result-status");
  var resultTime = document.getElementById("result-time");
  var resultSize = document.getElementById("result-size");
  var resultParams = document.getElementById("result-params");
  var placeholder = document.getElementById("placeholder");
  var alertBox = document.getElementById("alert");

  var statusDot = document.getElementById("status-dot");
  var modelStatus = document.getElementById("model-status");

  /* ---------- Estado ---------- */

  var mode = "imagen";
  var modelReady = false;
  var modelLoading = false;
  var fallbackTried = false;
  var classifier = null;
  var worker = null;
  var nextRequestId = 1;
  var pending = Object.create(null);

  var imageState = null;
  var imageBoxes = [];
  var imageAnalyzing = false;
  var pendingAnalyze = false;
  var analyzeToken = 0;
  var paramTimer = null;

  var captureCanvas = document.createElement("canvas");
  var camera = {
    running: false,
    stream: null,
    loopId: null,
    timer: null,
    sending: false,
    fails: 0,
    boxes: [],
    width: 0,
    height: 0,
  };

  /* ---------- Utilidades ---------- */

  function showAlert(message) {
    alertBox.textContent = message;
    alertBox.hidden = false;
  }

  function clearAlert() {
    alertBox.textContent = "";
    alertBox.hidden = true;
  }

  function setStatus(state) {
    statusDot.classList.remove("is-checking", "is-offline");
    if (state === "checking") statusDot.classList.add("is-checking");
    if (state === "offline") statusDot.classList.add("is-offline");
  }

  function nextFrame() {
    return new Promise(function (resolve) {
      requestAnimationFrame(function () {
        requestAnimationFrame(resolve);
      });
    });
  }

  function getParams() {
    return {
      scaleFactor: Number(scaleFactorInput.value),
      minNeighbors: Number(minNeighborsInput.value),
      minSize: Number(minSizeInput.value),
    };
  }

  function syncParams() {
    var params = getParams();
    scaleFactorValue.textContent = params.scaleFactor.toFixed(2);
    minNeighborsValue.textContent = String(params.minNeighbors);
    minSizeValue.textContent = params.minSize + " px";
    paramsSummary.textContent =
      params.scaleFactor.toFixed(2) +
      " · " +
      params.minNeighbors +
      " · " +
      params.minSize +
      " px";
  }

  /* ---------- Carga del modelo ---------- */

  function onModelReady(info) {
    modelReady = true;
    modelLoading = false;
    setStatus("online");
    modelStatus.textContent =
      "Modelo listo · " + info.stages + " etapas · " + info.features + " features";
    analizarButton.disabled = false;
    camaraButton.disabled = false;

    if (pendingAnalyze && imageState && !imageAnalyzing) {
      pendingAnalyze = false;
      analyzeImage();
    }
  }

  function onModelError(message) {
    modelLoading = false;
    modelReady = false;
    setStatus("offline");
    modelStatus.textContent = "Modelo no disponible";
    analizarButton.disabled = true;
    camaraButton.disabled = true;
    showAlert("No se pudo cargar el modelo Haar Cascade: " + message);
  }

  function loadModelInMainThread() {
    if (typeof HaarFaceDetector === "undefined") {
      onModelError("falta el archivo haar.js.");
      return;
    }

    fetch(CASCADE_URL, { cache: "no-store" })
      .then(function (response) {
        if (!response.ok) {
          throw new Error("HTTP " + response.status + " al descargar el modelo.");
        }
        return response.text();
      })
      .then(function (xml) {
        classifier = HaarFaceDetector.parseCascade(xml);
        onModelReady({
          stages: classifier.stageThresholds.length,
          features: classifier.featureTotal,
        });
      })
      .catch(function (error) {
        onModelError(error && error.message ? error.message : String(error));
      });
  }

  function handleWorkerMessage(event) {
    var message = event.data;

    if (message.type === "ready") {
      onModelReady(message);
      return;
    }

    if (message.type === "fatal") {
      if (!fallbackTried) {
        fallbackTried = true;
        if (worker) {
          worker.terminate();
          worker = null;
        }
        loadModelInMainThread();
      } else {
        onModelError(message.message);
      }
      return;
    }

    if (message.type === "result" || message.type === "error") {
      var entry = pending[message.id];
      if (!entry) return;
      delete pending[message.id];

      if (message.type === "result") entry.resolve(message);
      else entry.reject(new Error(message.message));
    }
  }

  function initModel() {
    if (modelLoading || modelReady) return;
    modelLoading = true;
    setStatus("checking");

    try {
      worker = new Worker("haar-worker.js");
      worker.onmessage = handleWorkerMessage;
      worker.onerror = function () {
        if (modelReady || fallbackTried) return;
        fallbackTried = true;
        if (worker) {
          worker.terminate();
          worker = null;
        }
        loadModelInMainThread();
      };
      worker.postMessage({ type: "init", url: CASCADE_URL });
    } catch (error) {
      fallbackTried = true;
      loadModelInMainThread();
    }
  }

  /* ---------- Inferencia ---------- */

  function runDetection(imageData, options) {
    return new Promise(function (resolve, reject) {
      if (worker) {
        var id = nextRequestId++;
        pending[id] = { resolve: resolve, reject: reject };
        worker.postMessage({
          type: "detect",
          id: id,
          imageData: imageData,
          options: options,
        });
        return;
      }

      if (!classifier) {
        reject(new Error("El modelo aún no está listo."));
        return;
      }

      setTimeout(function () {
        if (!classifier) {
          reject(new Error("El modelo aún no está listo."));
          return;
        }
        try {
          var start = performance.now();
          var boxes = HaarFaceDetector.detectImageData(
            classifier,
            imageData,
            options
          );
          resolve({
            boxes: boxes,
            ms: performance.now() - start,
            width: imageData.width,
            height: imageData.height,
          });
        } catch (error) {
          reject(error);
        }
      }, 0);
    });
  }

  /* ---------- Dibujo ---------- */

  function drawBoxes(context, boxes, scaleX, scaleY) {
    if (!boxes || !boxes.length) return;

    var base = Math.min(context.canvas.width, context.canvas.height);
    var lineWidth = Math.max(2, base * 0.004);
    var labelSize = Math.max(11, base * 0.02);

    boxes.forEach(function (box, index) {
      var x = box.x * scaleX;
      var y = box.y * scaleY;
      var w = box.w * scaleX;
      var h = box.h * scaleY;

      context.save();
      context.fillStyle = "rgba(61, 220, 151, 0.16)";
      context.fillRect(x, y, w, h);
      context.shadowColor = "rgba(0, 0, 0, 0.55)";
      context.shadowBlur = 5;
      context.lineWidth = lineWidth;
      context.strokeStyle = "#3ddc97";
      context.strokeRect(x, y, w, h);
      context.restore();

      var label = String(index + 1);
      context.save();
      context.font = "700 " + labelSize + "px -apple-system, Segoe UI, Roboto, sans-serif";
      var padding = labelSize * 0.35;
      var textWidth = context.measureText(label).width;
      var tagW = textWidth + padding * 2;
      var tagH = labelSize + padding * 1.2;
      var tagX = Math.max(0, Math.min(x, context.canvas.width - tagW));
      var tagY = y - tagH < 0 ? y : y - tagH;

      context.fillStyle = "#3ddc97";
      context.fillRect(tagX, tagY, tagW, tagH);
      context.fillStyle = "#08331f";
      context.textBaseline = "top";
      context.fillText(label, tagX + padding, tagY + padding * 0.55);
      context.restore();
    });
  }

  function renderImage() {
    if (!imageState) return;

    var scale = Math.min(
      1,
      MAX_DISPLAY_SIDE / Math.max(imageState.width, imageState.height)
    );
    canvasImagen.width = Math.max(1, Math.round(imageState.width * scale));
    canvasImagen.height = Math.max(1, Math.round(imageState.height * scale));

    var context = canvasImagen.getContext("2d");
    context.clearRect(0, 0, canvasImagen.width, canvasImagen.height);
    context.drawImage(
      imageState.source,
      0,
      0,
      canvasImagen.width,
      canvasImagen.height
    );
    drawBoxes(context, imageBoxes, scale, scale);
  }

  function setBadge(badge, count) {
    if (!badge) return;
    badge.innerHTML =
      "<strong>" + count + "</strong> rostro" + (count === 1 ? "" : "s");
    badge.hidden = false;
  }

  function updateResult(data) {
    var count = Number(data.count) || 0;

    resultCount.textContent = String(count);
    resultStatus.textContent = count > 0 ? "Detectado" : "Sin rostros";
    resultStatus.classList.toggle("is-empty", count === 0);
    resultTime.textContent = Number(data.ms).toFixed(1) + " ms";
    resultSize.textContent = data.width + " × " + data.height + " px";
    resultParams.textContent =
      Number(data.params.scaleFactor).toFixed(2) +
      " · " +
      data.params.minNeighbors +
      " · " +
      data.params.minSize +
      " px";

    result.hidden = false;
    placeholder.hidden = true;
  }

  /* ---------- Modo imagen ---------- */

  function loadBitmap(file) {
    if ("createImageBitmap" in window) return createImageBitmap(file);
    return new Promise(function (resolve, reject) {
      var image = new Image();
      var url = URL.createObjectURL(file);
      image.onload = function () {
        URL.revokeObjectURL(url);
        resolve(image);
      };
      image.onerror = function () {
        URL.revokeObjectURL(url);
        reject(new Error("No se pudo leer la imagen."));
      };
      image.src = url;
    });
  }

  function prepareImage(source, width, height) {
    var scale = Math.min(1, MAX_DETECT_SIDE / Math.max(width, height));
    var detectW = Math.max(1, Math.round(width * scale));
    var detectH = Math.max(1, Math.round(height * scale));

    var canvas = document.createElement("canvas");
    canvas.width = detectW;
    canvas.height = detectH;
    var context = canvas.getContext("2d", { willReadFrequently: true });
    context.drawImage(source, 0, 0, detectW, detectH);

    return {
      imageData: context.getImageData(0, 0, detectW, detectH),
      scaleX: width / detectW,
      scaleY: height / detectH,
    };
  }

  async function loadImageFile(file) {
    clearAlert();

    if (!file || !file.type || file.type.indexOf("image/") !== 0) {
      showAlert("El archivo debe ser una imagen (JPG, PNG o WebP).");
      return;
    }
    if (file.size > MAX_BYTES) {
      showAlert("La imagen supera el límite de 12 MB.");
      return;
    }

    try {
      var source = await loadBitmap(file);

      if (imageState && imageState.source && imageState.source.close) {
        imageState.source.close();
      }

      var prepared = prepareImage(source, source.width, source.height);
      analyzeToken += 1;
      imageState = {
        file: file,
        source: source,
        width: source.width,
        height: source.height,
        imageData: prepared.imageData,
        scaleX: prepared.scaleX,
        scaleY: prepared.scaleY,
      };
      imageBoxes = [];

      dropzone.hidden = true;
      exampleRow.hidden = true;
      stageImagen.hidden = false;
      accionesImagen.hidden = false;
      badgeImagen.hidden = true;

      renderImage();
      await analyzeImage();
    } catch (error) {
      showAlert("No se pudo leer la imagen seleccionada.");
    }
  }

  async function analyzeImage() {
    if (!imageState) return;

    if (!modelReady) {
      pendingAnalyze = true;
      showAlert("El modelo aún se está cargando. La imagen se analizará automáticamente.");
      return;
    }

    if (imageAnalyzing) {
      pendingAnalyze = true;
      return;
    }

    imageAnalyzing = true;
    pendingAnalyze = false;
    var token = analyzeToken;
    clearAlert();
    loadingImagen.hidden = false;
    analizarButton.disabled = true;
    await nextFrame();

    try {
      var params = getParams();
      var current = imageState;
      var data = await runDetection(current.imageData, params);

      if (token !== analyzeToken || !imageState) return;

      imageBoxes = data.boxes.map(function (box) {
        return {
          x: box.x * current.scaleX,
          y: box.y * current.scaleY,
          w: box.w * current.scaleX,
          h: box.h * current.scaleY,
        };
      });

      renderImage();
      updateResult({
        count: imageBoxes.length,
        ms: data.ms,
        width: current.width,
        height: current.height,
        params: params,
      });
      setBadge(badgeImagen, imageBoxes.length);
    } catch (error) {
      showAlert(
        "No se pudo procesar la imagen: " +
          (error && error.message ? error.message : String(error))
      );
    } finally {
      imageAnalyzing = false;
      loadingImagen.hidden = true;
      analizarButton.disabled = false;
      if (pendingAnalyze && imageState) {
        pendingAnalyze = false;
        analyzeImage();
      }
    }
  }

  function clearImage() {
    if (imageState && imageState.source && imageState.source.close) {
      imageState.source.close();
    }
    analyzeToken += 1;
    imageState = null;
    imageBoxes = [];
    imageAnalyzing = false;
    pendingAnalyze = false;
    fileInput.value = "";

    stageImagen.hidden = true;
    accionesImagen.hidden = true;
    badgeImagen.hidden = true;
    dropzone.hidden = false;
    exampleRow.hidden = false;

    result.hidden = true;
    placeholder.hidden = false;
    clearAlert();
  }

  async function useExample() {
    clearAlert();
    try {
      var response = await fetch("assets/ejemplo.webp", { cache: "no-store" });
      if (!response.ok) throw new Error("sin ejemplo");
      var blob = await response.blob();
      var file = new File([blob], "ejemplo.webp", {
        type: blob.type || "image/webp",
      });
      await loadImageFile(file);
    } catch (error) {
      showAlert("No se pudo cargar la imagen de ejemplo.");
    }
  }

  function downloadResult() {
    if (!imageState) return;
    canvasImagen.toBlob(function (blob) {
      if (!blob) return;
      var url = URL.createObjectURL(blob);
      var link = document.createElement("a");
      link.download = "deteccion-rostros.png";
      link.href = url;
      link.click();
      setTimeout(function () {
        URL.revokeObjectURL(url);
      }, 2000);
    }, "image/png");
  }

  /* ---------- Parámetros ---------- */

  function onParamChange() {
    syncParams();
    clearTimeout(paramTimer);
    paramTimer = setTimeout(function () {
      if (mode === "imagen" && imageState && !imageAnalyzing) analyzeImage();
    }, 260);
  }

  /* ---------- Modo cámara ---------- */

  function cameraLoop() {
    if (!camera.running) return;

    var context = canvasCamara.getContext("2d");
    context.drawImage(video, 0, 0, canvasCamara.width, canvasCamara.height);
    drawBoxes(context, camera.boxes, 1, 1);

    camera.loopId = requestAnimationFrame(cameraLoop);
  }

  function waitForMetadata() {
    return new Promise(function (resolve) {
      if (video.videoWidth) {
        resolve();
        return;
      }
      video.onloadedmetadata = function () {
        resolve();
      };
    });
  }

  async function sendCameraFrame() {
    if (!camera.running || camera.sending || !modelReady) return;
    if (video.readyState < 2) return;

    camera.sending = true;
    try {
      var context = captureCanvas.getContext("2d", { willReadFrequently: true });
      context.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);

      var imageData = context.getImageData(
        0,
        0,
        captureCanvas.width,
        captureCanvas.height
      );
      var params = getParams();
      var data = await runDetection(imageData, params);

      if (!camera.running) return;

      camera.boxes = data.boxes;
      camera.fails = 0;
      updateResult({
        count: data.boxes.length,
        ms: data.ms,
        width: data.width,
        height: data.height,
        params: params,
      });
      setBadge(badgeCamara, data.boxes.length);
    } catch (error) {
      camera.fails += 1;
      if (camera.fails >= CAMERA_MAX_FAILS) {
        showAlert(
          "Se detuvo la cámara tras varios errores: " +
            (error && error.message ? error.message : String(error))
        );
        stopCamera();
      }
    } finally {
      camera.sending = false;
    }
  }

  async function startCamera() {
    if (camera.running) {
      stopCamera();
      return;
    }

    if (!modelReady) {
      showAlert("El modelo aún se está cargando.");
      return;
    }

    clearAlert();

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showAlert(
        "Tu navegador no permite acceder a la cámara aquí. Abre la página en localhost o HTTPS."
      );
      return;
    }

    loadingCamara.hidden = false;
    camaraButton.disabled = true;
    camaraButtonLabel.textContent = "Conectando…";

    try {
      var stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: "user",
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
      });

      video.srcObject = stream;
      await video.play();
      await waitForMetadata();

      var videoW = video.videoWidth || 640;
      var videoH = video.videoHeight || 480;
      var captureW = Math.min(CAMERA_CAPTURE_WIDTH, videoW);
      var captureH = Math.round(videoH * (captureW / videoW));

      canvasCamara.width = captureW;
      canvasCamara.height = captureH;
      captureCanvas.width = captureW;
      captureCanvas.height = captureH;

      camera = {
        running: true,
        stream: stream,
        loopId: null,
        timer: null,
        sending: false,
        fails: 0,
        boxes: [],
        width: captureW,
        height: captureH,
      };

      camaraPlaceholder.hidden = true;
      canvasCamara.hidden = false;
      badgeCamara.hidden = true;
      camaraButtonLabel.textContent = "Detener cámara";
      camaraButton.classList.add("is-active");

      camera.loopId = requestAnimationFrame(cameraLoop);
      camera.timer = setInterval(sendCameraFrame, CAMERA_INTERVAL_MS);
      sendCameraFrame();
    } catch (error) {
      if (error && error.name === "NotAllowedError") {
        showAlert(
          "Permiso de cámara denegado. Habilítalo en la barra del navegador e inténtalo de nuevo."
        );
      } else if (error && error.name === "NotFoundError") {
        showAlert("No se encontró ninguna cámara conectada.");
      } else {
        showAlert("No se pudo acceder a la cámara del dispositivo.");
      }
      camaraButtonLabel.textContent = "Iniciar cámara";
    } finally {
      loadingCamara.hidden = true;
      camaraButton.disabled = false;
    }
  }

  function stopCamera() {
    if (!camera.running) return;

    camera.running = false;
    clearInterval(camera.timer);
    cancelAnimationFrame(camera.loopId);
    if (camera.stream) {
      camera.stream.getTracks().forEach(function (track) {
        track.stop();
      });
    }
    video.srcObject = null;

    camera = {
      running: false,
      stream: null,
      loopId: null,
      timer: null,
      sending: false,
      fails: 0,
      boxes: [],
      width: 0,
      height: 0,
    };

    camaraPlaceholder.hidden = false;
    canvasCamara.hidden = true;
    badgeCamara.hidden = true;
    camaraButton.classList.remove("is-active");
    camaraButtonLabel.textContent = "Iniciar cámara";
  }

  /* ---------- Pestañas ---------- */

  function setMode(next) {
    mode = next;

    tabs.forEach(function (tab) {
      var active = tab.dataset.mode === next;
      tab.classList.toggle("is-active", active);
      tab.setAttribute("aria-selected", String(active));
    });

    panelImagen.hidden = next !== "imagen";
    panelCamara.hidden = next !== "camara";

    var title = document.getElementById("workspace-title");
    if (title) title.textContent = next === "camara" ? "Cámara en vivo" : "Analiza una imagen";

    if (next !== "camara") stopCamera();
    clearAlert();
  }

  /* ---------- Eventos ---------- */

  tabs.forEach(function (tab) {
    tab.addEventListener("click", function () {
      setMode(tab.dataset.mode);
    });
  });

  dropzone.addEventListener("keydown", function (event) {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", function () {
    if (fileInput.files && fileInput.files[0]) loadImageFile(fileInput.files[0]);
  });

  ["dragenter", "dragover"].forEach(function (eventName) {
    dropzone.addEventListener(eventName, function (event) {
      event.preventDefault();
      dropzone.classList.add("is-dragover");
    });
  });

  ["dragleave", "dragend", "drop"].forEach(function (eventName) {
    dropzone.addEventListener(eventName, function (event) {
      event.preventDefault();
      dropzone.classList.remove("is-dragover");
    });
  });

  dropzone.addEventListener("drop", function (event) {
    var files = event.dataTransfer && event.dataTransfer.files;
    if (files && files[0]) loadImageFile(files[0]);
  });

  exampleButton.addEventListener("click", useExample);
  analizarButton.addEventListener("click", analyzeImage);
  descargarButton.addEventListener("click", downloadResult);
  quitarButton.addEventListener("click", clearImage);
  camaraButton.addEventListener("click", startCamera);

  var fullscreenButton = document.getElementById("fullscreen");
  if (fullscreenButton) {
    fullscreenButton.addEventListener("click", function () {
      if (document.fullscreenElement) {
        document.exitFullscreen();
      } else if (document.documentElement.requestFullscreen) {
        document.documentElement.requestFullscreen().catch(function () {
          showAlert("El navegador no permitió activar la pantalla completa.");
        });
      }
    });
  }

  [scaleFactorInput, minNeighborsInput, minSizeInput].forEach(function (input) {
    input.addEventListener("input", onParamChange);
    input.addEventListener("change", onParamChange);
  });

  window.addEventListener("beforeunload", function () {
    stopCamera();
    if (worker) worker.terminate();
  });

  /* ---------- Inicio ---------- */

  syncParams();
  analizarButton.disabled = true;
  camaraButton.disabled = true;
  setStatus("checking");
  initModel();
})();
