/*
 * Detector de rostros Haar Cascade en JavaScript puro.
 *
 * Implementa el mismo clasificador que usa `main.ipynb` con OpenCV
 * (`haarcascade_frontalface_default.xml`), pero ejecutado por completo en el
 * navegador: no necesita backend ni OpenCV.js.
 */
(function (global) {
  "use strict";

  var NUMBER = /-?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?/g;

  function numbers(text) {
    var found = String(text).match(NUMBER);
    return found ? found.map(Number) : [];
  }

  function innerBlocks(text, tag) {
    var pattern = new RegExp("<" + tag + ">([\\s\\S]*?)</" + tag + ">", "g");
    var result = [];
    var match;
    while ((match = pattern.exec(text))) result.push(match[1]);
    return result;
  }

  /**
   * Parsea el XML de OpenCV y devuelve estructuras planas listas para evaluar.
   */
  function parseCascade(xmlText) {
    var heightMatch = /<height>\s*(\d+)\s*<\/height>/.exec(xmlText);
    var widthMatch = /<width>\s*(\d+)\s*<\/width>/.exec(xmlText);
    var stagesMatch = /<stages>([\s\S]*?)<\/stages>/.exec(xmlText);
    var featuresMatch = /<features>([\s\S]*?)<\/features>/.exec(xmlText);

    if (!heightMatch || !widthMatch || !stagesMatch || !featuresMatch) {
      throw new Error("El XML no tiene el formato de un clasificador Haar Cascade.");
    }

    var baseW = parseInt(widthMatch[1], 10);
    var baseH = parseInt(heightMatch[1], 10);

    /* ---- Etapas y stumps ---- */
    var stageRe =
      /<maxWeakCount>\s*(\d+)\s*<\/maxWeakCount>\s*<stageThreshold>\s*([^<]+?)\s*<\/stageThreshold>\s*<weakClassifiers>([\s\S]*?)<\/weakClassifiers>/g;

    var stageThresholds = [];
    var stageStarts = [];
    var stageCounts = [];
    var stumpFeature = [];
    var stumpThreshold = [];
    var stumpLeft = [];
    var stumpRight = [];

    var stageMatch;
    while ((stageMatch = stageRe.exec(stagesMatch[1]))) {
      var declared = parseInt(stageMatch[1], 10);
      var stageThreshold = Number(stageMatch[2]);
      var weakXml = stageMatch[3];

      stageThresholds.push(stageThreshold);
      stageStarts.push(stumpFeature.length);

      var weakRe =
        /<internalNodes>([\s\S]*?)<\/internalNodes>\s*<leafValues>([\s\S]*?)<\/leafValues>/g;
      var weakMatch;
      var count = 0;

      while ((weakMatch = weakRe.exec(weakXml))) {
        var nodes = numbers(weakMatch[1]);
        var leaves = numbers(weakMatch[2]);
        if (nodes.length < 4 || leaves.length < 2) continue;

        stumpFeature.push(nodes[2] | 0);
        stumpThreshold.push(Number(nodes[3]));
        stumpLeft.push(Number(leaves[0]));
        stumpRight.push(Number(leaves[1]));
        count += 1;
      }

      stageCounts.push(count || declared);
    }

    /* ---- Features (rectángulos con peso) ---- */
    var rectBlocks = innerBlocks(featuresMatch[1], "rects");
    var featureRects = new Int32Array(rectBlocks.length * 12);
    var featureWeights = new Float32Array(rectBlocks.length * 3);
    var featureCount = new Uint8Array(rectBlocks.length);

    rectBlocks.forEach(function (block, featureIndex) {
      var rects = innerBlocks(block, "_");
      featureCount[featureIndex] = Math.min(rects.length, 3);

      for (var r = 0; r < 3; r += 1) {
        var values = r < rects.length ? numbers(rects[r]) : [];
        var base = featureIndex * 12 + r * 4;
        featureRects[base] = values.length >= 4 ? values[0] | 0 : 0;
        featureRects[base + 1] = values.length >= 4 ? values[1] | 0 : 0;
        featureRects[base + 2] = values.length >= 4 ? values[2] | 0 : 0;
        featureRects[base + 3] = values.length >= 4 ? values[3] | 0 : 0;
        featureWeights[featureIndex * 3 + r] =
          values.length >= 5 ? Number(values[4]) : 0;
      }
    });

    if (stageThresholds.length === 0 || rectBlocks.length === 0) {
      throw new Error("El clasificador Haar Cascade está vacío o incompleto.");
    }

    return {
      width: baseW,
      height: baseH,
      stageThresholds: Float32Array.from(stageThresholds),
      stageStarts: Int32Array.from(stageStarts),
      stageCounts: Int32Array.from(stageCounts),
      stumpFeature: Int32Array.from(stumpFeature),
      stumpThreshold: Float32Array.from(stumpThreshold),
      stumpLeft: Float32Array.from(stumpLeft),
      stumpRight: Float32Array.from(stumpRight),
      featureRects: featureRects,
      featureWeights: featureWeights,
      featureCount: featureCount,
      featureTotal: rectBlocks.length,
    };
  }

  function buildIntegral(gray, width, height) {
    var stride = width + 1;
    var ii = new Float64Array(stride * (height + 1));
    var ii2 = new Float64Array(stride * (height + 1));

    for (var y = 1; y <= height; y += 1) {
      var rowSum = 0;
      var rowSq = 0;
      var srcRow = (y - 1) * width;
      var dstRow = y * stride;
      var prevRow = (y - 1) * stride;

      for (var x = 1; x <= width; x += 1) {
        var value = gray[srcRow + x - 1];
        rowSum += value;
        rowSq += value * value;
        ii[dstRow + x] = ii[prevRow + x] + rowSum;
        ii2[dstRow + x] = ii2[prevRow + x] + rowSq;
      }
    }

    return { ii: ii, ii2: ii2, stride: stride };
  }

  function resizeGray(src, sw, sh, dw, dh) {
    var dst = new Uint8Array(dw * dh);
    var scaleX = sw / dw;
    var scaleY = sh / dh;

    for (var y = 0; y < dh; y += 1) {
      var fy = (y + 0.5) * scaleY - 0.5;
      if (fy < 0) fy = 0;
      var y0 = Math.floor(fy);
      var wy = fy - y0;
      if (y0 >= sh - 1) {
        y0 = sh - 1;
        wy = 0;
      }
      var y1 = y0 + 1 < sh ? y0 + 1 : sh - 1;
      var row0 = y0 * sw;
      var row1 = y1 * sw;
      var dstRow = y * dw;

      for (var x = 0; x < dw; x += 1) {
        var fx = (x + 0.5) * scaleX - 0.5;
        if (fx < 0) fx = 0;
        var x0 = Math.floor(fx);
        var wx = fx - x0;
        if (x0 >= sw - 1) {
          x0 = sw - 1;
          wx = 0;
        }
        var x1 = x0 + 1 < sw ? x0 + 1 : sw - 1;

        var top = src[row0 + x0] + (src[row0 + x1] - src[row0 + x0]) * wx;
        var bottom = src[row1 + x0] + (src[row1 + x1] - src[row1 + x0]) * wx;
        dst[dstRow + x] = Math.round(top + (bottom - top) * wy);
      }
    }

    return dst;
  }

  function similar(r1, r2, eps) {
    var delta = eps * (Math.min(r1.w, r2.w) + Math.min(r1.h, r2.h)) * 0.5;
    return (
      Math.abs(r1.x - r2.x) <= delta &&
      Math.abs(r1.y - r2.y) <= delta &&
      Math.abs(r1.x + r1.w - r2.x - r2.w) <= delta &&
      Math.abs(r1.y + r1.h - r2.y - r2.h) <= delta
    );
  }

  /**
   * Equivalente a groupRectangles de OpenCV (eps = 0.2).
   */
  function groupRectangles(rects, groupThreshold, eps) {
    if (groupThreshold <= 0 || rects.length === 0) return rects.slice();

    var n = rects.length;
    var parent = new Int32Array(n);
    for (var i = 0; i < n; i += 1) parent[i] = i;

    function find(value) {
      var root = value;
      while (parent[root] !== root) root = parent[root];
      while (parent[value] !== value) {
        var next = parent[value];
        parent[value] = root;
        value = next;
      }
      return root;
    }

    for (var a = 0; a < n; a += 1) {
      for (var b = a + 1; b < n; b += 1) {
        if (similar(rects[a], rects[b], eps)) {
          var ra = find(a);
          var rb = find(b);
          if (ra !== rb) parent[rb] = ra;
        }
      }
    }

    var groups = Object.create(null);
    for (var k = 0; k < n; k += 1) {
      var root = find(k);
      var group = groups[root];
      if (!group) {
        group = groups[root] = { x: 0, y: 0, w: 0, h: 0, n: 0 };
      }
      var rect = rects[k];
      group.x += rect.x;
      group.y += rect.y;
      group.w += rect.w;
      group.h += rect.h;
      group.n += 1;
    }

    var averaged = [];
    Object.keys(groups).forEach(function (key) {
      var group = groups[key];
      averaged.push({
        x: Math.trunc(group.x / group.n),
        y: Math.trunc(group.y / group.n),
        w: Math.trunc(group.w / group.n),
        h: Math.trunc(group.h / group.n),
        n: group.n,
      });
    });

    var output = [];
    for (var m = 0; m < averaged.length; m += 1) {
      var r1 = averaged[m];
      if (r1.n <= groupThreshold) continue;

      var keep = true;
      for (var j = 0; j < averaged.length; j += 1) {
        if (j === m) continue;
        var r2 = averaged[j];
        if (r2.n <= groupThreshold) continue;

        var dx = Math.trunc(r2.w * eps);
        var dy = Math.trunc(r2.h * eps);

        if (
          r1.x >= r2.x - dx &&
          r1.y >= r2.y - dy &&
          r1.x + r1.w <= r2.x + r2.w + dx &&
          r1.y + r1.h <= r2.y + r2.h + dy &&
          (r2.n > Math.max(3, r1.n) || r1.n < 3)
        ) {
          keep = false;
          break;
        }
      }

      if (keep) output.push({ x: r1.x, y: r1.y, w: r1.w, h: r1.h });
    }

    return output;
  }

  function detect(cascade, gray, imgW, imgH, options) {
    options = options || {};
    var scaleFactor = Number(options.scaleFactor) || 1.1;
    var minNeighbors =
      options.minNeighbors === undefined ? 5 : Number(options.minNeighbors);
    var minSize = Number(options.minSize) || 40;
    var maxSize = Math.min(
      Number(options.maxSize) || Math.max(imgW, imgH),
      Math.max(imgW, imgH)
    );

    var baseW = cascade.width;
    var baseH = cascade.height;
    if (imgW < baseW || imgH < baseH) return [];

    /* ---- Escalas candidatas (mismo criterio que OpenCV) ---- */
    var allScales = [];
    for (var factor = 1; ; factor *= scaleFactor) {
      var windowW = Math.round(baseW * factor);
      var windowH = Math.round(baseH * factor);
      if (windowW > imgW || windowH > imgH) break;
      allScales.push(factor);
    }

    var scales = [];
    for (var s = 0; s < allScales.length; s += 1) {
      var f = allScales[s];
      var wSize = Math.round(baseW * f);
      var hSize = Math.round(baseH * f);
      if (wSize > maxSize || hSize > maxSize) break;
      if (wSize < minSize || hSize < minSize) continue;
      scales.push(f);
    }

    if (scales.length === 0 && allScales.length > 0) {
      var best = allScales[0];
      var bestDistance = Infinity;
      for (var t = 0; t < allScales.length; t += 1) {
        var size = Math.round(baseW * allScales[t]);
        var distance = (minSize - size) * (minSize - size) * 2;
        if (distance < bestDistance) {
          bestDistance = distance;
          best = allScales[t];
        }
      }
      scales.push(best);
    }

    if (scales.length === 0) return [];

    var stageThresholds = cascade.stageThresholds;
    var stageStarts = cascade.stageStarts;
    var stageCounts = cascade.stageCounts;
    var stumpFeature = cascade.stumpFeature;
    var stumpThreshold = cascade.stumpThreshold;
    var stumpLeft = cascade.stumpLeft;
    var stumpRight = cascade.stumpRight;
    var featureRects = cascade.featureRects;
    var featureWeights = cascade.featureWeights;
    var featureCount = cascade.featureCount;
    var featureTotal = cascade.featureTotal;
    var stageTotal = stageThresholds.length;

    var normX = 1;
    var normY = 1;
    var normW = baseW - 2;
    var normH = baseH - 2;
    var normArea = normW * normH;

    var candidates = [];

    for (var si = 0; si < scales.length; si += 1) {
      var scale = scales[si];
      var dw = Math.round(imgW / scale);
      var dh = Math.round(imgH / scale);
      if (dw < baseW || dh < baseH) continue;

      var small = dw === imgW && dh === imgH ? gray : resizeGray(gray, imgW, imgH, dw, dh);
      var integral = buildIntegral(small, dw, dh);
      var ii = integral.ii;
      var ii2 = integral.ii2;
      var stride = integral.stride;

      /* Offsets de cada rectángulo en la imagen integral para esta escala. */
      var offsets = new Int32Array(featureTotal * 12);
      for (var fi = 0; fi < featureTotal; fi += 1) {
        for (var r = 0; r < 3; r += 1) {
          var rb = fi * 12 + r * 4;
          var rx = featureRects[rb];
          var ry = featureRects[rb + 1];
          var rw = featureRects[rb + 2];
          var rh = featureRects[rb + 3];
          var o = fi * 12 + r * 4;
          offsets[o] = (ry + rh) * stride + (rx + rw);
          offsets[o + 1] = ry * stride + (rx + rw);
          offsets[o + 2] = (ry + rh) * stride + rx;
          offsets[o + 3] = ry * stride + rx;
        }
      }

      var no0 = (normY + normH) * stride + (normX + normW);
      var no1 = normY * stride + (normX + normW);
      var no2 = (normY + normH) * stride + normX;
      var no3 = normY * stride + normX;

      var winW = Math.round(baseW * scale);
      var winH = Math.round(baseH * scale);
      var maxX = dw - baseW;
      var maxY = dh - baseH;
      var step = scale >= 2 ? 1 : 2;

      for (var y = 0; y <= maxY; y += step) {
        for (var x = 0; x <= maxX; x += step) {
          var p = y * stride + x;

          var valsum = ii[p + no0] - ii[p + no1] - ii[p + no2] + ii[p + no3];
          var valsq = ii2[p + no0] - ii2[p + no1] - ii2[p + no2] + ii2[p + no3];
          var norm = normArea * valsq - valsum * valsum;
          if (norm <= 0) continue;

          norm = Math.sqrt(norm);
          var varianceNorm = 1 / norm;
          if (normArea * varianceNorm >= 0.1) continue;

          var rejectedStage = -1;
          var sum = 0;

          for (var stage = 0; stage < stageTotal; stage += 1) {
            sum = 0;
            var start = stageStarts[stage];
            var count = stageCounts[stage];

            for (var st = 0; st < count; st += 1) {
              var index = start + st;
              var feature = stumpFeature[index] * 12;
              var weight = stumpFeature[index] * 3;

              var o0 = p + offsets[feature];
              var o1 = p + offsets[feature + 1];
              var o2 = p + offsets[feature + 2];
              var o3 = p + offsets[feature + 3];
              var value =
                featureWeights[weight] * (ii[o0] - ii[o1] - ii[o2] + ii[o3]);

              if (featureCount[stumpFeature[index]] >= 2) {
                o0 = p + offsets[feature + 4];
                o1 = p + offsets[feature + 5];
                o2 = p + offsets[feature + 6];
                o3 = p + offsets[feature + 7];
                value +=
                  featureWeights[weight + 1] * (ii[o0] - ii[o1] - ii[o2] + ii[o3]);
              }

              if (featureCount[stumpFeature[index]] >= 3) {
                o0 = p + offsets[feature + 8];
                o1 = p + offsets[feature + 9];
                o2 = p + offsets[feature + 10];
                o3 = p + offsets[feature + 11];
                value +=
                  featureWeights[weight + 2] * (ii[o0] - ii[o1] - ii[o2] + ii[o3]);
              }

              value *= varianceNorm;
              sum += value < stumpThreshold[index] ? stumpLeft[index] : stumpRight[index];
            }

            if (sum < stageThresholds[stage]) {
              rejectedStage = stage;
              break;
            }
          }

          if (rejectedStage === -1) {
            candidates.push({
              x: Math.round(x * scale),
              y: Math.round(y * scale),
              w: winW,
              h: winH,
            });
          } else if (rejectedStage === 0) {
            /* OpenCV salta una columna extra cuando la primera etapa rechaza. */
            x += step;
          }
        }
      }
    }

    return groupRectangles(candidates, minNeighbors, 0.2);
  }

  function toGray(imageData) {
    var data = imageData.data;
    var pixels = imageData.width * imageData.height;
    var gray = new Uint8Array(pixels);

    for (var i = 0, p = 0; i < pixels; i += 1, p += 4) {
      gray[i] = Math.round(
        0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2]
      );
    }

    return gray;
  }

  function detectImageData(cascade, imageData, options) {
    var gray = toGray(imageData);
    return detect(cascade, gray, imageData.width, imageData.height, options);
  }

  var api = {
    parseCascade: parseCascade,
    detect: detect,
    detectImageData: detectImageData,
    toGray: toGray,
  };

  global.HaarFaceDetector = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
