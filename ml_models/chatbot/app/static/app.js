const messagesEl = document.getElementById("messages");
const welcomeEl = document.getElementById("welcome");
const chatScroll = document.getElementById("chat-scroll");
const form = document.getElementById("chat-form");
const input = document.getElementById("message");
const sendBtn = document.getElementById("send");
const statusEl = document.getElementById("status");
const statusText = document.getElementById("status-text");
const resetBtn = document.getElementById("reset");

const INTENT_LABELS = {
  saludo: "saludo",
  despedida: "despedida",
  agradecimiento: "agradecimiento",
  horarios: "horarios",
  precios: "precios",
  ubicacion: "ubicación",
  asesor: "asesor",
  ayuda: "ayuda",
  identidad: "identidad",
  servicios: "servicios",
  cita: "cita",
  pagos: "pagos",
  garantia: "garantía",
  soporte: "soporte",
  envio: "envíos",
  factura: "facturación",
  promociones: "promociones",
  charla: "charla",
  nombre: "nombre",
  no_entendido: "sin coincidencia",
};

const SESSION_KEY = "chatia-session-id";

function createSessionId() {
  if (window.crypto && typeof window.crypto.randomUUID === "function") {
    return window.crypto.randomUUID();
  }
  return `web-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

let sessionId = sessionStorage.getItem(SESSION_KEY) || createSessionId();
sessionStorage.setItem(SESSION_KEY, sessionId);
let busy = false;

function escapeHtml(text) {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function formatReply(text) {
  return escapeHtml(text).replace(/\*([^*\n]+)\*/g, "<strong>$1</strong>");
}

function scrollToBottom() {
  requestAnimationFrame(() => {
    chatScroll.scrollTop = chatScroll.scrollHeight;
  });
}

function hideWelcome() {
  if (welcomeEl && welcomeEl.style.display !== "none") {
    welcomeEl.style.display = "none";
  }
}

function showWelcome() {
  if (welcomeEl) {
    welcomeEl.style.display = "";
  }
}

function addMessage(text, role, meta) {
  hideWelcome();

  const row = document.createElement("div");
  row.className = `msg msg--${role}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  if (role.startsWith("user")) {
    bubble.textContent = text;
  } else {
    bubble.innerHTML = formatReply(text);
  }

  row.appendChild(bubble);

  if (meta) {
    const info = document.createElement("p");
    info.className = "meta";

    const badge = document.createElement("span");
    const fallback = meta.intent === "no_entendido";
    badge.className = `badge${fallback ? " badge--muted" : ""}`;
    badge.textContent = INTENT_LABELS[meta.intent] || meta.intent;
    info.appendChild(badge);

    const confidence = document.createElement("span");
    const pct = Math.round((Number(meta.confidence) || 0) * 100);
    confidence.textContent = `${pct}% de confianza`;
    info.appendChild(confidence);

    row.appendChild(info);
  }

  messagesEl.appendChild(row);
  scrollToBottom();
  return row;
}

function addTyping() {
  hideWelcome();
  const row = document.createElement("div");
  row.className = "msg msg--bot";
  row.innerHTML =
    '<div class="bubble typing" aria-label="Sofía está escribiendo">' +
    "<span></span><span></span><span></span></div>";
  messagesEl.appendChild(row);
  scrollToBottom();
  return row;
}

function setBusy(value) {
  busy = value;
  sendBtn.disabled = value;
  sendBtn.classList.toggle("is-loading", value);
  document.querySelectorAll("[data-prompt]").forEach((button) => {
    button.disabled = value;
  });
}

function setStatus(state, text) {
  statusEl.classList.toggle("is-online", state === "online");
  statusEl.classList.toggle("is-error", state === "error");
  statusText.textContent = text;
}

async function sendMessage(rawText) {
  const text = rawText.trim();
  if (!text || busy) return;

  addMessage(text, "user");
  input.value = "";
  const typing = addTyping();
  setBusy(true);
  const startedAt = performance.now();

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 20000);

  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, session_id: sessionId }),
      signal: controller.signal,
    });

    if (!response.ok) {
      throw new Error(`El servidor respondió ${response.status}`);
    }

    const data = await response.json();
    // Pequeña pausa variable: se siente como si Sofía estuviera escribiendo.
    const target = Math.min(1700, 420 + data.reply.length * 7);
    const wait = target - (performance.now() - startedAt);
    if (wait > 0) {
      await new Promise((resolve) => setTimeout(resolve, wait));
    }
    typing.remove();
    addMessage(data.reply, "bot", {
      intent: data.intent,
      confidence: data.confidence,
    });
    setStatus("online", "Sofía está en línea");
  } catch (error) {
    typing.remove();
    const reason =
      error.name === "AbortError"
        ? "El modelo tardó demasiado en responder."
        : "No pude conectar con el modelo.";
    addMessage(`${reason} Inténtalo de nuevo en unos segundos.`, "bot error");
    setStatus("error", "Sin conexión");
  } finally {
    clearTimeout(timeout);
    setBusy(false);
    input.focus();
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  sendMessage(input.value);
});

document.addEventListener("click", (event) => {
  const trigger = event.target.closest("[data-prompt]");
  if (trigger && !trigger.disabled) {
    sendMessage(trigger.dataset.prompt);
  }
});

resetBtn.addEventListener("click", () => {
  sessionId = createSessionId();
  sessionStorage.setItem(SESSION_KEY, sessionId);
  messagesEl.replaceChildren();
  showWelcome();
  input.value = "";
  chatScroll.scrollTop = 0;
  input.focus();
});

async function checkHealth() {
  try {
    const response = await fetch("/health", { cache: "no-store" });
    if (!response.ok) throw new Error("health");
    setStatus("online", "Sofía está en línea");
  } catch {
    setStatus("error", "Sin conexión");
  }
}

checkHealth();
input.focus();
