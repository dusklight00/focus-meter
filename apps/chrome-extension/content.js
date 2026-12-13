(() => {
  if (document.getElementById("focus-meter-hud")) {
    return;
  }

  const DEFAULT_SETTINGS = {
    wsUrl: "http://127.0.0.1:8000",
    fps: 2,
    enabled: true,
  };

  let settings = { ...DEFAULT_SETTINGS };
  let captureTimer = null;
  let awaitingResponse = false;
  let isConnected = false;
  const sessionId = `meet-${Math.random().toString(36).slice(2, 10)}`;
  const history = [];
  const MAX_HISTORY = 60;

  // Offscreen canvas used to grab compact JPEG frames from Meet's self-view <video>.
  const captureCanvas = document.createElement("canvas");
  const captureCtx = captureCanvas.getContext("2d");

  // Build floating HUD
  const hud = document.createElement("div");
  hud.id = "focus-meter-hud";
  hud.innerHTML = `
    <div class="fm-header" id="fm-drag-handle">
      <div class="fm-title-row">
        <span class="fm-dot offline" id="fm-dot"></span>
        <span>Focus Meter</span>
      </div>
      <div class="fm-header-actions">
        <button class="fm-btn" id="fm-toggle-btn" title="Pause / Resume">Pause</button>
        <button class="fm-btn" id="fm-reset-btn" title="Reset sliding window">Reset</button>
        <button class="fm-btn" id="fm-min-btn" title="Minimize">_</button>
      </div>
    </div>
    <div class="fm-body">
      <div class="fm-score-row">
        <span class="fm-score-value" id="fm-score">--%</span>
        <span class="fm-status-text" id="fm-status">Connecting...</span>
      </div>
      <div class="fm-signals">
        <div class="fm-pill"><span class="fm-pill-label">Drowsy</span><span class="fm-pill-val" id="fm-drowsy">--</span></div>
        <div class="fm-pill"><span class="fm-pill-label">Head</span><span class="fm-pill-val" id="fm-head">--</span></div>
        <div class="fm-pill"><span class="fm-pill-label">Emotion</span><span class="fm-pill-val" id="fm-emotion">--</span></div>
      </div>
      <canvas id="fm-sparkline" width="248" height="68"></canvas>
    </div>
  `;
  document.body.appendChild(hud);

  const dotEl = document.getElementById("fm-dot");
  const scoreEl = document.getElementById("fm-score");
  const statusEl = document.getElementById("fm-status");
  const drowsyEl = document.getElementById("fm-drowsy");
  const headEl = document.getElementById("fm-head");
  const emotionEl = document.getElementById("fm-emotion");
  const toggleBtn = document.getElementById("fm-toggle-btn");
  const resetBtn = document.getElementById("fm-reset-btn");
  const minBtn = document.getElementById("fm-min-btn");
  const sparkCanvas = document.getElementById("fm-sparkline");
  const sparkCtx = sparkCanvas.getContext("2d");

  // Drag support for HUD header
  const dragHandle = document.getElementById("fm-drag-handle");
  let dragging = false;
  let offsetX = 0;
  let offsetY = 0;
  dragHandle.addEventListener("mousedown", (e) => {
    if (e.target.tagName === "BUTTON") return;
    dragging = true;
    const rect = hud.getBoundingClientRect();
    offsetX = e.clientX - rect.left;
    offsetY = e.clientY - rect.top;
  });
  window.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    hud.style.left = `${Math.max(0, e.clientX - offsetX)}px`;
    hud.style.top = `${Math.max(0, e.clientY - offsetY)}px`;
    hud.style.bottom = "auto";
  });
  window.addEventListener("mouseup", () => {
    dragging = false;
  });

  function scoreColor(score) {
    if (score == null || Number.isNaN(score)) return "#94a3b8";
    if (score >= 0.7) return "#22c55e";
    if (score >= 0.4) return "#f59e0b";
    return "#ef4444";
  }

  function setStatus(state, text) {
    dotEl.className = `fm-dot ${state}`;
    statusEl.textContent = text;
  }

  function drawSparkline() {
    const w = sparkCanvas.width;
    const h = sparkCanvas.height;
    sparkCtx.clearRect(0, 0, w, h);

    // Reference bands at 40% and 70%
    sparkCtx.strokeStyle = "rgba(34, 197, 94, 0.25)";
    sparkCtx.beginPath();
    sparkCtx.moveTo(0, h * 0.3);
    sparkCtx.lineTo(w, h * 0.3);
    sparkCtx.stroke();

    sparkCtx.strokeStyle = "rgba(239, 68, 68, 0.25)";
    sparkCtx.beginPath();
    sparkCtx.moveTo(0, h * 0.6);
    sparkCtx.lineTo(w, h * 0.6);
    sparkCtx.stroke();

    if (history.length < 2) return;

    sparkCtx.strokeStyle = "#38bdf8";
    sparkCtx.lineWidth = 2;
    sparkCtx.beginPath();
    let started = false;
    history.forEach((val, idx) => {
      if (val == null) {
        started = false;
        return;
      }
      const x = (idx / (MAX_HISTORY - 1)) * w;
      const y = h - 4 - Math.max(0, Math.min(1, val)) * (h - 8);
      if (!started) {
        sparkCtx.moveTo(x, y);
        started = true;
      } else {
        sparkCtx.lineTo(x, y);
      }
    });
    sparkCtx.stroke();
  }

  function renderSnapshot(snap) {
    const focus = snap.focus_score;
    scoreEl.textContent = focus != null ? `${Math.round(focus * 100)}%` : "--%";
    scoreEl.style.color = scoreColor(focus);

    const signals = snap.latest_visual?.signals || {};
    const fmt = (sig) => (sig && sig.score != null ? `${Math.round(sig.score * 100)}%` : "--");
    drowsyEl.textContent = fmt(signals.drowsiness);
    headEl.textContent = fmt(signals.headpose);
    emotionEl.textContent = signals.facial_emotion?.metadata?.emotion || fmt(signals.facial_emotion);

    history.push(focus);
    if (history.length > MAX_HISTORY) history.shift();
    drawSparkline();
  }

  // Locate the local self-view <video> rendered by Google Meet without opening a second camera stream.
  function findSelfVideo() {
    const videos = Array.from(document.querySelectorAll("video")).filter(
      (v) => v.readyState >= 2 && v.videoWidth > 0 && v.videoHeight > 0 && !v.paused
    );
    if (!videos.length) return null;
    // Local preview video in Google Meet is muted; prefer muted feeds first.
    const muted = videos.filter((v) => v.muted);
    return muted.length ? muted[muted.length - 1] : videos[0];
  }

  function captureAndSendFrame() {
    if (!settings.enabled || awaitingResponse) {
      return;
    }
    const video = findSelfVideo();
    if (!video) {
      setStatus("paused", "Waiting for camera...");
      return;
    }

    const scale = Math.min(1, 480 / video.videoWidth);
    captureCanvas.width = Math.max(1, Math.round(video.videoWidth * scale));
    captureCanvas.height = Math.max(1, Math.round(video.videoHeight * scale));
    captureCtx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);

    const imageB64 = captureCanvas.toDataURL("image/jpeg", 0.75);
    awaitingResponse = true;

    chrome.runtime.sendMessage(
      {
        type: "scoreFrame",
        apiUrl: settings.wsUrl,
        sessionId,
        imageB64,
      },
      (resp) => {
        awaitingResponse = false;
        if (chrome.runtime.lastError || !resp || !resp.ok) {
          isConnected = false;
          const errText = chrome.runtime.lastError?.message || resp?.error || "Start local API";
          console.warn("[FocusMeter] frame error:", errText);
          setStatus("offline", errText.slice(0, 28));
          return;
        }
        const msg = resp.payload;
        if (msg?.type === "snapshot" && msg.data) {
          isConnected = true;
          setStatus(settings.enabled ? "connected" : "paused", settings.enabled ? "Live" : "Paused");
          renderSnapshot(msg.data);
        } else if (msg?.type === "error") {
          setStatus("paused", msg.message || "Backend error");
        }
      }
    );
  }

  function restartCaptureLoop() {
    if (captureTimer) clearInterval(captureTimer);
    const intervalMs = Math.max(200, Math.round(1000 / Math.max(0.5, settings.fps)));
    captureTimer = setInterval(captureAndSendFrame, intervalMs);
  }

  function applySettings(next) {
    settings = { ...settings, ...next };
    toggleBtn.textContent = settings.enabled ? "Pause" : "Resume";
    if (!settings.enabled) {
      setStatus("paused", "Paused");
    } else if (isConnected) {
      setStatus("connected", "Live");
    }
    restartCaptureLoop();
  }

  toggleBtn.addEventListener("click", () => {
    const enabled = !settings.enabled;
    applySettings({ enabled });
    chrome.storage?.local.set({ enabled });
  });

  resetBtn.addEventListener("click", () => {
    history.length = 0;
    drawSparkline();
    chrome.runtime?.sendMessage({
      type: "resetBackend",
      apiUrl: settings.wsUrl,
      sessionId,
    });
  });

  minBtn.addEventListener("click", () => {
    hud.classList.toggle("fm-minimized");
    minBtn.textContent = hud.classList.contains("fm-minimized") ? "+" : "_";
  });

  chrome.runtime?.onMessage.addListener((msg, _sender, sendResponse) => {
    if (msg.type === "updateSettings") {
      applySettings(msg.settings);
      sendResponse({ ok: true });
    } else if (msg.type === "reset") {
      resetBtn.click();
      sendResponse({ ok: true });
    } else if (msg.type === "getStatus") {
      sendResponse({
        connected: isConnected,
        enabled: settings.enabled,
        latestScore: history.length ? history[history.length - 1] : null,
      });
    }
  });

  function checkBackendHealth() {
    chrome.runtime?.sendMessage(
      { type: "checkHealth", apiUrl: settings.wsUrl },
      (resp) => {
        if (!chrome.runtime.lastError && resp?.ok) {
          isConnected = true;
          setStatus("connected", "API ready");
        } else {
          const errText = chrome.runtime.lastError?.message || resp?.error || "Start local API";
          console.warn("[FocusMeter] health check failed:", errText);
          setStatus("offline", errText.slice(0, 28));
        }
      }
    );
  }

  if (chrome.storage?.local) {
    chrome.storage.local.get(DEFAULT_SETTINGS, (stored) => {
      applySettings(stored);
      checkBackendHealth();
      captureAndSendFrame();
    });
  } else {
    restartCaptureLoop();
    checkBackendHealth();
    captureAndSendFrame();
  }
})();
