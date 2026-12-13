const DEFAULTS = {
  wsUrl: "ws://127.0.0.1:8000/ws/focus",
  fps: 2,
  enabled: true,
};

const wsUrlInput = document.getElementById("wsUrl");
const fpsInput = document.getElementById("fps");
const fpsVal = document.getElementById("fpsVal");
const toggleBtn = document.getElementById("toggleBtn");
const resetBtn = document.getElementById("resetBtn");
const statusEl = document.getElementById("status");

let enabled = true;

function sendToMeetTab(message, callback) {
  chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
    const tab = tabs[0];
    if (!tab?.id || !tab.url?.startsWith("https://meet.google.com/")) {
      statusEl.textContent = "Switch to an active Google Meet tab.";
      return;
    }
    chrome.tabs.sendMessage(tab.id, message, (resp) => {
      if (chrome.runtime.lastError) {
        statusEl.textContent = "Reload the Google Meet tab to activate Focus Meter.";
        return;
      }
      if (callback) callback(resp);
    });
  });
}

function persistAndPush() {
  const settings = {
    wsUrl: wsUrlInput.value.trim() || DEFAULTS.wsUrl,
    fps: Number(fpsInput.value),
    enabled,
  };
  chrome.storage.local.set(settings);
  sendToMeetTab({ type: "updateSettings", settings });
}

chrome.storage.local.get(DEFAULTS, (stored) => {
  wsUrlInput.value = stored.wsUrl;
  fpsInput.value = stored.fps;
  fpsVal.textContent = stored.fps;
  enabled = stored.enabled;
  toggleBtn.textContent = enabled ? "Pause" : "Resume";

  sendToMeetTab({ type: "getStatus" }, (resp) => {
    if (!resp) return;
    if (!resp.connected) {
      statusEl.textContent = "Backend offline — run: .venv/bin/python -m apps.api.server";
    } else if (resp.latestScore != null) {
      statusEl.textContent = `Connected — Focus: ${Math.round(resp.latestScore * 100)}%`;
    } else {
      statusEl.textContent = "Connected to local Focus Meter backend.";
    }
  });
});

wsUrlInput.addEventListener("change", persistAndPush);
fpsInput.addEventListener("input", () => {
  fpsVal.textContent = fpsInput.value;
  persistAndPush();
});

toggleBtn.addEventListener("click", () => {
  enabled = !enabled;
  toggleBtn.textContent = enabled ? "Pause" : "Resume";
  persistAndPush();
});

resetBtn.addEventListener("click", () => {
  sendToMeetTab({ type: "reset" });
});
