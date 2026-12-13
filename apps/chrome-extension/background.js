// MV3 background service worker proxies local API requests so Google Meet's page CSP
// never blocks connections to http://127.0.0.1:8000.

function toHttpBase(url) {
  const raw = (url || "http://127.0.0.1:8000").trim();
  return raw
    .replace(/^ws:\/\//i, "http://")
    .replace(/^wss:\/\//i, "https://")
    .replace(/\/ws\/focus\/?$/i, "")
    .replace(/\/+$/, "");
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg.type === "checkHealth") {
    const base = toHttpBase(msg.apiUrl);
    fetch(`${base}/health`)
      .then((res) => res.json())
      .then((data) => sendResponse({ ok: true, payload: data }))
      .catch((err) => sendResponse({ ok: false, error: String(err) }));
    return true;
  }

  if (msg.type === "scoreFrame") {
    const base = toHttpBase(msg.apiUrl);
    fetch(`${base}/api/frame`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: msg.sessionId || "default",
        image_b64: msg.imageB64,
      }),
    })
      .then((res) => res.json())
      .then((data) => sendResponse({ ok: true, payload: data }))
      .catch((err) => sendResponse({ ok: false, error: String(err) }));
    return true; // keep message channel open for async sendResponse
  }

  if (msg.type === "resetBackend") {
    const base = toHttpBase(msg.apiUrl);
    const sid = encodeURIComponent(msg.sessionId || "default");
    fetch(`${base}/api/reset?session_id=${sid}`, { method: "POST" })
      .then((res) => res.json())
      .then((data) => sendResponse({ ok: true, payload: data }))
      .catch((err) => sendResponse({ ok: false, error: String(err) }));
    return true;
  }

  return false;
});
