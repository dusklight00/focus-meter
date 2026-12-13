# Focus Meter Chrome Extension (Google Meet)

Manifest V3 extension that reads frames directly from Google Meet's self-view `<video>` element (no second webcam lock), streams compact JPEGs to your local Focus Meter WebSocket server, and renders a live floating focus HUD + rolling sparkline graph.

## Quick Start

1. **Start the local Focus Meter API server** (from the repo root):
   ```bash
   .venv/bin/python -m apps.api.server
   ```
   *(Listens on `ws://127.0.0.1:8000/ws/focus` and `http://127.0.0.1:8000/health`.)*

2. **Load the unpacked extension in Chrome / Chromium:**
   - Open `chrome://extensions`
   - Enable **Developer mode** (top right)
   - Click **Load unpacked** and select `apps/chrome-extension/`

3. **Join or preview a Google Meet call** (`https://meet.google.com/...`) with your camera on—the floating **Focus Meter** HUD appears automatically in the bottom-left corner (drag its header to reposition).
