# AI Productivity Tracker — Browser Extension (Manifest V3)

Minimal unpacked extension with zero build step. It reports **only the active tab hostname** (never paths, query parameters, page titles, or incognito tabs) to your local FastAPI backend at `http://127.0.0.1:8000/ingest/tab`.

## Files

- `manifest.json` — Manifest V3 permissions (`tabs`, `storage`, `http://127.0.0.1:8000/*`, `"incognito": "not_allowed"`).
- `background.js` — Event-driven service worker listening to `chrome.tabs.onActivated`, `chrome.tabs.onUpdated`, and `chrome.windows.onFocusChanged`.
- `options.html` + `options.js` — Options form to store the shared secret token and test connectivity (MV3 forbids inline `<script>` tags).

## Privacy & Service Worker Behavior

- **Incognito / InPrivate disabled:** `"incognito": "not_allowed"` is set in `manifest.json` (and `background.js` also ignores `tab.incognito === true`), keeping incognito disabled by default.
- **Internal pages ignored:** `chrome://`, `edge://`, `brave://`, `about:`, new tab pages, and `*-extension://` URLs report `hostname: null` (no domain).
- **Event-driven service worker:** In Manifest V3, Chrome/Edge/Brave put the service worker to sleep after ~30s of idle time and wake it automatically when tab/focus events fire.

## 1. Find Your Shared Secret Token

When the backend starts against non-test data (`uvicorn backend.api:app ...`), it uses `INGEST_TOKEN` from `.env` if set, or auto-generates a secret token once into `data/.ingest_token`.

Print the token in PowerShell:

```powershell
Get-Content data\.ingest_token
```

(Or set `INGEST_TOKEN=your-random-secret` in `.env` before starting the backend.)

## 2. Load Unpacked in Brave / Chrome / Edge

1. Open the extensions page in your browser:
   - **Brave:** `brave://extensions`
   - **Chrome:** `chrome://extensions`
   - **Edge:** `edge://extensions`
2. Turn **Developer mode** ON (top right or left sidebar in Edge).
3. Click **Load unpacked** and select the `extension` folder inside this repository (`c:\AI Productivity tracer\extension`).
4. Open the extension's **Details -> Extension options** (or right-click the extension -> **Options**).
5. Paste the token from step 1 into **Shared Secret Token**, verify `http://127.0.0.1:8000/ingest/tab`, click **Save**, then click **Test Connection** — you should see `Test HTTP 200: {"status":"cleared","stored":false,"domain":null,"matched_events":0}`.

## 3. Verify Live Reporting

1. Start the backend (`$env:ACTIVITY_DB_PATH="data/live.db"; uv run uvicorn backend.api:app --host 127.0.0.1 --port 8000`) and tracker (`uv run python -m backend.tracker`).
2. Switch between normal websites (e.g. `github.com`, `youtube.com`) and an internal tab (`brave://settings` or New Tab).
3. Re-open **Extension options** to confirm `Last hostname` and `Status: OK` update, or inspect `tab_events` / `raw_events.domain` in `data/live.db`.
