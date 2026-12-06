const DEFAULT_ENDPOINT = "http://127.0.0.1:8000/ingest/tab";

function extractHostname(rawUrl) {
  if (!rawUrl || typeof rawUrl !== "string") return null;
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      // Ignore browser internal, new-tab, file, and extension pages -> report no domain.
      return null;
    }
    return parsed.hostname ? parsed.hostname.toLowerCase() : null;
  } catch {
    return null;
  }
}

async function sendTabReport(tab) {
  if (!tab || tab.incognito) {
    return;
  }
  const hostname = extractHostname(tab.url);
  const { ingestToken = "", ingestEndpoint = DEFAULT_ENDPOINT } = await chrome.storage.local.get([
    "ingestToken",
    "ingestEndpoint",
  ]);
  const token = String(ingestToken || "").trim();
  const endpoint = String(ingestEndpoint || DEFAULT_ENDPOINT).trim() || DEFAULT_ENDPOINT;

  if (!token) {
    await chrome.storage.local.set({
      lastStatus: "Missing ingest token (open extension Options to paste it).",
    });
    return;
  }

  try {
    const resp = await fetch(endpoint, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Ingest-Token": token,
      },
      body: JSON.stringify({ hostname }),
    });
    const text = resp.ok ? await resp.text() : `HTTP ${resp.status}`;
    await chrome.storage.local.set({
      lastHostname: hostname ?? "(none)",
      lastReportedAt: new Date().toISOString(),
      lastStatus: resp.ok ? `OK: ${text}` : `Error: ${text}`,
    });
  } catch (err) {
    await chrome.storage.local.set({
      lastStatus: `Offline/Unreachable (${err && err.message ? err.message : "network error"})`,
    });
  }
}

async function reportTabById(tabId) {
  try {
    const tab = await chrome.tabs.get(tabId);
    await sendTabReport(tab);
  } catch {
    // Tab closed before lookup completed.
  }
}

async function reportFocusedWindow(windowId) {
  if (windowId === chrome.windows.WINDOW_ID_NONE) return;
  try {
    const win = await chrome.windows.get(windowId);
    if (win.incognito) return;
    const tabs = await chrome.tabs.query({ active: true, windowId });
    if (tabs.length > 0) {
      await sendTabReport(tabs[0]);
    }
  } catch {
    // Ignore transient closed window errors.
  }
}

chrome.tabs.onActivated.addListener((activeInfo) => {
  void reportTabById(activeInfo.tabId);
});

chrome.tabs.onUpdated.addListener((_tabId, changeInfo, tab) => {
  if (!tab.active) return;
  if (changeInfo.status === "complete" || typeof changeInfo.url === "string") {
    void sendTabReport(tab);
  }
});

chrome.windows.onFocusChanged.addListener((windowId) => {
  void reportFocusedWindow(windowId);
});
