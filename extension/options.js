const DEFAULT_ENDPOINT = "http://127.0.0.1:8000/ingest/tab";
const tokenEl = document.getElementById("token");
const endpointEl = document.getElementById("endpoint");
const statusEl = document.getElementById("status");

async function refreshStatus() {
  const data = await chrome.storage.local.get([
    "ingestToken",
    "ingestEndpoint",
    "lastHostname",
    "lastReportedAt",
    "lastStatus",
  ]);
  tokenEl.value = data.ingestToken || "";
  endpointEl.value = data.ingestEndpoint || DEFAULT_ENDPOINT;
  statusEl.textContent = [
    `Token configured: ${data.ingestToken ? "yes" : "no"}`,
    `Last hostname: ${data.lastHostname || "(none yet)"}`,
    `Last reported at: ${data.lastReportedAt || "(never)"}`,
    `Status: ${data.lastStatus || "Ready"}`,
  ].join("\n");
}

document.getElementById("save").addEventListener("click", async () => {
  await chrome.storage.local.set({
    ingestToken: tokenEl.value.trim(),
    ingestEndpoint: endpointEl.value.trim() || DEFAULT_ENDPOINT,
  });
  await refreshStatus();
});

document.getElementById("test").addEventListener("click", async () => {
  const token = tokenEl.value.trim();
  const endpoint = endpointEl.value.trim() || DEFAULT_ENDPOINT;
  if (!token) {
    statusEl.textContent = "Paste your shared secret token first.";
    return;
  }
  try {
    const resp = await fetch(endpoint, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Ingest-Token": token,
      },
      body: JSON.stringify({ hostname: null }),
    });
    const body = await resp.text();
    statusEl.textContent = `Test HTTP ${resp.status}: ${body}`;
  } catch (err) {
    statusEl.textContent = `Connection failed: ${err && err.message ? err.message : "unreachable"}`;
  }
});

void refreshStatus();
