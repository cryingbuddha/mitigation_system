const globalToggle = document.getElementById("globalToggle");
const statusText = document.getElementById("statusText");
const uploadBtn = document.getElementById("uploadMedia");
const uploadInput = document.getElementById("mediaUploadInput");
const uploadResult = document.getElementById("uploadResult");
const historyList = document.getElementById("historyList");
const clearHistoryBtn = document.getElementById("clearHistory");
const openOptionsBtn = document.getElementById("openOptions");

void init();

async function init() {
  const resp = await sendMessage({ type: "GET_SETTINGS" });
  if (resp?.ok && resp.settings) {
    globalToggle.checked = Boolean(resp.settings.enabled);
    setStatusText(resp.settings.enabled);
  }
  loadHistory();
}

globalToggle.addEventListener("change", async () => {
  globalToggle.disabled = true;
  const resp = await sendMessage({
    type: "SAVE_SETTINGS",
    settings: { enabled: globalToggle.checked }
  });
  globalToggle.disabled = false;
  if (resp?.ok) {
    setStatusText(globalToggle.checked);
  } else {
    statusText.textContent = "Failed to update.";
  }
});

uploadBtn.addEventListener("click", () => uploadInput.click());

uploadInput.addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;

  uploadBtn.disabled = true;
  uploadBtn.textContent = "Analyzing...";
  uploadResult.hidden = true;

  try {
    const dataUrl = await readFileAsDataUrl(file);
    const resp = await sendMessage({
      type: "ANALYZE_UPLOAD",
      dataUrl,
      kind: file.type.startsWith("video") ? "video" : "image",
      fileName: file.name
    });

    const result = resp?.result || {};
    const scorePct = Math.round((result.score || 0) * 100);
    const status = result.status || "error";

    uploadResult.hidden = false;
    uploadResult.className = "upload-result " + (
      status === "ai-generated" ? "is-ai" :
      status === "uncertain" ? "is-uncertain" :
      status === "error" ? "is-error" : "is-real"
    );

    const icon = status === "ai-generated" ? "⚠️" :
                 status === "uncertain" ? "❓" :
                 status === "error" ? "❌" : "✅";

    uploadResult.innerHTML = `<strong>${icon} ${formatStatus(status)} · ${scorePct}%</strong><br>${escapeHtml(result.reason || "No details.")}`;

  } catch (err) {
    uploadResult.hidden = false;
    uploadResult.className = "upload-result is-error";
    uploadResult.textContent = `Error: ${err.message}`;
  } finally {
    uploadBtn.disabled = false;
    uploadBtn.textContent = "📁 Upload media to check";
    uploadInput.value = "";
  }
});

clearHistoryBtn.addEventListener("click", async () => {
  await sendMessage({ type: "CLEAR_HISTORY" });
  historyList.innerHTML = '<p class="muted">No history.</p>';
});

openOptionsBtn.addEventListener("click", () => {
  chrome.runtime.openOptionsPage();
});

async function loadHistory() {
  const resp = await sendMessage({ type: "GET_HISTORY", limit: 10 });
  if (!resp?.ok || !resp.items || resp.items.length === 0) {
    historyList.innerHTML = '<p class="muted">No detections yet.</p>';
    return;
  }

  historyList.innerHTML = resp.items.map(item => {
    const scorePct = Math.round((item.score || 0) * 100);
    const statusClass = item.status === "ai-generated" ? "ai" :
                        item.status === "uncertain" ? "uncertain" : "real";
    const label = formatStatus(item.status);
    return `<div class="history-item">
      <span class="history-site">${escapeHtml(item.site || "unknown")}</span>
      <span class="history-status ${statusClass}">${escapeHtml(label)} ${scorePct}%</span>
    </div>`;
  }).join("");
}

function setStatusText(enabled) {
  statusText.textContent = enabled
    ? "Scanning active · AI detection running on all pages."
    : "Scanning disabled globally.";
}

function formatStatus(s) {
  if (s === "ai-generated") return "AI Generated";
  if (s === "uncertain") return "Uncertain";
  if (s === "likely-real") return "Likely Real";
  if (s === "error") return "Error";
  return s || "Unknown";
}

function readFileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("File read failed."));
    reader.readAsDataURL(file);
  });
}

function escapeHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;")
    .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function sendMessage(message) {
  return new Promise((resolve) => {
    chrome.runtime.sendMessage(message, (response) => {
      if (chrome.runtime.lastError) {
        resolve({ ok: false, error: chrome.runtime.lastError.message });
        return;
      }
      resolve(response);
    });
  });
}
