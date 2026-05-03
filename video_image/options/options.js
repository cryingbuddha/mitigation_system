const els = {
  enabled: document.getElementById("enabled"),
  scanImages: document.getElementById("scanImages"),
  scanVideos: document.getElementById("scanVideos"),
  sensitivity: document.getElementById("sensitivity"),
  sensitivityValue: document.getElementById("sensitivityValue"),
  siteBlocklist: document.getElementById("siteBlocklist"),
  siteAllowlist: document.getElementById("siteAllowlist"),
  historyEnabled: document.getElementById("historyEnabled"),
  historyLimit: document.getElementById("historyLimit"),
  historyLimitValue: document.getElementById("historyLimitValue"),
  saveBtn: document.getElementById("saveBtn"),
  saveStatus: document.getElementById("saveStatus")
};

void init();

els.sensitivity.addEventListener("input", () => {
  els.sensitivityValue.textContent = `${els.sensitivity.value}%`;
});

els.historyLimit.addEventListener("input", () => {
  els.historyLimitValue.textContent = els.historyLimit.value;
});

els.saveBtn.addEventListener("click", async () => {
  els.saveBtn.disabled = true;
  els.saveStatus.textContent = "Saving...";

  const settings = {
    enabled: els.enabled.checked,
    scanImages: els.scanImages.checked,
    scanVideos: els.scanVideos.checked,
    sensitivity: Number(els.sensitivity.value) / 100,
    siteBlocklist: els.siteBlocklist.value.split("\n").map(s => s.trim()).filter(Boolean),
    siteAllowlist: els.siteAllowlist.value.split("\n").map(s => s.trim()).filter(Boolean),
    historyEnabled: els.historyEnabled.checked,
    historyLimit: Number(els.historyLimit.value)
  };

  const resp = await sendMessage({ type: "SAVE_SETTINGS", settings });
  els.saveBtn.disabled = false;

  if (resp?.ok) {
    els.saveStatus.textContent = "✓ Settings saved.";
    setTimeout(() => { els.saveStatus.textContent = ""; }, 2500);
  } else {
    els.saveStatus.textContent = "Failed to save.";
  }
});

async function init() {
  const resp = await sendMessage({ type: "GET_SETTINGS" });
  if (!resp?.ok || !resp.settings) return;

  const s = resp.settings;
  els.enabled.checked = s.enabled;
  els.scanImages.checked = s.scanImages;
  els.scanVideos.checked = s.scanVideos;
  els.sensitivity.value = Math.round((s.sensitivity || 0.60) * 100);
  els.sensitivityValue.textContent = `${els.sensitivity.value}%`;
  els.siteBlocklist.value = (s.siteBlocklist || []).join("\n");
  els.siteAllowlist.value = (s.siteAllowlist || []).join("\n");
  els.historyEnabled.checked = s.historyEnabled;
  els.historyLimit.value = s.historyLimit || 120;
  els.historyLimitValue.textContent = els.historyLimit.value;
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
