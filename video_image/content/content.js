/**
 * Content Script — Media Discovery, Badge Rendering & Frame Capture
 *
 * Scans the page for images and videos, sends them through the detection
 * pipeline, and renders AI confidence badges on flagged media.
 */

const state = {
  settings: {
    enabled: true,
    scanImages: true,
    scanVideos: true,
    sensitivity: 0.60
  },
  pagePolicy: {
    allowed: true,
    reason: "default",
    host: location.hostname || "unknown"
  },
  inspected: new WeakSet(),
  observer: null,
  scanningActive: false,
  trackedMedia: new Set(),
  markerByElement: new WeakMap(),
  mediaKindByElement: new WeakMap(),
  positionSyncQueued: false,
  positionListenersAttached: false
};

boot();

async function boot() {
  const [settingsResponse, policyResponse] = await Promise.all([
    sendMessage({ type: "GET_SETTINGS" }),
    sendMessage({ type: "CAN_SCAN_PAGE", pageUrl: location.href })
  ]);

  if (settingsResponse?.ok && settingsResponse.settings) {
    state.settings = settingsResponse.settings;
  }

  if (policyResponse?.ok && policyResponse.policy) {
    state.pagePolicy = policyResponse.policy;
  }

  if (!state.positionListenersAttached) {
    window.addEventListener("scroll", scheduleMarkerPositionSync, { passive: true });
    window.addEventListener("resize", scheduleMarkerPositionSync);
    state.positionListenersAttached = true;
  }

  updateScanningState();

  chrome.storage.onChanged.addListener((changes, area) => {
    if (area !== "sync") return;
    state.settings = {
      ...state.settings,
      ...Object.fromEntries(
        Object.entries(changes).map(([key, value]) => [key, value.newValue])
      )
    };
    refreshPagePolicy()
      .catch(() => {})
      .finally(() => updateScanningState());
  });
}

async function refreshPagePolicy() {
  const response = await sendMessage({ type: "CAN_SCAN_PAGE", pageUrl: location.href });
  if (response?.ok && response.policy) {
    state.pagePolicy = response.policy;
  }
}

function updateScanningState() {
  const canScan = Boolean(state.settings.enabled) && Boolean(state.pagePolicy.allowed);

  if (!canScan) {
    if (state.observer) { state.observer.disconnect(); state.observer = null; }
    clearAllMarkers();
    state.scanningActive = false;
    return;
  }

  if (!state.scanningActive) {
    watchDomChanges();
    state.scanningActive = true;
  }

  scanDocument();
  scheduleMarkerPositionSync();
}

function clearAllMarkers() {
  for (const element of Array.from(state.trackedMedia)) {
    removeMarker(element);
    resetElementVisualState(element);
    state.inspected.delete(element);
  }
  state.trackedMedia.clear();
}

function scanDocument() {
  if (!state.settings.enabled || !state.pagePolicy.allowed) return;

  if (state.settings.scanImages) {
    document.querySelectorAll("img").forEach(img => inspectImage(img));
  }
  if (state.settings.scanVideos) {
    document.querySelectorAll("video").forEach(video => inspectVideo(video));
  }
  scheduleMarkerPositionSync();
}

function watchDomChanges() {
  if (state.observer) state.observer.disconnect();

  state.observer = new MutationObserver((mutations) => {
    for (const mutation of mutations) {
      for (const node of mutation.addedNodes) {
        if (!(node instanceof Element)) continue;
        if (node.tagName === "IMG" && state.settings.scanImages) inspectImage(node);
        if (node.tagName === "VIDEO" && state.settings.scanVideos) inspectVideo(node);
        if (state.settings.scanImages) node.querySelectorAll?.("img").forEach(img => inspectImage(img));
        if (state.settings.scanVideos) node.querySelectorAll?.("video").forEach(v => inspectVideo(v));
      }
    }
    scheduleMarkerPositionSync();
  });

  state.observer.observe(document.documentElement || document.body, {
    childList: true,
    subtree: true
  });
}

/* ─── image inspection ─── */

function inspectImage(img) {
  if (state.inspected.has(img)) return;

  const src = img.currentSrc || img.src || "";
  if (!src || src.startsWith("data:") || src.startsWith("blob:")) return;

  // Skip tiny images (icons, spacers)
  const rect = img.getBoundingClientRect();
  if (rect.width < 80 || rect.height < 60) return;

  state.inspected.add(img);
  state.trackedMedia.add(img);
  state.mediaKindByElement.set(img, "image");

  setMarker(img, { status: "analyzing", text: "Scanning..." });

  analyzeElement({ kind: "image", src, element: img })
    .then(result => applyAnalysisResult(img, "image", src, result))
    .catch(() => {
      setMarker(img, { status: "error", text: "Check failed" });
      updateElementVisualState(img, "error", 0);
    })
    .finally(() => scheduleMarkerPositionSync());
}

/* ─── video inspection ─── */

function inspectVideo(video) {
  if (state.inspected.has(video)) return;

  const src = video.currentSrc || video.src || video.querySelector("source")?.src || "";
  if (!src) return;

  state.inspected.add(video);
  state.trackedMedia.add(video);
  state.mediaKindByElement.set(video, "video");

  setMarker(video, { status: "analyzing", text: "Scanning video..." });

  const run = () => {
    analyzeElement({ kind: "video", src, element: video })
      .then(result => applyAnalysisResult(video, "video", src, result))
      .catch(() => {
        setMarker(video, { status: "error", text: "Check failed" });
        updateElementVisualState(video, "error", 0);
      })
      .finally(() => scheduleMarkerPositionSync());
  };

  if (video.readyState >= 2) {
    run();
  } else {
    video.addEventListener("loadeddata", run, { once: true });
  }
}

/* ─── analysis pipeline ─── */

async function analyzeElement({ kind, src, element }) {
  if (!state.pagePolicy.allowed) {
    return { flagged: false, score: 0, detector: "skipped", reasons: ["Disabled by policy."] };
  }

  const sample = captureSample(kind, element);
  const sampleFrames = kind === "video" ? captureVideoFrames(element, 6) : null;
  const textHints = gatherNearbyHints(element);

  const response = await sendMessage({
    type: "ANALYZE_MEDIA",
    payload: { kind, src, pageUrl: location.href, textHints, sample, sampleFrames }
  });

  if (!response?.ok || !response.result) {
    return { flagged: false, score: 0, detector: "error", reasons: [response?.error || "No result."] };
  }

  return response.result;
}

/* ─── apply results to UI ─── */

function applyAnalysisResult(element, kind, src, result) {
  const scorePct = Math.round(Number(result?.score || 0) * 100);
  const status = result?.status || "error";
  const reason = Array.isArray(result?.reasons) && result.reasons.length > 0 ? result.reasons[0] : "";

  if (status === "error" || result?.detector === "error") {
    setMarker(element, { status: "error", text: "Check failed", detail: reason });
    updateElementVisualState(element, "error", 0);
    return;
  }

  if (result?.detector === "skipped" || status === "disabled") {
    removeMarker(element);
    return;
  }

  const threshold = state.settings.sensitivity || 0.60;

  if (status === "ai-generated" || (result.flagged && scorePct >= threshold * 100)) {
    setMarker(element, {
      status: "ai",
      text: `⚠ AI Generated · ${scorePct}%`,
      detail: reason
    });
    updateElementVisualState(element, "ai", scorePct);
    logDetection(kind, src, result);
    return;
  }

  if (status === "uncertain") {
    setMarker(element, {
      status: "uncertain",
      text: `❓ Uncertain · ${scorePct}%`,
      detail: reason
    });
    updateElementVisualState(element, "uncertain", scorePct);
    return;
  }

  // Likely real — hide marker to avoid clutter
  removeMarker(element);
  updateElementVisualState(element, "clean", scorePct);
}

/* ─── marker management ─── */

function setMarker(element, payload) {
  const marker = getOrCreateMarker(element);
  const status = payload?.status || "analyzing";
  marker.className = `ai-media-detector-marker status-${status}`;
  marker.textContent = payload?.text || "Scanning...";
  if (payload?.detail) marker.title = payload.detail;
  else marker.removeAttribute("title");
  positionMarker(element, marker);
}

function getOrCreateMarker(element) {
  const existing = state.markerByElement.get(element);
  if (existing) return existing;
  const marker = document.createElement("div");
  marker.className = "ai-media-detector-marker status-analyzing";
  marker.textContent = "Scanning...";
  document.body.appendChild(marker);
  state.markerByElement.set(element, marker);
  return marker;
}

function removeMarker(element) {
  const marker = state.markerByElement.get(element);
  if (marker) {
    marker.remove();
    state.markerByElement.delete(element);
  }
  state.mediaKindByElement.delete(element);
}

function positionMarker(element, marker) {
  const rect = element.getBoundingClientRect();
  if (rect.width < 8 || rect.height < 8) {
    marker.style.display = "none";
    return;
  }

  const inViewport = rect.bottom > 0 && rect.right > 0 &&
    rect.top < window.innerHeight && rect.left < window.innerWidth;
  if (!inViewport) {
    marker.style.display = "none";
    return;
  }

  marker.style.display = "inline-flex";
  const top = window.scrollY + rect.top + 6;
  const left = window.scrollX + rect.left + 6;
  const maxWidth = Math.max(140, Math.min(360, Math.round(rect.width) - 12));
  marker.style.top = `${Math.max(0, Math.round(top))}px`;
  marker.style.left = `${Math.max(0, Math.round(left))}px`;
  marker.style.maxWidth = `${maxWidth}px`;
}

function updateElementVisualState(element, status, scorePct) {
  element.classList.add("ai-media-detector-reviewed");
  element.classList.toggle("ai-media-detector-flagged", status === "ai");
  element.classList.toggle("ai-media-detector-uncertain", status === "uncertain");
  element.classList.toggle("ai-media-detector-clean", status === "clean");
  element.setAttribute("data-ai-media-detector-score", `${scorePct}%`);
}

function resetElementVisualState(element) {
  element.classList.remove("ai-media-detector-reviewed", "ai-media-detector-flagged",
    "ai-media-detector-uncertain", "ai-media-detector-clean");
  element.removeAttribute("data-ai-media-detector-score");
}

/* ─── position sync ─── */

function scheduleMarkerPositionSync() {
  if (state.positionSyncQueued) return;
  state.positionSyncQueued = true;
  requestAnimationFrame(() => {
    state.positionSyncQueued = false;
    syncMarkerPositions();
  });
}

function syncMarkerPositions() {
  const stale = [];
  for (const element of state.trackedMedia) {
    const kind = state.mediaKindByElement.get(element);
    if (!element.isConnected || !shouldTrackKind(kind)) {
      stale.push(element);
      continue;
    }
    const marker = state.markerByElement.get(element);
    if (marker) positionMarker(element, marker);
  }
  for (const el of stale) {
    removeMarker(el);
    resetElementVisualState(el);
    state.trackedMedia.delete(el);
    state.inspected.delete(el);
  }
}

function shouldTrackKind(kind) {
  return kind === "video" ? Boolean(state.settings.scanVideos) : Boolean(state.settings.scanImages);
}

/* ─── frame capture ─── */

function captureSample(kind, element) {
  try {
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return null;

    let w, h;
    if (kind === "image") {
      w = element.naturalWidth || element.width;
      h = element.naturalHeight || element.height;
    } else {
      w = element.videoWidth || element.clientWidth;
      h = element.videoHeight || element.clientHeight;
    }
    if (!w || !h) return null;

    const target = fitIntoSquare(w, h, 224);
    canvas.width = target.width;
    canvas.height = target.height;
    ctx.drawImage(element, 0, 0, target.width, target.height);
    return canvas.toDataURL("image/jpeg", 0.85);
  } catch {
    return null;
  }
}

function captureVideoFrames(video, count) {
  try {
    if (!video || video.readyState < 2) return null;
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;

    const w = video.videoWidth || video.clientWidth;
    const h = video.videoHeight || video.clientHeight;
    if (!w || !h) return null;

    const target = fitIntoSquare(w, h, 224);
    canvas.width = target.width;
    canvas.height = target.height;

    // For now, capture current frame (seeking would need async handling)
    ctx.drawImage(video, 0, 0, target.width, target.height);
    const frame = canvas.toDataURL("image/jpeg", 0.80);
    return [frame];
  } catch {
    return null;
  }
}

function fitIntoSquare(width, height, maxSide) {
  const scale = Math.min(maxSide / width, maxSide / height, 1);
  return {
    width: Math.max(1, Math.floor(width * scale)),
    height: Math.max(1, Math.floor(height * scale))
  };
}

/* ─── helpers ─── */

function gatherNearbyHints(element) {
  const pieces = [];
  const alt = element.getAttribute("alt");
  if (alt) pieces.push(alt);
  const title = element.getAttribute("title");
  if (title) pieces.push(title);
  const figcaption = element.closest("figure")?.querySelector("figcaption")?.textContent;
  if (figcaption) pieces.push(figcaption);
  const parentText = element.parentElement?.textContent;
  if (parentText) pieces.push(parentText.slice(0, 220));
  return pieces.join(" ");
}

function logDetection(kind, src, result) {
  sendMessage({
    type: "LOG_DETECTION",
    payload: {
      kind, src,
      pageUrl: location.href,
      site: state.pagePolicy.host,
      score: result.score,
      status: result.status,
      detector: result.detector,
      reasons: result.reasons
    }
  }).catch(() => {});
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
