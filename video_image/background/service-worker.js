/**
 * Background Service Worker
 *
 * Routes detection requests to the offscreen document via BroadcastChannel,
 * manages settings, site policies, caching, and detection history.
 */

const DEFAULT_SETTINGS = {
  enabled: true,
  scanImages: true,
  scanVideos: true,
  sensitivity: 0.60,
  mode: "full",
  siteAllowlist: [],
  siteBlocklist: [],
  historyEnabled: true,
  historyLimit: 120
};

const DEFAULT_LOCAL_STATE = {
  historyItems: []
};

const CACHE_TTL_MS = 5 * 60 * 1000;
const MAX_CONCURRENT = 3;

const verificationCache = new Map();
const VERIFY_QUEUE = [];
let activeVerifications = 0;
let creatingOffscreenDocument = null;

/* ── BroadcastChannel for offscreen communication ── */
const analysisChannel = new BroadcastChannel("ai-detector-analysis");
const pendingAnalysis = new Map();
let analysisIdCounter = 0;

// Listen for results from offscreen
analysisChannel.onmessage = (event) => {
  const msg = event.data;
  if (!msg || msg.type !== "ANALYSIS_RESULT") return;
  const callback = pendingAnalysis.get(msg.analysisId);
  if (callback) {
    pendingAnalysis.delete(msg.analysisId);
    callback(msg.result);
  }
};

/* ─── offscreen document management ─── */

async function setupOffscreenDocument() {
  if (creatingOffscreenDocument) {
    await creatingOffscreenDocument;
    return;
  }
  creatingOffscreenDocument = (async () => {
    try {
      const exists = await chrome.offscreen.hasDocument();
      if (exists) return;
      await chrome.offscreen.createDocument({
        url: "offscreen.html",
        reasons: ["WORKERS"],
        justification: "Run C2PA and ML model detection"
      });
      // Wait for module + model to initialize
      await waitForOffscreenReady(20000);
    } catch (e) {
      if (!String(e).includes("single offscreen")) throw e;
    }
  })();
  await creatingOffscreenDocument;
  creatingOffscreenDocument = null;
}

function waitForOffscreenReady(timeoutMs) {
  return new Promise((resolve) => {
    const pingChannel = new BroadcastChannel("ai-detector-analysis");
    const start = Date.now();

    const onResp = (event) => {
      if (event.data && event.data.type === "PONG") {
        pingChannel.removeEventListener("message", onResp);
        console.log("[SW] Offscreen ready, model:", event.data.modelReady ? "YES" : "no");
        resolve();
      }
    };
    pingChannel.addEventListener("message", onResp);

    const tryPing = () => {
      if (Date.now() - start > timeoutMs) {
        pingChannel.removeEventListener("message", onResp);
        console.warn("[SW] Offscreen timeout, proceeding.");
        resolve();
        return;
      }
      pingChannel.postMessage({ type: "PING" });
      setTimeout(tryPing, 500);
    };
    setTimeout(tryPing, 500);
  });
}

function analyzeViaOffscreen(payload) {
  return new Promise((resolve) => {
    const analysisId = `a_${++analysisIdCounter}_${Date.now()}`;

    const timer = setTimeout(() => {
      pendingAnalysis.delete(analysisId);
      resolve({ ok: true, score: 0, status: "error", flagged: false, reasons: ["Analysis timed out (60s)"], detector: "error" });
    }, 60000);

    pendingAnalysis.set(analysisId, (result) => {
      clearTimeout(timer);
      resolve(result);
    });

    // Send via BroadcastChannel
    analysisChannel.postMessage({ ...payload, analysisId });
  });
}

/* ─── lifecycle ─── */

chrome.runtime.onInstalled.addListener(() => void ensureStorageShape());
chrome.runtime.onStartup.addListener(() => void ensureStorageShape());

/* ─── message router (from content scripts / popup) ─── */

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (!message || typeof message.type !== "string") return false;

  switch (message.type) {
    case "GET_SETTINGS":
      getSettings()
        .then(settings => sendResponse({ ok: true, settings }))
        .catch(e => sendResponse({ ok: false, error: String(e) }));
      return true;

    case "SAVE_SETTINGS":
      saveSettingsPatch(message.settings || {})
        .then(settings => sendResponse({ ok: true, settings }))
        .catch(e => sendResponse({ ok: false, error: String(e) }));
      return true;

    case "CAN_SCAN_PAGE":
      getSettings()
        .then(settings => {
          const policy = evaluateSitePolicy(message.pageUrl, settings);
          sendResponse({
            ok: true,
            allowed: Boolean(settings.enabled) && policy.allowed,
            policy
          });
        })
        .catch(e => sendResponse({ ok: false, error: String(e) }));
      return true;

    case "ANALYZE_MEDIA":
      void handleAnalyzeMedia(message, sendResponse);
      return true;

    case "ANALYZE_UPLOAD":
      void handleAnalyzeUpload(message, sendResponse);
      return true;

    case "GET_HISTORY":
      void handleGetHistory(message, sendResponse);
      return true;

    case "CLEAR_HISTORY":
      chrome.storage.local.set({ historyItems: [] })
        .then(() => sendResponse({ ok: true }))
        .catch(e => sendResponse({ ok: false, error: String(e) }));
      return true;

    case "LOG_DETECTION":
      getSettings()
        .then(settings => appendHistory(message.payload || {}, settings))
        .then(saved => sendResponse({ ok: true, saved }))
        .catch(e => sendResponse({ ok: false, error: String(e) }));
      return true;

    default:
      return false;
  }
});

/* ─── analyze media (queued) ─── */

async function handleAnalyzeMedia(message, sendResponse) {
  try {
    const settings = await getSettings();
    const payload = message.payload || {};
    const policy = evaluateSitePolicy(payload.pageUrl, settings);

    if (!settings.enabled || !policy.allowed) {
      sendResponse({
        ok: true,
        result: {
          flagged: false, score: 0, status: "disabled",
          detector: "skipped",
          reasons: [`Scanning disabled for ${policy.host || "this site"}.`],
          policy
        }
      });
      return;
    }

    // Cache check
    const cacheKey = `${payload.kind}|${payload.src}`;
    const cached = verificationCache.get(cacheKey);
    if (cached && Date.now() - cached.timestamp <= CACHE_TTL_MS) {
      sendResponse({ ok: true, result: { ...cached.result, cacheHit: true } });
      return;
    }

    VERIFY_QUEUE.push(async () => {
      try {
        await setupOffscreenDocument();
        const result = await analyzeViaOffscreen({
          type: "ANALYZE",
          url: payload.src,
          kind: payload.kind,
          pageUrl: payload.pageUrl,
          textHints: payload.textHints,
          sample: payload.sample,
          sampleFrames: payload.sampleFrames
        });

        if (result && result.ok) {
          verificationCache.set(cacheKey, { timestamp: Date.now(), result });
        }

        sendResponse({ ok: true, result: result || { status: "error", reasons: ["No response"] } });
      } catch (error) {
        sendResponse({
          ok: true,
          result: {
            flagged: false, score: 0, status: "error",
            detector: "error", reasons: [String(error)]
          }
        });
      }
    });

    processQueue();
  } catch (error) {
    sendResponse({ ok: false, error: String(error) });
  }
}

async function handleAnalyzeUpload(message, sendResponse) {
  try {
    await setupOffscreenDocument();
    const result = await analyzeViaOffscreen({
      type: "ANALYZE_UPLOAD",
      dataUrl: message.dataUrl,
      kind: message.kind || "image",
      fileName: message.fileName || "upload"
    });
    sendResponse({ ok: true, result: result || { status: "error" } });
  } catch (error) {
    sendResponse({ ok: false, error: String(error) });
  }
}

function processQueue() {
  while (activeVerifications < MAX_CONCURRENT && VERIFY_QUEUE.length > 0) {
    const task = VERIFY_QUEUE.shift();
    activeVerifications++;
    task().finally(() => {
      activeVerifications--;
      processQueue();
    });
  }
}

/* ─── history ─── */

async function handleGetHistory(message, sendResponse) {
  try {
    const limit = clampInt(message.limit, 1, 300, 40);
    const localState = await chrome.storage.local.get(DEFAULT_LOCAL_STATE);
    const items = Array.isArray(localState.historyItems) ? localState.historyItems : [];
    sendResponse({ ok: true, items: items.slice(0, limit) });
  } catch (e) {
    sendResponse({ ok: false, error: String(e) });
  }
}

async function appendHistory(payload, settings) {
  if (!settings.historyEnabled) return false;

  const item = {
    id: crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(16).slice(2, 10)}`,
    timestamp: Date.now(),
    kind: payload.kind === "video" ? "video" : "image",
    site: extractHostname(payload.pageUrl || payload.site || ""),
    pageUrl: safeStr(payload.pageUrl, 900),
    src: safeStr(payload.src, 1900),
    score: clamp01(Number(payload.score || 0)),
    status: payload.status || "unknown",
    detector: safeStr(payload.detector, 60) || "unknown",
    reasons: Array.isArray(payload.reasons) ? payload.reasons.slice(0, 3) : []
  };

  if (!item.src || !item.site) return false;

  const localState = await chrome.storage.local.get(DEFAULT_LOCAL_STATE);
  const existing = Array.isArray(localState.historyItems) ? localState.historyItems : [];

  const isDup = existing.slice(0, 25).some(
    e => e.src === item.src && e.kind === item.kind && Math.abs((e.timestamp || 0) - item.timestamp) < 8000
  );
  if (isDup) return false;

  const next = [item, ...existing].slice(0, settings.historyLimit);
  await chrome.storage.local.set({ historyItems: next });
  return true;
}

/* ─── settings ─── */

async function ensureStorageShape() {
  const raw = await chrome.storage.sync.get(DEFAULT_SETTINGS);
  const normalized = sanitizeSettings({ ...DEFAULT_SETTINGS, ...raw });
  await chrome.storage.sync.set(normalized);

  const local = await chrome.storage.local.get(DEFAULT_LOCAL_STATE);
  if (!Array.isArray(local.historyItems)) {
    await chrome.storage.local.set({ historyItems: [] });
  }
}

async function getSettings() {
  const raw = await chrome.storage.sync.get(DEFAULT_SETTINGS);
  return sanitizeSettings({ ...DEFAULT_SETTINGS, ...raw });
}

async function saveSettingsPatch(patch) {
  const current = await getSettings();
  const merged = sanitizeSettings({ ...current, ...(patch || {}) });
  await chrome.storage.sync.set(merged);
  return merged;
}

function sanitizeSettings(s) {
  return {
    enabled: Boolean(s.enabled),
    scanImages: Boolean(s.scanImages),
    scanVideos: Boolean(s.scanVideos),
    sensitivity: clampNum(s.sensitivity, 0.3, 0.95, 0.60),
    mode: ["full", "heuristic"].includes(s.mode) ? s.mode : "full",
    siteAllowlist: normalizeHostList(s.siteAllowlist),
    siteBlocklist: normalizeHostList(s.siteBlocklist),
    historyEnabled: Boolean(s.historyEnabled),
    historyLimit: clampInt(s.historyLimit, 20, 500, 120)
  };
}

/* ─── site policy ─── */

function evaluateSitePolicy(pageUrl, settings) {
  const host = extractHostname(pageUrl);
  if (!host) return { host: "unknown", allowed: true, reason: "unknown-host" };

  if (matchesRuleList(host, settings.siteBlocklist)) {
    return { host, allowed: false, reason: "deny-list" };
  }
  const al = settings.siteAllowlist || [];
  if (al.length > 0 && !matchesRuleList(host, al)) {
    return { host, allowed: false, reason: "not-allow-listed" };
  }
  return { host, allowed: true, reason: al.length > 0 ? "allow-list" : "default" };
}

function matchesRuleList(host, rules) {
  if (!Array.isArray(rules) || !host) return false;
  return rules.some(rule => {
    if (rule.startsWith("*.")) {
      const suffix = rule.slice(2);
      return host === suffix || host.endsWith(`.${suffix}`);
    }
    return host === rule;
  });
}

function normalizeHostList(value) {
  const raw = Array.isArray(value) ? value
    : typeof value === "string" ? value.split(/[\n,;]+/) : [];
  return [...new Set(raw.map(normalizeHostRule).filter(Boolean))];
}

function normalizeHostRule(value) {
  const r = safeStr(value, 240).toLowerCase();
  if (!r) return "";
  const wild = r.startsWith("*.");
  const h = extractHostname(wild ? r.slice(2) : r);
  return h ? (wild ? `*.${h}` : h) : "";
}

/* ─── utilities ─── */

function extractHostname(value) {
  if (typeof value !== "string" || !value.trim()) return "";
  const url = value.includes("://") ? value : `https://${value}`;
  try { return new URL(url).hostname.toLowerCase(); } catch { return ""; }
}

function clamp01(v) { return Math.max(0, Math.min(1, Number.isFinite(v) ? v : 0)); }
function clampNum(v, min, max, fb) { return Number.isFinite(v) ? Math.max(min, Math.min(max, v)) : fb; }
function clampInt(v, min, max, fb) { const n = Number(v); return Number.isFinite(n) ? Math.max(min, Math.min(max, Math.round(n))) : fb; }
function safeStr(v, max) { return typeof v === "string" ? v.trim().slice(0, max || 500) : ""; }
