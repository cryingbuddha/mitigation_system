/**
 * Offscreen Document — Unified AI Media Detection Engine
 *
 * Runs three detection pipelines:
 *   1. C2PA Provenance Check (via binary JUMBF/C2PA header scan)
 *   2. ML Model Inference (via ONNX Runtime Web)
 *   3. Heuristic Analysis (URL patterns, metadata signals)
 *
 * Results are aggregated into a single weighted score.
 */

import * as ort from "./vendor/onnxruntime/ort.wasm.bundle.min.mjs";

/* ─── constants ─── */

const MAX_MEDIA_SIZE_BYTES = 30 * 1024 * 1024;

const AI_HINT_REGEX =
  /(midjourney|stable[-_ ]?diffusion|dall[-_ ]?e|sora|runway|deepfake|ai[-_ ]?generated|synthetic|prompt=|seed=|rendered|generative|flux|imagen|pika|kling|luma)/i;

const STOCK_STYLE_HINT_REGEX =
  /(ultra[-_ ]?realistic|cinematic|8k|studio[-_ ]?quality|trending on artstation|digital art|unreal engine|octane render)/i;

const AI_GENERATOR_NAMES = [
  "firefly", "midjourney", "dall-e", "stable diffusion", "generative ai",
  "openai", "runway", "pika", "kling", "luma", "sora", "flux", "imagen"
];

const C2PA_MARKER = new Uint8Array([0x63, 0x32, 0x70, 0x61]); // "c2pa"
const JUMBF_MARKER = new Uint8Array([0x6A, 0x75, 0x6D, 0x62]); // "jumb"

/* ─── ONNX Runtime state ─── */

let ortSession = null;
let ortLoading = null;
const MODEL_INPUT_SIZE = 224;

/* ─── BroadcastChannel message listener ─── */

const analysisChannel = new BroadcastChannel("ai-detector-analysis");

analysisChannel.onmessage = async (event) => {
  const message = event.data;
  if (!message || !message.type) return;

  // Readiness ping
  if (message.type === "PING") {
    const session = ortSession; // Check if model already loaded
    analysisChannel.postMessage({ type: "PONG", modelReady: !!session });
    return;
  }

  // Analysis requests
  if (message.type === "ANALYZE" || message.type === "ANALYZE_UPLOAD") {
    const analysisId = message.analysisId;
    console.log("[Offscreen] Received:", message.type, analysisId);

    let result;
    try {
      if (message.type === "ANALYZE") {
        result = await runFullPipeline({
          url: message.url,
          mediaType: message.kind || "image",
          textHints: message.textHints || "",
          pageUrl: message.pageUrl || "",
          sampleDataUrl: message.sample || null,
          sampleFrames: message.sampleFrames || null
        });
      } else {
        result = await runFullPipeline({
          url: message.fileName || "upload",
          mediaType: message.kind || "image",
          textHints: "",
          pageUrl: "",
          sampleDataUrl: message.dataUrl || null,
          sampleFrames: null,
          isUpload: true
        });
      }
    } catch (error) {
      result = makeError(error, message.url || message.fileName || "");
    }

    console.log("[Offscreen] Result:", analysisId, "score:", result?.score?.toFixed(2), "status:", result?.status, "detector:", result?.detector);

    // Send result back via BroadcastChannel
    analysisChannel.postMessage({
      type: "ANALYSIS_RESULT",
      analysisId,
      result
    });
  }
};

console.log("[Offscreen] BroadcastChannel listener registered.");

// Eagerly init the model on load
(async () => {
  try {
    console.log("[Offscreen] Pre-loading ONNX model...");
    const session = await getOrtSession();
    if (session) {
      console.log("[Offscreen] ✓ Model ready. Inputs:", session.inputNames, "Outputs:", session.outputNames);
    } else {
      console.warn("[Offscreen] Model not available — heuristic-only mode.");
    }
  } catch (e) {
    console.warn("[Offscreen] Model pre-load failed:", e);
  }
})();


/* ─── unified pipeline ─── */

async function runFullPipeline(ctx) {
  const checkedAt = new Date().toISOString();

  // Run all three checks in parallel
  const [c2paResult, modelResult, heuristicResult] = await Promise.allSettled([
    runC2paCheck(ctx),
    runModelCheck(ctx),
    runHeuristicCheck(ctx)
  ]);

  const c2pa = c2paResult.status === "fulfilled" ? c2paResult.value : { available: false, error: String(c2paResult.reason) };
  const model = modelResult.status === "fulfilled" ? modelResult.value : { ok: false, error: String(modelResult.reason) };
  const heuristic = heuristicResult.status === "fulfilled" ? heuristicResult.value : { score: 0, reasons: [] };

  // Aggregate scores
  const aggregated = aggregateScores(c2pa, model, heuristic);

  return {
    ok: true,
    score: aggregated.score,
    status: aggregated.status,
    flagged: aggregated.score >= 0.60,
    reason: aggregated.reason,
    reasons: aggregated.reasons,
    detector: aggregated.detector,
    sourceUrl: ctx.url,
    checkedAt,
    breakdown: {
      c2pa,
      model: model.ok ? { aiScore: model.aiScore, topLabel: model.topLabel } : { error: model.error || "unavailable" },
      heuristic: { score: heuristic.score }
    }
  };
}

/* ─── score aggregation ─── */

function aggregateScores(c2pa, model, heuristic) {
  const reasons = [...(heuristic.reasons || [])];
  let detector = "heuristic";

  // C2PA is authoritative when present
  if (c2pa.available && c2pa.hasManifest) {
    reasons.unshift("C2PA Content Credentials found in media.");

    if (c2pa.claimsAiGenerated) {
      reasons.unshift("C2PA manifest confirms AI generation.");
      return {
        score: 0.95,
        status: "ai-generated",
        reason: "C2PA manifest confirms AI generation.",
        reasons,
        detector: "c2pa"
      };
    }

    if (c2pa.claimsDigitalCapture) {
      reasons.unshift("C2PA manifest indicates authentic digital capture.");
      const modelPenalty = model.ok ? Math.max(0, model.aiScore - 0.25) : 0;
      return {
        score: clamp01(Math.max(modelPenalty, heuristic.score * 0.3)),
        status: "likely-real",
        reason: "C2PA provenance indicates authentic content.",
        reasons,
        detector: "c2pa+model"
      };
    }
  }

  // No authoritative C2PA — blend model + heuristic
  if (model.ok && typeof model.aiScore === "number") {
    // Use max of model and heuristic when heuristic has strong signals
    // This prevents the model from suppressing known-AI-domain signals
    const weightedModel = model.aiScore * 0.80;
    const blended = heuristic.score >= 0.35
      ? clamp01(Math.max(weightedModel, heuristic.score))
      : clamp01(model.aiScore * 0.72 + heuristic.score * 0.28);
    detector = "model+heuristic";
    reasons.push(`ML model suggests ${Math.round(model.aiScore * 100)}% AI probability.`);

    if (c2pa.available && !c2pa.hasManifest) {
      reasons.push("No C2PA manifest found (most web images lack this).");
    }

    const status = blended >= 0.65 ? "ai-generated"
      : blended >= 0.40 ? "uncertain"
      : "likely-real";

    return {
      score: blended,
      status,
      reason: blended >= 0.60
        ? "AI generation indicators detected."
        : "No strong AI generation indicators.",
      reasons,
      detector
    };
  }

  // Model unavailable — heuristic only
  if (model.error) {
    reasons.push(`ML model unavailable: ${model.error}`);
  }

  const status = heuristic.score >= 0.55 ? "ai-generated"
    : heuristic.score >= 0.30 ? "uncertain"
    : "likely-real";

  return {
    score: heuristic.score,
    status,
    reason: heuristic.score >= 0.60
      ? "Heuristic signals suggest AI generation."
      : "No strong AI generation indicators from heuristic analysis.",
    reasons,
    detector: "heuristic"
  };
}

/* ─────────────────────────────────────────────
   PIPELINE 1: C2PA Binary Check
   ───────────────────────────────────────────── */

async function runC2paCheck(ctx) {
  try {
    let bytes;
    if (ctx.isUpload && ctx.sampleDataUrl) {
      const resp = await fetch(ctx.sampleDataUrl);
      const ab = await resp.arrayBuffer();
      bytes = new Uint8Array(ab);
    } else if (ctx.url && /^https?:\/\//i.test(ctx.url)) {
      bytes = await fetchFirstBytes(ctx.url, 65536);
    } else {
      return { available: false, error: "No URL for C2PA check." };
    }

    if (!bytes || bytes.length < 32) {
      return { available: true, hasManifest: false };
    }

    const hasC2pa = findMarker(bytes, C2PA_MARKER) || findMarker(bytes, JUMBF_MARKER);
    if (!hasC2pa) {
      return { available: true, hasManifest: false };
    }

    // Check for AI generation indicators in the raw bytes
    const textSlice = new TextDecoder("utf-8", { fatal: false }).decode(bytes);
    const lowerText = textSlice.toLowerCase();

    const claimsAiGenerated =
      lowerText.includes("trainedalgorithmicmedia") ||
      lowerText.includes("algorithmicmedia") ||
      lowerText.includes("compositewithtrainedalgoritmic") ||
      AI_GENERATOR_NAMES.some(name => lowerText.includes(name));

    const claimsDigitalCapture =
      lowerText.includes("digitalsourcetype/digitalcapture") ||
      lowerText.includes("digitalcapture");

    return {
      available: true,
      hasManifest: true,
      claimsAiGenerated,
      claimsDigitalCapture,
      validationIssue: false
    };
  } catch (error) {
    return { available: false, error: safeMsg(error) };
  }
}

function findMarker(bytes, marker) {
  const len = bytes.length - marker.length;
  for (let i = 0; i <= len; i++) {
    let match = true;
    for (let j = 0; j < marker.length; j++) {
      if (bytes[i + j] !== marker[j]) { match = false; break; }
    }
    if (match) return true;
  }
  return false;
}

async function fetchFirstBytes(url, maxBytes) {
  try {
    const resp = await fetch(url, {
      method: "GET",
      credentials: "omit",
      cache: "no-store",
      headers: { Range: `bytes=0-${maxBytes - 1}` }
    });
    if (!resp.ok && resp.status !== 206) {
      // Fallback: full fetch then slice
      const fullResp = await fetch(url, { credentials: "omit", cache: "no-store" });
      if (!fullResp.ok) throw new Error(`HTTP ${fullResp.status}`);
      const ab = await fullResp.arrayBuffer();
      return new Uint8Array(ab.slice(0, maxBytes));
    }
    const ab = await resp.arrayBuffer();
    return new Uint8Array(ab.slice(0, maxBytes));
  } catch (e) {
    return null;
  }
}

/* ─────────────────────────────────────────────
   PIPELINE 2: ML Model Inference (ONNX Runtime)
   ───────────────────────────────────────────── */

async function runModelCheck(ctx) {
  try {
    const imageBlob = await getImageBlob(ctx);
    if (!imageBlob) {
      return { ok: false, error: "Could not obtain image data for model." };
    }

    const session = await getOrtSession();
    if (!session) {
      return { ok: false, error: "ONNX model not available." };
    }

    const tensor = await preprocessImage(imageBlob);
    const feeds = {};
    const inputName = session.inputNames[0];
    feeds[inputName] = tensor;

    const output = await session.run(feeds);
    const outputName = session.outputNames[0];
    const logits = output[outputName].data;

    // Apply softmax
    const probs = softmax(Array.from(logits));

    // The model outputs: [realism_score, deepfake_score]
    // id2label from config.json: 0 = "Realism", 1 = "Deepfake"
    const aiScore = probs.length >= 2 ? probs[1] : probs[0];
    const topIdx = probs.indexOf(Math.max(...probs));
    const labels = ["Realism", "Deepfake"];
    const topLabel = labels[topIdx] || `class_${topIdx}`;

    return {
      ok: true,
      aiScore: clamp01(aiScore),
      topLabel,
      topScore: clamp01(probs[topIdx])
    };
  } catch (error) {
    return { ok: false, error: safeMsg(error) };
  }
}

async function getImageBlob(ctx) {
  if (ctx.sampleDataUrl) {
    const resp = await fetch(ctx.sampleDataUrl);
    return await resp.blob();
  }
  if (ctx.sampleFrames && Array.isArray(ctx.sampleFrames) && ctx.sampleFrames.length > 0) {
    const resp = await fetch(ctx.sampleFrames[0]);
    return await resp.blob();
  }
  if (ctx.url && /^https?:\/\//i.test(ctx.url)) {
    const resp = await fetch(ctx.url, { credentials: "omit", cache: "no-store" });
    if (!resp.ok) return null;
    return await resp.blob();
  }
  return null;
}

async function preprocessImage(blob) {
  const bitmap = await createImageBitmap(blob);
  const canvas = new OffscreenCanvas(MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
  const ctx2d = canvas.getContext("2d");
  ctx2d.drawImage(bitmap, 0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
  bitmap.close();

  const imageData = ctx2d.getImageData(0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
  const pixels = imageData.data;
  const totalPixels = MODEL_INPUT_SIZE * MODEL_INPUT_SIZE;

  // ViT normalization from preprocessor_config.json: mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]
  // rescale_factor = 1/255 (applied first, then normalize)
  const mean = [0.5, 0.5, 0.5];
  const std = [0.5, 0.5, 0.5];

  // CHW format: [1, 3, 224, 224]
  const floatData = new Float32Array(3 * totalPixels);
  for (let i = 0; i < totalPixels; i++) {
    const r = pixels[i * 4] / 255.0;
    const g = pixels[i * 4 + 1] / 255.0;
    const b = pixels[i * 4 + 2] / 255.0;
    floatData[i] = (r - mean[0]) / std[0];
    floatData[totalPixels + i] = (g - mean[1]) / std[1];
    floatData[2 * totalPixels + i] = (b - mean[2]) / std[2];
  }

  return new ort.Tensor("float32", floatData, [1, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE]);
}

async function getOrtSession() {
  if (ortSession) return ortSession;
  if (ortLoading) return ortLoading;

  ortLoading = (async () => {
    try {
      if (!ort || !ort.InferenceSession) {
        console.error("[AI Detector] ONNX Runtime module not loaded correctly.");
        return null;
      }

      console.log("[AI Detector] Initializing ONNX Runtime...");

      // Configure WASM paths to point to vendor directory
      const wasmDir = chrome.runtime.getURL("vendor/onnxruntime/");
      ort.env.wasm.wasmPaths = wasmDir;
      // Use single thread to avoid SharedArrayBuffer requirement
      ort.env.wasm.numThreads = 1;
      // Disable proxy to keep things simple
      ort.env.wasm.proxy = false;

      console.log("[AI Detector] WASM paths:", wasmDir);

      // Fetch model as ArrayBuffer (more reliable than URL-based loading in extensions)
      const modelUrl = chrome.runtime.getURL("models/deepfake_vs_real.onnx");
      console.log("[AI Detector] Fetching model from:", modelUrl);

      const modelResp = await fetch(modelUrl);
      if (!modelResp.ok) {
        console.error("[AI Detector] Model fetch failed:", modelResp.status);
        return null;
      }

      const modelBuffer = await modelResp.arrayBuffer();
      console.log("[AI Detector] Model loaded:", (modelBuffer.byteLength / (1024*1024)).toFixed(1), "MB");

      ortSession = await ort.InferenceSession.create(modelBuffer, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all"
      });

      console.log("[AI Detector] ✓ ONNX session created. Inputs:", ortSession.inputNames, "Outputs:", ortSession.outputNames);
      return ortSession;
    } catch (error) {
      console.error("[AI Detector] ✗ Failed to load ONNX model:", error);
      ortSession = null;
      return null;
    } finally {
      ortLoading = null;
    }
  })();

  return ortLoading;
}

function softmax(arr) {
  const max = Math.max(...arr);
  const exps = arr.map(x => Math.exp(x - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map(x => x / sum);
}

/* ─────────────────────────────────────────────
   PIPELINE 3: Heuristic Analysis
   ───────────────────────────────────────────── */

async function runHeuristicCheck(ctx) {
  let score = 0;
  const reasons = [];

  const src = (ctx.url || "").toLowerCase();
  const pageUrl = (ctx.pageUrl || "").toLowerCase();
  const hints = (ctx.textHints || "").toLowerCase();
  const combined = `${src} ${pageUrl} ${hints}`;

  if (AI_HINT_REGEX.test(combined)) {
    score += 0.45;
    reasons.push("Known AI-generation terms found in URL or nearby text.");
  }

  if (STOCK_STYLE_HINT_REGEX.test(hints)) {
    score += 0.14;
    reasons.push("Prompt-like style descriptors found in nearby text.");
  }

  if (src.includes("?") && /(prompt|seed|sampler|cfg|steps)/i.test(src)) {
    score += 0.18;
    reasons.push("URL query parameters resemble generation metadata.");
  }

  // Check if page URL path contains AI tool names (e.g., reddit.com/r/midjourney)
  const urlPath = (pageUrl + " " + src).toLowerCase();
  if (/(\/r\/midjourney|\/r\/stablediffusion|\/r\/dalle|\/r\/deepdream|\/r\/aiart|\/r\/aigenerated)/i.test(urlPath)) {
    score += 0.25;
    reasons.push("Page is an AI art community.");
  }

  const srcHost = extractHostname(src);
  const pageHost = extractHostname(pageUrl);
  const AI_DOMAIN_RE = /(midjourney|stability|openai|runway|replicate|civitai|tensor\.art|lexica|thispersondoesnotexist|thisartworkdoesnotexist|generated\.photos|deepai\.org|craiyon|dreamstudio|nightcafe|playgroundai|leonardo\.ai)/i;
  if (AI_DOMAIN_RE.test(srcHost) || AI_DOMAIN_RE.test(pageHost)) {
    score += 0.40;
    reasons.push("Domain is a known AI media generator.");
  }

  // Pixel-level analysis if sample available
  if (ctx.sampleDataUrl) {
    const pixelResult = await analyzePixels(ctx.sampleDataUrl);
    score += pixelResult.score;
    reasons.push(...pixelResult.reasons);
  }

  return { score: clamp01(score), reasons };
}

async function analyzePixels(dataUrl) {
  try {
    const resp = await fetch(dataUrl);
    const blob = await resp.blob();
    const bitmap = await createImageBitmap(blob);

    const size = 96;
    const canvas = new OffscreenCanvas(size, size);
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(bitmap, 0, 0, size, size);
    bitmap.close();

    const data = ctx.getImageData(0, 0, size, size).data;
    let smoothCount = 0;
    let saturated = 0;
    const total = size * size;

    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const i = (y * size + x) * 4;
        const r = data[i], g = data[i + 1], b = data[i + 2];

        if (r > 246 || g > 246 || b > 246 || r < 8 || g < 8 || b < 8) {
          saturated++;
        }

        if (x < size - 1) {
          const ni = i + 4;
          const dr = Math.abs(r - data[ni]);
          const dg = Math.abs(g - data[ni + 1]);
          const db = Math.abs(b - data[ni + 2]);
          if ((dr + dg + db) / 3 < 3) smoothCount++;
        }
      }
    }

    let score = 0;
    const reasons = [];
    const smoothRatio = smoothCount / Math.max(1, (size - 1) * size);
    const satRatio = saturated / total;

    if (smoothRatio > 0.55) {
      score += 0.12;
      reasons.push("Image has unusually smooth pixel transitions.");
    }
    if (satRatio > 0.30) {
      score += 0.08;
      reasons.push("High ratio of extreme pixel values detected.");
    }

    return { score: clamp01(score), reasons };
  } catch {
    return { score: 0, reasons: [] };
  }
}

/* ─── utilities ─── */

function extractHostname(value) {
  if (typeof value !== "string" || !value.trim()) return "";
  const url = value.includes("://") ? value : `https://${value}`;
  try { return new URL(url).hostname.toLowerCase(); } catch { return ""; }
}

function clamp01(v) {
  return Math.max(0, Math.min(1, Number.isFinite(v) ? v : 0));
}

function safeMsg(e) {
  return String(e?.message || e || "unknown error").slice(0, 200);
}

function makeError(error, url) {
  return {
    ok: true,
    score: 0,
    status: "error",
    flagged: false,
    reason: safeMsg(error),
    reasons: [safeMsg(error)],
    detector: "error",
    sourceUrl: url || "",
    checkedAt: new Date().toISOString(),
    breakdown: {}
  };
}
