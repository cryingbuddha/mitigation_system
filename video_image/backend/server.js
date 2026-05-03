const http = require("http");
const path = require("path");
const os = require("os");
const fsSync = require("fs");
const fs = require("fs/promises");
const { spawn } = require("child_process");

const PORT = Number(process.env.AI_DETECTOR_PORT || process.env.PORT || 8787);
const MAX_BODY_BYTES = Number(process.env.MAX_BODY_BYTES || 5_000_000);
const DEFAULT_THRESHOLD = Number(process.env.DEFAULT_THRESHOLD || 0.65);
const PRETRAINED_MODEL_ENABLED = process.env.PRETRAINED_MODEL_ENABLED !== "0";
const PRETRAINED_MODEL_ID =
  process.env.PRETRAINED_MODEL_ID || "dima806/deepfake_vs_real_image_detection";
const PRETRAINED_MODEL_WEIGHT = clampNumber(
  Number(process.env.PRETRAINED_MODEL_WEIGHT || 0.58),
  0,
  1,
  0.58
);
const PRETRAINED_MODEL_TIMEOUT_MS = clampNumber(
  Number(process.env.PRETRAINED_MODEL_TIMEOUT_MS || 90000),
  1000,
  180000,
  90000
);
const MODEL_VIDEO_FRAME_COUNT = clampNumber(
  Number(process.env.MODEL_VIDEO_FRAME_COUNT || 12),
  8,
  16,
  12
);
const PYTHON_BIN = process.env.PYTHON_BIN || "python";
const C2PA_ENABLED = process.env.C2PA_ENABLED !== "0";
const LOCAL_C2PA_TOOL_PATH = path.join(
  __dirname,
  "..",
  "tools",
  "c2patool",
  process.platform === "win32" ? "c2patool.exe" : "c2patool"
);
const C2PA_TOOL_PATH =
  process.env.C2PA_TOOL_PATH || (fsSync.existsSync(LOCAL_C2PA_TOOL_PATH) ? LOCAL_C2PA_TOOL_PATH : "c2patool");
const C2PA_TIMEOUT_MS = clampNumber(Number(process.env.C2PA_TIMEOUT_MS || 10000), 1000, 120000, 10000);
const MAX_C2PA_BYTES = clampNumber(Number(process.env.MAX_C2PA_BYTES || 16_000_000), 300_000, 50_000_000, 16_000_000);
const OFFICIAL_C2PA_TRUST_LIST =
  "https://raw.githubusercontent.com/c2pa-org/conformance-public/refs/heads/main/trust-list/C2PA-TRUST-LIST.pem";

const AI_HINT_REGEX = /(midjourney|stable[-_ ]?diffusion|dall[-_ ]?e|sora|runway|deepfake|ai[-_ ]?generated|synthetic|prompt=|seed=|rendered)/i;
const STOCK_STYLE_HINT_REGEX = /(ultra[-_ ]?realistic|cinematic|8k|studio[-_ ]?quality|trending on artstation|digital art)/i;

const server = http.createServer(async (req, res) => {
  setCorsHeaders(res);

  if (req.method === "OPTIONS") {
    res.writeHead(204);
    res.end();
    return;
  }

  const requestUrl = new URL(req.url || "/", `http://${req.headers.host || "localhost"}`);

  if (req.method === "GET" && requestUrl.pathname === "/") {
    sendJson(res, 200, {
      ok: true,
      service: "ai-media-detector-api",
      message: "Service is running.",
      capabilities: {
        pretrainedModel: {
          enabled: PRETRAINED_MODEL_ENABLED,
          modelId: PRETRAINED_MODEL_ID,
          mode: "multi-frame classification (images + sampled video frames)",
          frameCount: MODEL_VIDEO_FRAME_COUNT
        },
        c2pa: {
          enabled: C2PA_ENABLED,
          tool: C2PA_TOOL_PATH,
          trustList: OFFICIAL_C2PA_TRUST_LIST
        }
      },
      endpoints: {
        health: "/health",
        detect: "POST /detect",
        demo: "/demo"
      }
    });
    return;
  }

  if (req.method === "GET" && requestUrl.pathname === "/health") {
    sendJson(res, 200, {
      ok: true,
      service: "ai-media-detector-api",
      version: "0.2.0"
    });
    return;
  }

  if (req.method === "GET" && requestUrl.pathname === "/demo") {
    sendDemoPage(res);
    return;
  }

  if (req.method === "POST" && requestUrl.pathname === "/detect") {
    try {
      const body = await readJsonBody(req, MAX_BODY_BYTES);
      const detection = await scorePayload(body, DEFAULT_THRESHOLD);
      sendJson(res, 200, detection);
    } catch (error) {
      sendJson(res, 400, {
        error: "bad_request",
        message: String(error)
      });
    }
    return;
  }

  sendJson(res, 404, {
    error: "not_found",
    message: "Use GET /, GET /health, GET /demo, or POST /detect"
  });
});

server.on("error", (error) => {
  void handleServerError(error);
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`[ai-media-detector-api] listening on http://127.0.0.1:${PORT}`);
});

async function handleServerError(error) {
  if (!error || error.code !== "EADDRINUSE") {
    console.error("[ai-media-detector-api] failed to start:", error);
    process.exit(1);
    return;
  }

  const existingDetectorIsRunning = await isExpectedServiceRunning(PORT);

  if (existingDetectorIsRunning) {
    console.log(
      `[ai-media-detector-api] existing instance detected on http://127.0.0.1:${PORT}; using that process.`
    );
    process.exit(0);
    return;
  }

  console.error(`[ai-media-detector-api] port ${PORT} is already in use by another process.`);
  console.error("[ai-media-detector-api] stop that process or run with AI_DETECTOR_PORT=<port>.");
  process.exit(1);
}

async function isExpectedServiceRunning(port) {
  try {
    const response = await fetch(`http://127.0.0.1:${port}/health`);
    if (!response.ok) {
      return false;
    }

    const payload = await response.json();
    return Boolean(payload && payload.ok && payload.service === "ai-media-detector-api");
  } catch (_error) {
    return false;
  }
}

async function scorePayload(payload, threshold) {
  const kind = payload.kind === "video" ? "video" : "image";
  const src = safeLower(payload.src);
  const pageUrl = safeLower(payload.pageUrl);
  const textHints = safeLower(payload.textHints);
  const frameSamples = normalizeFrameSamples(payload.sample, payload.sampleFrames, kind);
  const sourceHintText = `${src} ${pageUrl} ${textHints}`;

  let score = 0;
  const reasons = [];

  if (AI_HINT_REGEX.test(sourceHintText)) {
    score += 0.34;
    reasons.push("Found known AI-generation terms in source metadata.");
  }

  if (STOCK_STYLE_HINT_REGEX.test(textHints)) {
    score += 0.16;
    reasons.push("Prompt-like style descriptors appear in nearby text.");
  }

  if (src.includes("?") && /(prompt|seed|sampler|cfg|steps)/i.test(src)) {
    score += 0.2;
    reasons.push("URL query fields resemble generation parameters.");
  }

  const host = extractHostname(src || pageUrl);
  if (/(midjourney|stability|openai|runway|replicate)/i.test(host)) {
    score += 0.14;
    reasons.push("Host/domain appears related to AI media pipelines.");
  }

  if (frameSamples.length > 0) {
    const maxHeuristicFrames = kind === "video" ? 6 : 1;
    const heuristicInspections = frameSamples.slice(0, maxHeuristicFrames).map((sample) => inspectSample(sample));
    const heuristicFrameScore =
      heuristicInspections.length > 0
        ? heuristicInspections.reduce((sum, item) => sum + item.score, 0) / heuristicInspections.length
        : 0;

    score += heuristicFrameScore;

    for (const frameInspection of heuristicInspections) {
      reasons.push(...frameInspection.reasons);
    }

    if (kind === "video" && frameSamples.length > 1) {
      reasons.push(`Heuristic stage sampled ${frameSamples.length} frames from video.`);
    }
  }

  if (kind === "video") {
    score += 0.05;
    reasons.push("Video-only heuristic confidence is conservative.");
  }

  const heuristicScore = clamp01(score);
  let blendedScore = heuristicScore;
  let detector = "local-heuristic-api-v1";
  let model = null;
  let c2pa = null;

  if (PRETRAINED_MODEL_ENABLED) {
    model = await runPretrainedModelInference(payload.sample, payload.sampleFrames, kind);

    if (model?.ok) {
      blendedScore = weightedBlend(heuristicScore, model.aiScore, PRETRAINED_MODEL_WEIGHT);
      detector = "heuristic+pretrained-model";
      reasons.push(
        `Pretrained model ${model.modelId} suggests AI score ${Math.round(model.aiScore * 100)}% on sampled media frames.`
      );

      if (kind === "video" && Number(model.frameCount || 0) > 1) {
        reasons.push(`Pretrained model aggregated ${model.frameCount} sampled video frames.`);
      }
    } else if (model?.error) {
      reasons.push(`Pretrained model unavailable: ${model.error}`);
    }
  }

  if (C2PA_ENABLED && typeof payload.src === "string" && /^https?:\/\//i.test(payload.src)) {
    c2pa = await inspectC2paProvenance(payload.src);

    if (c2pa?.available && c2pa.hasManifest) {
      reasons.push("C2PA manifest detected for this media.");

      if (c2pa.trustChecked) {
        reasons.push("C2PA trust validation was attempted with the official trust list.");
      }

      if (c2pa.claimsAiGenerated) {
        blendedScore = clamp01(blendedScore + 0.2);
        reasons.push("C2PA digital source type suggests algorithmic/trained media.");
      } else if (c2pa.claimsDigitalCapture) {
        blendedScore = clamp01(blendedScore - 0.12);
        reasons.push("C2PA digital source type suggests direct digital capture provenance.");
      }

      if (c2pa.validationIssue) {
        blendedScore = clamp01(blendedScore + 0.08);
        reasons.push("C2PA validation reported trust or integrity issues.");
      }

      detector = detector.includes("pretrained") ? "heuristic+pretrained-model+c2pa" : "heuristic+c2pa";
    } else if (c2pa?.available && !c2pa.hasManifest) {
      reasons.push("No C2PA manifest found in source media.");
    } else if (c2pa?.error) {
      reasons.push(`C2PA check unavailable: ${c2pa.error}`);
    }
  }

  if (reasons.length === 0) {
    reasons.push("No explicit synthetic markers found.");
  }

  return {
    score: blendedScore,
    confidence: blendedScore,
    isAIGenerated: blendedScore >= threshold,
    reasons,
    detector,
    heuristicScore,
    model,
    c2pa
  };
}

async function runPretrainedModelInference(sampleDataUrl, sampleFrames, kind) {
  const frames = normalizeFrameSamples(sampleDataUrl, sampleFrames, kind);

  if (frames.length === 0) {
    return {
      ok: false,
      error: "no media frame sample available"
    };
  }

  const scriptPath = path.join(__dirname, "ml_infer.py");
  const payload = {
    sample: frames[0],
    sampleFrames: frames,
    modelId: PRETRAINED_MODEL_ID,
    kind
  };

  return executePythonInference(scriptPath, payload, PRETRAINED_MODEL_TIMEOUT_MS);
}

function executePythonInference(scriptPath, payload, timeoutMs) {
  return new Promise((resolve) => {
    let done = false;
    let stdout = "";
    let stderr = "";

    const child = spawn(PYTHON_BIN, [scriptPath], {
      stdio: ["pipe", "pipe", "pipe"],
      env: {
        ...process.env,
        HF_MODEL_ID: PRETRAINED_MODEL_ID
      }
    });

    const finish = (value) => {
      if (done) {
        return;
      }

      done = true;
      clearTimeout(timer);
      resolve(value);
    };

    const timer = setTimeout(() => {
      child.kill();
      finish({
        ok: false,
        error: `timed out after ${timeoutMs}ms`
      });
    }, timeoutMs);

    child.stdout.on("data", (chunk) => {
      stdout += chunk.toString("utf8");
    });

    child.stderr.on("data", (chunk) => {
      stderr += chunk.toString("utf8");
    });

    child.on("error", (error) => {
      finish({
        ok: false,
        error: String(error)
      });
    });

    child.on("close", (code) => {
      const parsed = parseLastJsonLine(stdout);

      if (parsed && parsed.ok) {
        const parsedFrameScores = Array.isArray(parsed.frame_scores)
          ? parsed.frame_scores
              .map((item) => Number(item))
              .filter((item) => Number.isFinite(item))
              .map((item) => clamp01(item))
              .slice(0, MODEL_VIDEO_FRAME_COUNT)
          : [];

        finish({
          ok: true,
          aiScore: clamp01(Number(parsed.ai_score || 0)),
          modelId: parsed.model_id || PRETRAINED_MODEL_ID,
          topLabel: parsed.top_label || "",
          topScore: clamp01(Number(parsed.top_score || 0)),
          frameCount: clampNumber(Number(parsed.frame_count || parsedFrameScores.length || 1), 1, 64, 1),
          frameScores: parsedFrameScores
        });
        return;
      }

      const detail = parsed?.error || stderr.trim() || `python process exited with code ${code}`;

      finish({
        ok: false,
        error: safeMessage(detail)
      });
    });

    child.stdin.write(`${JSON.stringify(payload)}\n`);
    child.stdin.end();
  });
}

function parseLastJsonLine(text) {
  if (typeof text !== "string" || !text.trim()) {
    return null;
  }

  const lines = text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);

  for (let index = lines.length - 1; index >= 0; index -= 1) {
    try {
      return JSON.parse(lines[index]);
    } catch (_error) {
      continue;
    }
  }

  return null;
}

async function inspectC2paProvenance(sourceUrl) {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "ai-media-detector-c2pa-"));
  const localAssetPath = path.join(tmpDir, `asset${guessFileExtension(sourceUrl)}`);

  try {
    const fileBuffer = await fetchWithLimit(sourceUrl, MAX_C2PA_BYTES, C2PA_TIMEOUT_MS);
    await fs.writeFile(localAssetPath, fileBuffer);

    return await runC2paTool(localAssetPath, C2PA_TIMEOUT_MS);
  } catch (error) {
    return {
      available: false,
      error: safeMessage(error)
    };
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {
      /* ignore cleanup errors */
    });
  }
}

function runC2paTool(assetPath, timeoutMs) {
  return runC2paCommand(
    [assetPath, "trust", "--trust_anchors", OFFICIAL_C2PA_TRUST_LIST],
    timeoutMs,
    true
  ).then((trustedResult) => {
    if (trustedResult.available) {
      return trustedResult;
    }

    return runC2paCommand([assetPath], timeoutMs, false);
  });
}

function runC2paCommand(args, timeoutMs, trustMode) {
  return new Promise((resolve) => {
    let done = false;
    let stdout = "";
    let stderr = "";

    const child = spawn(C2PA_TOOL_PATH, args, {
      stdio: ["ignore", "pipe", "pipe"]
    });

    const finish = (value) => {
      if (done) {
        return;
      }

      done = true;
      clearTimeout(timer);
      resolve(value);
    };

    const timer = setTimeout(() => {
      child.kill();
      finish({
        available: false,
        error: `c2patool timed out after ${timeoutMs}ms`
      });
    }, timeoutMs);

    child.stdout.on("data", (chunk) => {
      stdout += chunk.toString("utf8");
    });

    child.stderr.on("data", (chunk) => {
      stderr += chunk.toString("utf8");
    });

    child.on("error", (error) => {
      finish({
        available: false,
        error: safeMessage(error)
      });
    });

    child.on("close", (code) => {
      const parsed = tryParseJson(stdout);

      if (!parsed) {
        finish({
          available: false,
          error: safeMessage(stderr || `c2patool exited with code ${code}`)
        });
        return;
      }

      finish(summarizeC2pa(parsed, trustMode));
    });
  });
}

function summarizeC2pa(report, trustMode) {
  const serialized = JSON.stringify(report).toLowerCase();
  const hasManifest =
    serialized.includes("active_manifest") || serialized.includes("manifests") || serialized.includes("c2pa");
  const claimsAiGenerated =
    serialized.includes("trainedalgorithmicmedia") || serialized.includes("algorithmicmedia");
  const claimsDigitalCapture = serialized.includes("digitalsourcetype/digitalcapture");
  const validationMentions = serialized.includes("validation_status");
  const validationIssue =
    validationMentions && /(untrusted|invalid|revoked|error|failed)/i.test(serialized);

  return {
    available: true,
    hasManifest,
    claimsAiGenerated,
    claimsDigitalCapture,
    validationIssue,
    trustChecked: Boolean(trustMode)
  };
}

async function fetchWithLimit(url, maxBytes, timeoutMs) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(url, {
      signal: controller.signal
    });

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    const body = response.body;
    if (!body || typeof body.getReader !== "function") {
      const fallback = Buffer.from(await response.arrayBuffer());
      if (fallback.length > maxBytes) {
        throw new Error(`asset exceeds ${maxBytes} bytes`);
      }

      return fallback;
    }

    const reader = body.getReader();
    const chunks = [];
    let total = 0;

    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }

      const part = Buffer.from(value);
      total += part.length;

      if (total > maxBytes) {
        throw new Error(`asset exceeds ${maxBytes} bytes`);
      }

      chunks.push(part);
    }

    return Buffer.concat(chunks);
  } finally {
    clearTimeout(timer);
  }
}

function weightedBlend(heuristicScore, modelScore, modelWeight) {
  const weight = clamp01(modelWeight);
  return clamp01(heuristicScore * (1 - weight) + modelScore * weight);
}

function normalizeFrameSamples(primarySample, sampleFrames, kind) {
  const maxFrames = kind === "video" ? MODEL_VIDEO_FRAME_COUNT : 1;
  const frames = [];

  if (typeof primarySample === "string" && primarySample.startsWith("data:image/")) {
    frames.push(primarySample);
  }

  if (Array.isArray(sampleFrames)) {
    for (const frame of sampleFrames) {
      if (typeof frame !== "string" || !frame.startsWith("data:image/")) {
        continue;
      }

      if (!frames.includes(frame)) {
        frames.push(frame);
      }

      if (frames.length >= maxFrames) {
        break;
      }
    }
  }

  return frames.slice(0, maxFrames);
}

function tryParseJson(text) {
  try {
    return JSON.parse(String(text || "").trim());
  } catch (_error) {
    return null;
  }
}

function guessFileExtension(urlValue) {
  try {
    const pathname = new URL(urlValue).pathname.toLowerCase();

    if (pathname.endsWith(".png")) {
      return ".png";
    }

    if (pathname.endsWith(".webp")) {
      return ".webp";
    }

    if (pathname.endsWith(".mp4")) {
      return ".mp4";
    }

    if (pathname.endsWith(".mov")) {
      return ".mov";
    }

    if (pathname.endsWith(".mkv")) {
      return ".mkv";
    }

    return ".jpg";
  } catch (_error) {
    return ".jpg";
  }
}

function safeMessage(error) {
  return String(error || "unknown error").replace(/\s+/g, " ").trim().slice(0, 240);
}

function inspectSample(dataUrl) {
  const reasons = [];
  let score = 0;

  const commaIndex = dataUrl.indexOf(",");
  if (commaIndex === -1) {
    return {
      score,
      reasons
    };
  }

  const base64Section = dataUrl.slice(commaIndex + 1);
  const trimmedBase64 = base64Section.replace(/\s+/g, "");

  if (trimmedBase64.length > 320000) {
    score += 0.05;
    reasons.push("Sample payload size is unusually large for thumbnail data.");
  }

  try {
    const sampleBytes = Buffer.from(trimmedBase64.slice(0, 45000), "base64");

    if (sampleBytes.length > 128) {
      let nearNeighborCount = 0;

      for (let index = 1; index < sampleBytes.length; index += 1) {
        if (Math.abs(sampleBytes[index] - sampleBytes[index - 1]) <= 1) {
          nearNeighborCount += 1;
        }
      }

      const smoothRatio = nearNeighborCount / Math.max(1, sampleBytes.length - 1);

      if (smoothRatio > 0.34) {
        score += 0.12;
        reasons.push("Byte-level continuity suggests aggressively smoothed content.");
      }
    }
  } catch (_error) {
    reasons.push("Sample decoding failed; skipped byte analysis.");
  }

  return {
    score: clamp01(score),
    reasons
  };
}

function extractHostname(value) {
  if (typeof value !== "string" || !value.trim()) {
    return "";
  }

  const maybeUrl = value.includes("://") ? value : `https://${value}`;

  try {
    return new URL(maybeUrl).hostname.toLowerCase();
  } catch (_error) {
    return "";
  }
}

function safeLower(value) {
  return typeof value === "string" ? value.toLowerCase() : "";
}

function clamp01(value) {
  if (!Number.isFinite(value)) {
    return 0;
  }

  return Math.max(0, Math.min(1, value));
}

function clampNumber(value, min, max, fallback) {
  if (!Number.isFinite(value)) {
    return fallback;
  }

  return Math.max(min, Math.min(max, value));
}

function setCorsHeaders(res) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type, Authorization");
}

function sendJson(res, statusCode, data) {
  res.writeHead(statusCode, {
    "Content-Type": "application/json; charset=utf-8"
  });
  res.end(JSON.stringify(data));
}

function sendDemoPage(res) {
  const html = `<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>AI Media Detector Demo</title>
    <style>
      body {
        margin: 0;
        font-family: "Segoe UI", Tahoma, Arial, sans-serif;
        background: #fff1e6;
        color: #3a2418;
      }

      main {
        max-width: 900px;
        margin: 24px auto;
        padding: 16px;
      }

      h1 {
        margin-top: 0;
      }

      .grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
        gap: 14px;
      }

      .card {
        background: #fff8f2;
        border: 1px solid #e1bca3;
        border-radius: 12px;
        padding: 12px;
      }

      img {
        width: 100%;
        border-radius: 8px;
      }

      .label {
        font-weight: 700;
        margin-bottom: 8px;
      }

      .tip {
        margin-top: 16px;
        font-size: 14px;
      }
    </style>
  </head>
  <body>
    <main>
      <h1>AI Media Detector Demo</h1>
      <p>This page includes one likely synthetic sample and one natural sample.</p>

      <div class="grid">
        <section class="card">
          <div class="label">Sample A (should usually be flagged)</div>
          <img
            src="https://picsum.photos/seed/ai-generated-portrait/900/560?prompt=midjourney&seed=8421"
            alt="ai generated portrait concept art, prompt based rendering"
            title="AI generated image with prompt and seed metadata"
          />
          <p>Caption: AI generated concept art with synthetic rendering style.</p>
        </section>

        <section class="card">
          <div class="label">Sample B (often lower score)</div>
          <img
            src="https://picsum.photos/seed/nature-sample/900/560"
            alt="landscape photo"
            title="Natural style photo"
          />
          <p>Caption: Standard landscape photo sample.</p>
        </section>
      </div>

      <p class="tip">
        If labels do not appear, lower sensitivity in the extension popup to around 45% and refresh this page.
      </p>
    </main>
  </body>
</html>`;

  res.writeHead(200, {
    "Content-Type": "text/html; charset=utf-8"
  });
  res.end(html);
}

function readJsonBody(req, maxBodyBytes) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let totalSize = 0;

    req.on("data", (chunk) => {
      totalSize += chunk.length;
      if (totalSize > maxBodyBytes) {
        reject(new Error("Request body too large"));
        req.destroy();
        return;
      }

      chunks.push(chunk);
    });

    req.on("end", () => {
      try {
        const raw = Buffer.concat(chunks).toString("utf8");
        const parsed = raw ? JSON.parse(raw) : {};
        resolve(parsed);
      } catch (_error) {
        reject(new Error("Invalid JSON body"));
      }
    });

    req.on("error", (error) => {
      reject(error);
    });
  });
}
