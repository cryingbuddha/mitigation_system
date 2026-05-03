# AI Media Detector Extension

Browser extension that detects AI-generated images and videos in real-time using **three detection methods**:

1. **C2PA Provenance** — Scans media for C2PA Content Credentials and checks for AI generation indicators
2. **ML Model** — Runs a deepfake detection model (ONNX) directly in the browser via ONNX Runtime Web
3. **Heuristic Analysis** — URL patterns, metadata signals, and pixel-level smoothness analysis

Version: `0.3.0` · All detection runs **client-side** — no data leaves your browser.

## Quick Start

### 1. Install dependencies

```bash
cd f:\video
npm install
```

### 2. Run setup

```bash
npm run setup
```

This copies ONNX Runtime Web files to `vendor/` for the extension to use.

### 3. (Optional) Download ML model

```bash
node scripts/download-model.mjs
```

Downloads a deepfake detection model (~22MB). Without the model, the extension still works using C2PA + heuristic detection.

### 4. Load in Chrome/Edge

1. Open `chrome://extensions` (or `edge://extensions`)
2. Enable **Developer mode**
3. Click **Load unpacked**
4. Select this folder (`f:\video`)
5. Pin the extension icon

## How It Works

When you visit any webpage:

1. The content script discovers `<img>` and `<video>` elements
2. For each media element, it captures a sample frame and sends it to the detection pipeline
3. The offscreen document runs three checks in parallel:
   - **C2PA**: Scans the media binary for C2PA/JUMBF markers and AI generation metadata
   - **ML Model**: Preprocesses the image (resize to 224×224, normalize) and runs ONNX inference
   - **Heuristic**: Checks URLs, nearby text, and pixel patterns for AI-generation signals
4. Scores are combined with weighted aggregation (C2PA is authoritative when present)
5. Results appear as badges on the media:
   - ⚠ **AI Generated** (purple) — High confidence AI-generated
   - ❓ **Uncertain** (amber) — Mixed signals
   - No badge — Likely real (clean)

## Detection Pipeline Weights

| Source | Weight | Notes |
|--------|--------|-------|
| C2PA   | Override | If C2PA manifest says AI-generated → 95% score |
| ML Model | 72% | When available, dominates the score |
| Heuristic | 28% | URL patterns, text hints, pixel analysis |

## Features

- 🧠 Three-layer AI detection (C2PA + ML + Heuristic)
- 🖼️ Image and video scanning
- ⚡ Real-time results with confidence scores
- 🔒 100% local processing (privacy first)
- 📁 Upload media directly in popup for quick check
- 📊 Detection history with per-site tracking
- ⚙️ Configurable sensitivity threshold
- 🚫 Site allow/deny lists
- 🌐 Works across all websites

## File Layout

```
├── manifest.json              MV3 extension manifest
├── offscreen.html/.js         Detection engine (C2PA + ML + Heuristic)
├── background/
│   └── service-worker.js      Message routing, settings, caching
├── content/
│   ├── content.js             DOM scanning, badge rendering
│   └── content.css            Badge styles
├── popup/
│   ├── popup.html/.css/.js    Extension popup UI
├── options/
│   ├── options.html/.css/.js  Settings page
├── vendor/
│   └── onnxruntime/           ONNX Runtime Web (WASM)
├── models/
│   └── deepfake_vs_real.onnx  ML model (downloaded separately)
├── scripts/
│   ├── setup-vendors.mjs      Copy vendor files
│   ├── download-model.mjs     Download ML model
│   └── build-browser-packages.js
└── backend/                   OPTIONAL legacy backend
```

## Known Limitations

- ML model requires ~22MB download (one-time)
- C2PA detection works on media that carries Content Credentials (rare on most websites today)
- Cross-origin restrictions may block pixel sampling on some images
- Video analysis uses single-frame capture (current frame) rather than temporal analysis
- Heuristic signals are not forensic proof — they are probabilistic indicators

## Browser Support

- ✅ Chrome (primary)
- ✅ Edge
- 🔜 Firefox (planned)
