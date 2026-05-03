/**
 * Setup script — copies ONNX Runtime WASM files to vendor/ and creates model directory.
 *
 * Run: node scripts/setup-vendors.mjs
 */

import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

const ORT_SRC = path.join(ROOT, "node_modules", "onnxruntime-web", "dist");
const ORT_DEST = path.join(ROOT, "vendor", "onnxruntime");
const MODELS_DIR = path.join(ROOT, "models");

// Files from onnxruntime-web to copy
const ORT_FILES = [
  // WASM-only bundle (used by offscreen.html)
  "ort.wasm.min.js",
  // Full bundle (alternative)
  "ort.min.js",
  // WASM backend JS modules (required by ORT for WASM execution)
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.jsep.mjs",
  // WASM binary files
  "ort-wasm-simd-threaded.wasm",
  "ort-wasm-simd-threaded.jsep.wasm",
];

function ensureDir(dir) {
  if (!fs.existsSync(dir)) {
    fs.mkdirSync(dir, { recursive: true });
    console.log(`  Created ${path.relative(ROOT, dir)}/`);
  }
}

function copyFile(src, dest) {
  if (!fs.existsSync(src)) {
    console.warn(`  ⚠ Missing: ${path.basename(src)} (optional)`);
    return false;
  }
  fs.copyFileSync(src, dest);
  const size = (fs.statSync(dest).size / 1024).toFixed(0);
  console.log(`  ✓ ${path.basename(dest)} (${size} KB)`);
  return true;
}

function main() {
  console.log("\n🔧 AI Media Detector — Setup\n");

  // 1. Copy ONNX Runtime Web files
  console.log("1) Copying ONNX Runtime Web files...");
  ensureDir(ORT_DEST);

  if (!fs.existsSync(ORT_SRC)) {
    console.error(`  ✗ onnxruntime-web not found. Run 'npm install' first.`);
    process.exit(1);
  }

  let copied = 0;
  for (const file of ORT_FILES) {
    const src = path.join(ORT_SRC, file);
    const dest = path.join(ORT_DEST, file);
    if (copyFile(src, dest)) copied++;
  }
  console.log(`  → ${copied} files copied.\n`);

  // 2. Create models directory
  console.log("2) Preparing models directory...");
  ensureDir(MODELS_DIR);

  const modelPath = path.join(MODELS_DIR, "deepfake_vs_real.onnx");
  if (fs.existsSync(modelPath)) {
    const size = (fs.statSync(modelPath).size / (1024 * 1024)).toFixed(1);
    console.log(`  ✓ Model already present (${size} MB)\n`);
  } else {
    console.log(`  ⚠ Model file not found: models/deepfake_vs_real.onnx`);
    console.log(`  → To download the model, run:`);
    console.log(`    node scripts/download-model.mjs`);
    console.log(`  → Or manually download a deepfake detection ONNX model and place it at:`);
    console.log(`    ${modelPath}\n`);
  }

  // 3. Update offscreen.html to include ort.min.js
  console.log("3) Verifying offscreen.html...");
  const offscreenPath = path.join(ROOT, "offscreen.html");
  const offscreenContent = fs.readFileSync(offscreenPath, "utf-8");
  if (!offscreenContent.includes("vendor/onnxruntime/ort.min.js")) {
    const updated = offscreenContent.replace(
      '<script src="offscreen.js"></script>',
      '<script src="vendor/onnxruntime/ort.min.js"></script>\n  <script src="offscreen.js"></script>'
    );
    fs.writeFileSync(offscreenPath, updated, "utf-8");
    console.log("  ✓ Added ort.min.js script tag to offscreen.html\n");
  } else {
    console.log("  ✓ offscreen.html already configured.\n");
  }

  console.log("✅ Setup complete!\n");
  console.log("Next steps:");
  console.log("  1. Load extension in Chrome: chrome://extensions → Load unpacked → select this folder");
  console.log("  2. (Optional) Download ML model: node scripts/download-model.mjs");
  console.log("  3. Browse any page with images to test detection\n");
}

main();
