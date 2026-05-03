/**
 * Download a deepfake detection ONNX model from Hugging Face.
 *
 * Uses: onnx-community/Deep-Fake-Detector-v2-Model-ONNX
 *   - ViT architecture, 92.12% precision
 *   - Apache 2.0 license
 *   - Pre-converted to ONNX with quantized variants
 *
 * Run: node scripts/download-model.mjs
 */

import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODELS_DIR = path.join(ROOT, "models");
const MODEL_PATH = path.join(MODELS_DIR, "deepfake_vs_real.onnx");
const CONFIG_PATH = path.join(MODELS_DIR, "config.json");
const PREPROC_PATH = path.join(MODELS_DIR, "preprocessor_config.json");

const BASE_URL = "https://huggingface.co/onnx-community/Deep-Fake-Detector-v2-Model-ONNX/resolve/main";

const FILES_TO_DOWNLOAD = [
  { url: `${BASE_URL}/onnx/model_quantized.onnx`, dest: MODEL_PATH, label: "ONNX model (quantized)" },
  { url: `${BASE_URL}/config.json`, dest: CONFIG_PATH, label: "Model config" },
  { url: `${BASE_URL}/preprocessor_config.json`, dest: PREPROC_PATH, label: "Preprocessor config" }
];

async function downloadFile(url, dest, label) {
  console.log(`  Downloading ${label}...`);
  console.log(`    URL: ${url}`);

  const resp = await fetch(url, { redirect: "follow" });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} for ${label}`);
  }

  const contentLength = Number(resp.headers.get("content-length") || 0);
  const buffer = Buffer.from(await resp.arrayBuffer());
  fs.writeFileSync(dest, buffer);

  const finalSize = fs.statSync(dest).size;
  const sizeStr = finalSize > 1024 * 1024
    ? `${(finalSize / (1024 * 1024)).toFixed(1)} MB`
    : `${(finalSize / 1024).toFixed(0)} KB`;
  console.log(`    ✓ Saved (${sizeStr})`);
  return true;
}

async function main() {
  console.log("\n🤖 AI Media Detector — Model Download\n");
  console.log("Model: Deep-Fake-Detector-v2 (ViT, 92% precision)");
  console.log("Source: onnx-community/Deep-Fake-Detector-v2-Model-ONNX");
  console.log("License: Apache 2.0\n");

  if (!fs.existsSync(MODELS_DIR)) {
    fs.mkdirSync(MODELS_DIR, { recursive: true });
  }

  if (fs.existsSync(MODEL_PATH)) {
    const size = (fs.statSync(MODEL_PATH).size / (1024 * 1024)).toFixed(1);
    console.log(`Model already exists (${size} MB). Delete it to re-download.`);
    console.log(`Path: ${MODEL_PATH}\n`);
    return;
  }

  let allOk = true;
  for (const file of FILES_TO_DOWNLOAD) {
    try {
      await downloadFile(file.url, file.dest, file.label);
    } catch (e) {
      console.error(`  ✗ Failed: ${e.message}`);
      allOk = false;
    }
  }

  if (allOk) {
    console.log("\n✅ All model files downloaded successfully!");
    console.log("The extension will now use the ML model for AI detection.\n");

    // Read config to show label info
    try {
      const config = JSON.parse(fs.readFileSync(CONFIG_PATH, "utf-8"));
      if (config.id2label) {
        console.log("Model labels:");
        for (const [id, label] of Object.entries(config.id2label)) {
          console.log(`  ${id}: ${label}`);
        }
        console.log();
      }
    } catch {}
  } else {
    console.log("\n⚠ Some files failed to download.");
    console.log("The extension will still work with C2PA + heuristic detection.\n");
  }
}

main().catch(console.error);
