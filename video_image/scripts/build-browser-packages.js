const fs = require("fs");
const path = require("path");

const ROOT = path.resolve(__dirname, "..");
const DIST_ROOT = path.join(ROOT, "dist");
const SOURCE_DIRS = ["background", "content", "popup", "options"];
const SOURCE_FILES = ["README.md"];

const baseManifestPath = path.join(ROOT, "manifest.json");
const baseManifest = JSON.parse(fs.readFileSync(baseManifestPath, "utf8"));

const targets = [
  {
    key: "chrome",
    manifest: { ...baseManifest }
  },
  {
    key: "edge",
    manifest: {
      ...baseManifest,
      description: `${baseManifest.description} (Edge package)`
    }
  },
  {
    key: "firefox",
    manifest: {
      ...baseManifest,
      description: `${baseManifest.description} (Firefox package)`,
      browser_specific_settings: {
        gecko: {
          id: "ai-media-detector@example.local",
          strict_min_version: "121.0"
        }
      }
    }
  }
];

main();

function main() {
  cleanDirectory(DIST_ROOT);
  fs.mkdirSync(DIST_ROOT, { recursive: true });

  for (const target of targets) {
    const outDir = path.join(DIST_ROOT, target.key);
    fs.mkdirSync(outDir, { recursive: true });

    for (const dir of SOURCE_DIRS) {
      copyRecursive(path.join(ROOT, dir), path.join(outDir, dir));
    }

    for (const file of SOURCE_FILES) {
      const sourcePath = path.join(ROOT, file);
      const targetPath = path.join(outDir, file);
      fs.copyFileSync(sourcePath, targetPath);
    }

    fs.writeFileSync(path.join(outDir, "manifest.json"), `${JSON.stringify(target.manifest, null, 2)}\n`, "utf8");
    fs.writeFileSync(
      path.join(outDir, "BUILD_INFO.json"),
      `${JSON.stringify({
        builtAt: new Date().toISOString(),
        browser: target.key,
        version: target.manifest.version
      }, null, 2)}\n`,
      "utf8"
    );

    console.log(`[build] prepared ${target.key} package folder: ${outDir}`);
  }

  console.log("[build] done. Zip each dist/<browser> folder to upload to browser stores if needed.");
}

function cleanDirectory(directoryPath) {
  if (fs.existsSync(directoryPath)) {
    fs.rmSync(directoryPath, { recursive: true, force: true });
  }
}

function copyRecursive(sourcePath, destinationPath) {
  const stat = fs.statSync(sourcePath);

  if (stat.isDirectory()) {
    fs.mkdirSync(destinationPath, { recursive: true });
    const children = fs.readdirSync(sourcePath);
    for (const childName of children) {
      copyRecursive(path.join(sourcePath, childName), path.join(destinationPath, childName));
    }
    return;
  }

  fs.mkdirSync(path.dirname(destinationPath), { recursive: true });
  fs.copyFileSync(sourcePath, destinationPath);
}
