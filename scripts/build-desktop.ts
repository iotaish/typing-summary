import { copyFileSync, cpSync, existsSync, mkdirSync, rmSync } from "node:fs";
import { homedir } from "node:os";
import { join, resolve } from "node:path";
import {
  buildStaticClient,
  compileServerBinary,
  runCommandOrThrow,
  stageBundledMlModel,
  stageDuckdbExtensions,
} from "./build-app.ts";

/**
 * Stages the Typing Summary server as a Tauri sidecar and (optionally) builds
 * the desktop .app bundle via `tauri build`.
 *
 * Usage:
 *   bun scripts/build-desktop.ts              # stage + tauri build + sign
 *   bun scripts/build-desktop.ts --stage-only # stage sidecar/resources only
 */

const TARGET_TRIPLES: Record<string, string> = {
  arm64: "aarch64-apple-darwin",
  x64: "x86_64-apple-darwin",
};

async function main(): Promise<void> {
  if (process.platform !== "darwin") {
    throw new Error(`build:desktop only supports macOS (current platform: ${process.platform})`);
  }

  const projectRoot = resolve(import.meta.dir, "..");
  const srcTauriDir = join(projectRoot, "src-tauri");
  const resourcesOutDir = join(srcTauriDir, "bundle-resources");
  const binariesOutDir = join(srcTauriDir, "binaries");
  const triple = TARGET_TRIPLES[process.arch];
  if (!triple) {
    throw new Error(`Unsupported architecture: ${process.arch}`);
  }

  const nativeDir = join(
    projectRoot,
    "node_modules",
    "@duckdb",
    `node-bindings-darwin-${process.arch}`
  );
  const duckdbNodeSrc = join(nativeDir, "duckdb.node");
  const libDuckdbSrc = join(nativeDir, "libduckdb.dylib");
  if (!existsSync(duckdbNodeSrc) || !existsSync(libDuckdbSrc)) {
    throw new Error(
      `DuckDB native binaries for darwin-${process.arch} not found in ${nativeDir}. Run 'bun install' first.`
    );
  }

  rmSync(resourcesOutDir, { recursive: true, force: true });
  rmSync(binariesOutDir, { recursive: true, force: true });
  mkdirSync(join(resourcesOutDir, "client"), { recursive: true });
  mkdirSync(join(resourcesOutDir, "config"), { recursive: true });
  mkdirSync(join(resourcesOutDir, "analytics"), { recursive: true });
  mkdirSync(join(resourcesOutDir, "Frameworks"), { recursive: true });
  mkdirSync(join(resourcesOutDir, "duckdb-extensions"), { recursive: true });
  mkdirSync(join(resourcesOutDir, "ml-model"), { recursive: true });
  mkdirSync(binariesOutDir, { recursive: true });

  console.log("[1/5] Building static client assets (incl. ML worker & WASM)...");
  await buildStaticClient(projectRoot, join(resourcesOutDir, "client"));

  console.log("[2/5] Copying config, Malloy model, and optional ML model resources...");
  cpSync(join(projectRoot, "config"), join(resourcesOutDir, "config"), { recursive: true });
  copyFileSync(
    join(projectRoot, "src", "analytics", "typing.malloy"),
    join(resourcesOutDir, "analytics", "typing.malloy")
  );
  const mlBundle = stageBundledMlModel(projectRoot, join(resourcesOutDir, "ml-model"));
  console.log(
    mlBundle.bundled
      ? `  Bundled ML artifacts: ${mlBundle.files.join(", ")}`
      : "  No local trained model in data/ml/ (ml-model staged empty)."
  );

  console.log(`[3/5] Bundling DuckDB native bindings (darwin-${process.arch})...`);
  copyFileSync(libDuckdbSrc, join(resourcesOutDir, "Frameworks", "libduckdb.dylib"));
  copyFileSync(duckdbNodeSrc, join(resourcesOutDir, "Frameworks", "duckdb.node"));

  console.log("[4/5] Staging DuckDB extensions (sqlite)...");
  const extInfo = await stageDuckdbExtensions(join(resourcesOutDir, "duckdb-extensions"));

  console.log("[5/5] Compiling standalone server binary (sidecar)...");
  const sidecarPath = join(binariesOutDir, `typing-summary-server-${triple}`);
  await compileServerBinary(projectRoot, sidecarPath);

  const stageOnly = process.argv.includes("--stage-only");
  if (stageOnly) {
    console.log("");
    console.log(`Staged sidecar: ${sidecarPath}`);
    console.log(`Staged resources: ${resourcesOutDir}`);
    console.log(`DuckDB runtime: darwin-${process.arch}, extensions ${extInfo.version}/${extInfo.platform}`);
    return;
  }

  console.log("");
  console.log("Building Tauri bundle (release)...");
  process.env.PATH = `${join(homedir(), ".cargo", "bin")}:${process.env.PATH ?? ""}`;
  runCommandOrThrow(["bunx", "tauri", "build"], srcTauriDir);

  const appBundleDir = join(
    srcTauriDir,
    "target",
    "release",
    "bundle",
    "macos",
    "Typing Summary.app"
  );
  const contentsDir = join(appBundleDir, "Contents");
  const identity = Bun.env.CODESIGN_IDENTITY ?? "-";
  console.log(`Code-signing bundle (identity: ${identity})...`);
  runCommandOrThrow([
    "codesign",
    "--force",
    "--sign",
    identity,
    join(contentsDir, "Resources", "Frameworks", "libduckdb.dylib"),
  ]);
  runCommandOrThrow([
    "codesign",
    "--force",
    "--sign",
    identity,
    join(contentsDir, "Resources", "Frameworks", "duckdb.node"),
  ]);
  runCommandOrThrow([
    "codesign",
    "--force",
    "--sign",
    identity,
    join(contentsDir, "MacOS", "typing-summary-server"),
  ]);
  runCommandOrThrow(["codesign", "--force", "--sign", identity, "--deep", appBundleDir]);
  runCommandOrThrow(["codesign", "--verify", "--deep", "--strict", appBundleDir]);

  const sizeOutput = runCommandOrThrow(["du", "-sh", appBundleDir]);
  const bundleSize = sizeOutput.split(/\s+/)[0] ?? "unknown";

  console.log("");
  console.log(`Built macOS desktop bundle: ${appBundleDir}`);
  console.log(`Bundle size: ${bundleSize}`);
  console.log(`DuckDB runtime: darwin-${process.arch}, extensions ${extInfo.version}/${extInfo.platform}`);
  console.log(`Launch: open "${appBundleDir}"`);
}

await main();
