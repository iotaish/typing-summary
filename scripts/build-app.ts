import {
  copyFileSync,
  cpSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { homedir, tmpdir } from "node:os";
import { join, resolve } from "node:path";

interface PackageManifest {
  name: string;
  version: string;
}

export function runCommandOrThrow(cmd: string[], cwd?: string): string {
  const proc = Bun.spawnSync(cmd, {
    cwd,
    stdout: "pipe",
    stderr: "pipe",
  });
  const stdout = new TextDecoder().decode(proc.stdout).trim();
  const stderr = new TextDecoder().decode(proc.stderr).trim();
  if (proc.exitCode !== 0) {
    throw new Error(
      `Command failed (${proc.exitCode}): ${cmd.join(" ")}\n${stderr || stdout}`
    );
  }
  return stdout;
}

function escapeXml(value: string): string {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

function compareVersions(a: string, b: string): number {
  const pa = a.split(".").map(Number);
  const pb = b.split(".").map(Number);
  const len = Math.max(pa.length, pb.length);
  for (let i = 0; i < len; i++) {
    const diff = (pa[i] ?? 0) - (pb[i] ?? 0);
    if (diff !== 0) return diff;
  }
  return 0;
}

/**
 * otool -l の出力から minos（バイナリが要求する最小macOSバージョン）をすべて抽出し、最大値を返す。
 * universal binary はアーキテクチャごとに LC_BUILD_VERSION を持つため minos が複数出現する。
 */
export function parseMinOSFromOtool(output: string): string | null {
  const raws = [...output.matchAll(/minos (\d+(?:\.\d+)*)/g)].map((m) => m[1]);
  if (raws.length === 0) return null;
  return raws.reduce((best, raw) => (compareVersions(raw, best) > 0 ? raw : best));
}

/**
 * 指定したMach-Oバイナリ群の minos を otool で実測し、バンドル全体の下限（最大値）を返す。
 * LSMinimumSystemVersion はこの実測値に揃える（宣言とローダーの実強制が乖離しないようにする）。
 * bun build --compile は実行中のBunランタイムのminosを実行ファイルに引き継ぐため、
 * ビルドに使うBunの配布元（Homebrew版か公式版か）でこの値が変わりうる。
 */
export function measureMinOS(machoPaths: string[]): string {
  if (machoPaths.length === 0) {
    throw new Error("measureMinOS: no Mach-O binaries given");
  }
  const measured = machoPaths.map((path) => {
    const minOS = parseMinOSFromOtool(runCommandOrThrow(["otool", "-l", path]));
    if (minOS === null) {
      throw new Error(`measureMinOS: minos not found in ${path}`);
    }
    return minOS;
  });
  return measured.reduce((best, v) => (compareVersions(v, best) > 0 ? v : best));
}

function buildInfoPlist(version: string, minOS: string): string {
  const safeVersion = escapeXml(version);
  const safeMinOS = escapeXml(minOS);
  return `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>ja</string>
  <key>CFBundleDisplayName</key>
  <string>Typing Summary</string>
  <key>CFBundleName</key>
  <string>Typing Summary</string>
  <key>CFBundleExecutable</key>
  <string>TypingSummary</string>
  <key>CFBundleIdentifier</key>
  <string>io.iotaish.typing-summary</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>${safeVersion}</string>
  <key>CFBundleVersion</key>
  <string>${safeVersion}</string>
  <key>LSMinimumSystemVersion</key>
  <string>${safeMinOS}</string>
  <key>LSUIElement</key>
  <true/>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
`;
}

export const ML_WASM_RUNTIME_FILES = [
  "ort-wasm-simd-threaded.wasm",
  "ort-wasm-simd-threaded.mjs",
] as const;

export function stageMlWasmAssets(projectRoot: string, wasmOutDir: string): string[] {
  const ortDistDir = join(projectRoot, "node_modules", "onnxruntime-web", "dist");
  mkdirSync(wasmOutDir, { recursive: true });
  const copied: string[] = [];
  for (const fileName of ML_WASM_RUNTIME_FILES) {
    const src = join(ortDistDir, fileName);
    if (!existsSync(src)) {
      throw new Error(`Missing ONNX Runtime Web WASM asset: ${src}. Run 'bun install' first.`);
    }
    copyFileSync(src, join(wasmOutDir, fileName));
    copied.push(fileName);
  }
  return copied;
}

export function stageBundledMlModel(
  projectRoot: string,
  mlModelOutDir: string
): { bundled: boolean; files: string[] } {
  mkdirSync(mlModelOutDir, { recursive: true });
  const mlDir = join(projectRoot, "data", "ml");
  const modelSrc = join(mlDir, "model.onnx");
  const manifestSrc = join(mlDir, "model-manifest.json");
  if (!existsSync(modelSrc) || !existsSync(manifestSrc)) {
    return { bundled: false, files: [] };
  }
  copyFileSync(modelSrc, join(mlModelOutDir, "model.onnx"));
  copyFileSync(manifestSrc, join(mlModelOutDir, "model-manifest.json"));
  return { bundled: true, files: ["model.onnx", "model-manifest.json"] };
}

export async function buildStaticClient(projectRoot: string, clientOutDir: string): Promise<void> {
  mkdirSync(clientOutDir, { recursive: true });
  const result = await Bun.build({
    entrypoints: [join(projectRoot, "src", "client", "app.ts")],
    target: "browser",
    format: "esm",
    minify: true,
  });
  if (!result.success) {
    const details = result.logs.map((log) => log.message).join("\n");
    throw new Error(`Client build failed:\n${details}`);
  }
  await Bun.write(join(clientOutDir, "app.js"), result.outputs[0]);

  const workerResult = await Bun.build({
    entrypoints: [join(projectRoot, "src", "client", "ml", "inference-worker.ts")],
    target: "browser",
    format: "esm",
    minify: true,
  });
  if (!workerResult.success) {
    const details = workerResult.logs.map((log) => log.message).join("\n");
    throw new Error(`ML worker build failed:\n${details}`);
  }
  await Bun.write(join(clientOutDir, "ml-worker.js"), workerResult.outputs[0]);
  stageMlWasmAssets(projectRoot, join(clientOutDir, "ml-wasm"));

  copyFileSync(
    join(projectRoot, "src", "client", "index.html"),
    join(clientOutDir, "index.html")
  );
  copyFileSync(
    join(projectRoot, "src", "client", "styles.css"),
    join(clientOutDir, "styles.css")
  );
}

export async function stageDuckdbExtensions(
  extensionsOutDir: string
): Promise<{ version: string; platform: string }> {
  const { DuckDBConnection } = await import("@malloydata/db-duckdb");
  const stagingDir = mkdtempSync(join(tmpdir(), "typing-summary-duckdb-ext-"));
  const userExtDir = join(homedir(), ".duckdb", "extensions");

  try {
    if (existsSync(userExtDir)) {
      cpSync(userExtDir, stagingDir, { recursive: true });
    }

    const conn = new DuckDBConnection({
      name: "duckdb",
      extensionDirectory: stagingDir,
    });

    try {
      const versionRes = await conn.runSQL("PRAGMA version;");
      const platformRes = await conn.runSQL("PRAGMA platform;");
      const version = String(versionRes.rows[0]?.library_version ?? "");
      const platform = String(platformRes.rows[0]?.platform ?? "");
      if (!version || !platform) {
        throw new Error("Could not detect DuckDB version/platform");
      }

      try {
        await conn.runSQL("LOAD sqlite;");
      } catch {
        await conn.runSQL("INSTALL sqlite; LOAD sqlite;");
      }

      try {
        await conn.runSQL("LOAD httpfs;");
      } catch {
        try {
          await conn.runSQL("INSTALL httpfs; LOAD httpfs;");
        } catch (err) {
          console.warn("[build-app] Optional DuckDB extension httpfs skipped:", err);
        }
      }

      const stagedTarget = join(stagingDir, version, platform);
      const bundleTarget = join(extensionsOutDir, version, platform);
      if (!existsSync(stagedTarget)) {
        throw new Error(`Expected staged DuckDB extensions at ${stagedTarget}`);
      }
      mkdirSync(bundleTarget, { recursive: true });
      cpSync(stagedTarget, bundleTarget, { recursive: true });

      const sqliteExt = join(bundleTarget, "sqlite_scanner.duckdb_extension");
      if (!existsSync(sqliteExt)) {
        throw new Error(`Missing required sqlite_scanner extension at ${sqliteExt}`);
      }

      return { version, platform };
    } finally {
      await conn.close();
    }
  } finally {
    rmSync(stagingDir, { recursive: true, force: true });
  }
}

export async function compileServerBinary(projectRoot: string, executablePath: string): Promise<void> {
  const cwd = process.cwd();
  const existingTempFiles = new Set(
    readdirSync(cwd).filter((name) => /^\.[0-9a-f-]+.*\.bun-build$/.test(name))
  );

  try {
    const result = await Bun.build({
      entrypoints: [join(projectRoot, "src", "server", "server.ts")],
      compile: {
        outfile: executablePath,
      },
      minify: true,
      external: ["@duckdb/node-bindings-*"],
      plugins: [
        {
          name: "duckdb-app-bundle-native",
          setup(build) {
            build.onResolve({ filter: /^@duckdb\/node-bindings$/ }, () => ({
              path: "duckdb-native-loader",
              namespace: "duckdb-native",
            }));
            build.onLoad({ filter: /.*/, namespace: "duckdb-native" }, () => ({
              contents: `
                const { dirname, resolve } = require("node:path");
                const { existsSync } = require("node:fs");
                const { createRequire } = require("node:module");
                const runtimeRequire = createRequire(process.execPath);
                const candidates = [
                  resolve(dirname(process.execPath), "..", "Frameworks", "duckdb.node"),
                  resolve(dirname(process.execPath), "..", "Resources", "Frameworks", "duckdb.node"),
                ];
                const bundled = candidates.find((candidate) => existsSync(candidate));
                module.exports = bundled
                  ? runtimeRequire(bundled)
                  : runtimeRequire("@duckdb/node-bindings-" + process.platform + "-" + process.arch + "/duckdb.node");
              `,
              loader: "js",
            }));
          },
        },
      ],
    });

    if (!result.success) {
      const details = result.logs.map((log) => log.message).join("\n");
      throw new Error(`Server binary compilation failed:\n${details}`);
    }
  } finally {
    for (const name of readdirSync(cwd)) {
      if (/^\.[0-9a-f-]+.*\.bun-build$/.test(name) && !existingTempFiles.has(name)) {
        rmSync(join(cwd, name), { force: true });
      }
    }
  }
}

async function main(): Promise<void> {
  if (process.platform !== "darwin") {
    throw new Error(`build:app only supports macOS (current platform: ${process.platform})`);
  }

  const projectRoot = resolve(import.meta.dir, "..");
  const pkg = JSON.parse(
    readFileSync(join(projectRoot, "package.json"), "utf-8")
  ) as PackageManifest;
  const arch = process.arch;
  const nativeDir = join(
    projectRoot,
    "node_modules",
    "@duckdb",
    `node-bindings-darwin-${arch}`
  );
  const duckdbNodeSrc = join(nativeDir, "duckdb.node");
  const libDuckdbSrc = join(nativeDir, "libduckdb.dylib");

  if (!existsSync(duckdbNodeSrc) || !existsSync(libDuckdbSrc)) {
    throw new Error(
      `DuckDB native binaries for darwin-${arch} not found in ${nativeDir}. Run 'bun install' first.`
    );
  }

  const distDir = join(projectRoot, "dist");
  const appBundleDir = join(distDir, "Typing Summary.app");
  const contentsDir = join(appBundleDir, "Contents");
  const macosDir = join(contentsDir, "MacOS");
  const frameworksDir = join(contentsDir, "Frameworks");
  const resourcesDir = join(contentsDir, "Resources");
  const clientOutDir = join(resourcesDir, "client");
  const configOutDir = join(resourcesDir, "config");
  const analyticsOutDir = join(resourcesDir, "analytics");
  const extensionsOutDir = join(resourcesDir, "duckdb-extensions");
  const mlModelOutDir = join(resourcesDir, "ml-model");
  const executablePath = join(macosDir, "TypingSummary");

  rmSync(appBundleDir, { recursive: true, force: true });
  mkdirSync(macosDir, { recursive: true });
  mkdirSync(frameworksDir, { recursive: true });
  mkdirSync(clientOutDir, { recursive: true });
  mkdirSync(configOutDir, { recursive: true });
  mkdirSync(analyticsOutDir, { recursive: true });
  mkdirSync(extensionsOutDir, { recursive: true });
  mkdirSync(mlModelOutDir, { recursive: true });

  console.log("[1/6] Building static client assets (incl. ML worker & WASM)...");
  await buildStaticClient(projectRoot, clientOutDir);

  console.log("[2/6] Copying config, Malloy model, and optional ML model resources...");
  cpSync(join(projectRoot, "config"), configOutDir, { recursive: true });
  copyFileSync(
    join(projectRoot, "src", "analytics", "typing.malloy"),
    join(analyticsOutDir, "typing.malloy")
  );
  const mlBundle = stageBundledMlModel(projectRoot, mlModelOutDir);
  if (mlBundle.bundled) {
    console.log(`  Bundled ML artifacts: ${mlBundle.files.join(", ")}`);
  } else {
    console.log("  No local trained model in data/ml/ (app will run with ML gracefully unavailable).");
  }

  console.log(`[3/6] Bundling DuckDB native bindings (darwin-${arch})...`);
  const libDuckdbDest = join(frameworksDir, "libduckdb.dylib");
  const duckdbNodeDest = join(frameworksDir, "duckdb.node");
  copyFileSync(libDuckdbSrc, libDuckdbDest);
  copyFileSync(duckdbNodeSrc, duckdbNodeDest);

  console.log("[4/6] Staging DuckDB extensions (sqlite)...");
  const extInfo = await stageDuckdbExtensions(extensionsOutDir);

  console.log("[5/6] Compiling standalone server binary...");
  await compileServerBinary(projectRoot, executablePath);

  const extensionMachO = readdirSync(extensionsOutDir, { recursive: true })
    .map((entry) => entry.toString())
    .filter((name) => name.endsWith(".duckdb_extension"))
    .map((name) => join(extensionsOutDir, name));
  const minOS = measureMinOS([
    executablePath,
    libDuckdbDest,
    duckdbNodeDest,
    ...extensionMachO,
  ]);
  console.log(`  Measured minimum macOS across bundle binaries: ${minOS}`);
  writeFileSync(join(contentsDir, "Info.plist"), buildInfoPlist(pkg.version, minOS), "utf-8");

  const identity = Bun.env.CODESIGN_IDENTITY ?? "-";
  console.log(`[6/6] Code-signing bundle (identity: ${identity})...`);
  runCommandOrThrow(["codesign", "--force", "--sign", identity, libDuckdbDest]);
  runCommandOrThrow(["codesign", "--force", "--sign", identity, duckdbNodeDest]);
  runCommandOrThrow(["codesign", "--force", "--sign", identity, executablePath]);
  runCommandOrThrow(["codesign", "--force", "--sign", identity, appBundleDir]);
  runCommandOrThrow(["codesign", "--verify", "--deep", "--strict", appBundleDir]);

  const sizeOutput = runCommandOrThrow(["du", "-sh", appBundleDir]);
  const bundleSize = sizeOutput.split(/\s+/)[0] ?? "unknown";

  console.log("");
  console.log(`Built macOS app bundle: ${appBundleDir}`);
  console.log(`Bundle size: ${bundleSize}`);
  console.log(`DuckDB runtime: darwin-${arch}, extensions ${extInfo.version}/${extInfo.platform}`);
  console.log(`Launch: open "${appBundleDir}"`);
}

if (import.meta.main) {
  await main();
}
