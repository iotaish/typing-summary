import { copyFileSync, existsSync, mkdirSync, readdirSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";

export interface RuntimePaths {
  mode: "dev" | "app";
  clientMode: "dynamic" | "static";
  resourcesDir: string;
  clientDir: string;
  malloyPath: string;
  dataDir: string;
  dbPath: string;
  mlDataDir?: string;
  bundledMlDir?: string;
  bundledExtensionsDir?: string;
  duckdbExtensionsDir?: string;
  autoOpenBrowser: boolean;
  logPath?: string;
}

/**
 * Resolves read-only resource paths and writable data paths for both
 * repository dev execution and standalone macOS `.app` bundle execution.
 */
export function resolveRuntimePaths(devRootDir: string): RuntimePaths {
  const execDir = dirname(process.execPath);
  const bundleResourcesDir =
    Bun.env.TYPING_SUMMARY_RESOURCES_DIR ?? resolve(execDir, "..", "Resources");
  const isCompiled = import.meta.dir.startsWith("/$bunfs");
  const isAppBundle =
    Bun.env.TYPING_SUMMARY_APP_MODE === "1" ||
    (isCompiled && existsSync(join(bundleResourcesDir, "config", "app.yaml")));

  if (isAppBundle) {
    const customDataDir = Bun.env.TYPING_SUMMARY_DATA_DIR;
    const dataDir =
      customDataDir ?? join(homedir(), "Library", "Application Support", "typing-summary");

    return {
      mode: "app",
      clientMode: "static",
      resourcesDir: bundleResourcesDir,
      clientDir: join(bundleResourcesDir, "client"),
      malloyPath: join(bundleResourcesDir, "analytics", "typing.malloy"),
      dataDir,
      dbPath: join(dataDir, "typing.db"),
      mlDataDir: join(dataDir, "ml"),
      bundledMlDir: join(bundleResourcesDir, "ml-model"),
      bundledExtensionsDir: join(bundleResourcesDir, "duckdb-extensions"),
      duckdbExtensionsDir: join(dataDir, "duckdb-extensions"),
      autoOpenBrowser: Bun.env.TYPING_SUMMARY_NO_OPEN !== "1",
      logPath: customDataDir
        ? join(dataDir, "server.log")
        : join(homedir(), "Library", "Logs", "TypingSummary", "server.log"),
    };
  }

  return {
    mode: "dev",
    clientMode: "dynamic",
    resourcesDir: devRootDir,
    clientDir: join(devRootDir, "src", "client"),
    malloyPath: join(devRootDir, "src", "analytics", "typing.malloy"),
    dataDir: join(devRootDir, "data"),
    dbPath: join(devRootDir, "data", "typing.db"),
    mlDataDir: join(devRootDir, "data", "ml"),
    autoOpenBrowser: false,
  };
}

/**
 * Recursively copies missing files from `srcDir` into `destDir` without
 * overwriting any existing files at the destination.
 */
export function syncMissingFiles(srcDir: string, destDir: string): void {
  if (!existsSync(srcDir)) return;

  mkdirSync(destDir, { recursive: true });
  const entries = readdirSync(srcDir, { withFileTypes: true });
  for (const entry of entries) {
    const srcPath = join(srcDir, entry.name);
    const destPath = join(destDir, entry.name);
    if (entry.isDirectory()) {
      syncMissingFiles(srcPath, destPath);
    } else if (entry.isFile() && !existsSync(destPath)) {
      copyFileSync(srcPath, destPath);
    }
  }
}
