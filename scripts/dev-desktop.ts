import { homedir } from "node:os";
import { join, resolve } from "node:path";

/**
 * Starts the Bun dev server and the Tauri desktop window together.
 * The Tauri shell adopts the running server via /api/health, so the window
 * renders the same dynamically-built client as `bun run dev`.
 */

const projectRoot = resolve(import.meta.dir, "..");
const env = {
  ...process.env,
  PATH: `${join(homedir(), ".cargo", "bin")}:${process.env.PATH ?? ""}`,
};

const server = Bun.spawn(["bun", "--watch", "src/server/server.ts"], {
  cwd: projectRoot,
  env,
  stdout: "inherit",
  stderr: "inherit",
});

const tauri = Bun.spawn(["bunx", "tauri", "dev"], {
  cwd: join(projectRoot, "src-tauri"),
  env,
  stdout: "inherit",
  stderr: "inherit",
});

let exiting = false;
function shutdown(code: number): void {
  if (exiting) return;
  exiting = true;
  server.kill();
  tauri.kill();
  process.exit(code);
}

process.on("SIGINT", () => shutdown(0));
process.on("SIGTERM", () => shutdown(0));

const result = await Promise.race([
  server.exited.then((code) => ({ code, source: "server" })),
  tauri.exited.then((code) => ({ code, source: "tauri" })),
]);
console.log(`[dev-desktop] ${result.source} exited (code ${result.code}); shutting down`);
shutdown(result.code ?? 0);
