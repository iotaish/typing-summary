#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::{
    env, fs,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    path::PathBuf,
    process::{Child, ChildStdin, Command, Stdio},
    sync::{mpsc, Mutex},
    thread,
    time::{Duration, Instant},
};
use tauri::Manager;
use tauri_plugin_dialog::{DialogExt, MessageDialogButtons, MessageDialogKind};
use tauri_plugin_updater::UpdaterExt;

const DEFAULT_PORT: u16 = 3000;
const HEALTH_PATH: &str = "/api/health";
const SHUTDOWN_PATH: &str = "/api/app/shutdown";
const SIDECAR_PREFIX: &str = "typing-summary-server";
const HEALTH_TIMEOUT: Duration = Duration::from_secs(30);

/// A server process spawned (and therefore owned) by this shell.
struct OwnedServer {
    child: Child,
    /// Kept open for the lifetime of this Tauri process; closing/dropping it
    /// delivers EOF to the sidecar so it exits even if this shell crashes.
    stdin: Option<ChildStdin>,
    port: u16,
}

/// Minimal HTTP request against the local Typing Summary server.
/// Returns the raw response (headers + body); empty string on connection failure.
fn http_request(port: u16, method: &str, path: &str) -> String {
    let mut response = String::new();
    let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) else {
        return response;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(300)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(300)));
    let request = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
    );
    if stream.write_all(request.as_bytes()).is_err() {
        return response;
    }
    let mut buf = [0u8; 4096];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => response.push_str(&String::from_utf8_lossy(&buf[..n])),
            Err(_) => break,
        }
    }
    response
}

fn health_is_dev(port: u16) -> bool {
    let body = http_request(port, "GET", HEALTH_PATH);
    body.contains("\"ok\":true")
        && body.contains("\"app\":\"typing-summary\"")
        && body.contains("\"mode\":\"dev\"")
}

fn health_matches_pid(port: u16, pid: u32) -> bool {
    let body = http_request(port, "GET", HEALTH_PATH);
    body.contains("\"ok\":true")
        && body.contains("\"app\":\"typing-summary\"")
        && body.contains(&format!("\"pid\":{pid}"))
}

fn pick_available_port(preferred: u16) -> std::io::Result<u16> {
    if let Ok(listener) = TcpListener::bind(("127.0.0.1", preferred)) {
        return Ok(listener.local_addr()?.port());
    }
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    Ok(listener.local_addr()?.port())
}

/// Finds the bundled server sidecar next to the current executable
/// (Contents/MacOS in a bundle, target/debug in development).
fn find_sidecar() -> Option<PathBuf> {
    let exe_dir = env::current_exe().ok()?.parent()?.to_path_buf();
    for entry in fs::read_dir(&exe_dir).ok()?.flatten() {
        if entry
            .file_name()
            .to_string_lossy()
            .starts_with(SIDECAR_PREFIX)
        {
            return Some(entry.path());
        }
    }
    None
}

fn spawn_sidecar(port: u16) -> std::io::Result<OwnedServer> {
    let sidecar = find_sidecar().ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::NotFound, "sidecar binary not found")
    })?;
    let resources_dir = sidecar
        .parent()
        .expect("sidecar has a parent directory")
        .join("..")
        .join("Resources");
    let mut child = Command::new(&sidecar)
        .env("TYPING_SUMMARY_APP_MODE", "1")
        .env("TYPING_SUMMARY_NO_OPEN", "1")
        .env("TYPING_SUMMARY_WATCH_STDIN", "1")
        .env("TYPING_SUMMARY_RESOURCES_DIR", &resources_dir)
        .env("PORT", port.to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    let stdin = child.stdin.take();
    Ok(OwnedServer { child, stdin, port })
}

fn wait_for_health(port: u16, pid: u32, timeout: Duration) -> bool {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if health_matches_pid(port, pid) {
            return true;
        }
        thread::sleep(Duration::from_millis(200));
    }
    false
}

/// Asks the server to shut down gracefully, closes its stdin pipe to signal
/// parent termination, then reaps the child process.
fn shutdown_owned(mut server: OwnedServer) {
    // Drop the stdin handle first so the sidecar sees EOF immediately.
    drop(server.stdin.take());
    let _ = http_request(server.port, "POST", SHUTDOWN_PATH);
    let mut child = server.child;
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return;
                }
                thread::sleep(Duration::from_millis(100));
            }
            Err(_) => return,
        }
    }
}

/// Idempotently shuts down the managed sidecar if this shell spawned one.
fn shutdown_managed_server(app_handle: &tauri::AppHandle) {
    if let Some(state) = app_handle.try_state::<Mutex<Option<OwnedServer>>>() {
        let owned = state
            .lock()
            .map(|mut guard| guard.take())
            .unwrap_or(None);
        if let Some(server) = owned {
            shutdown_owned(server);
        }
    }
}

async fn check_for_updates(app: tauri::AppHandle) {
    let updater = match app.updater() {
        Ok(u) => u,
        Err(err) => {
            eprintln!("[updater] failed to initialize: {err}");
            return;
        }
    };
    let update = match updater.check().await {
        Ok(Some(u)) => u,
        Ok(None) => return,
        Err(err) => {
            eprintln!("[updater] check failed: {err}");
            return;
        }
    };

    let version = update.version.clone();
    let notes = update
        .body
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(|s| format!("\n\n{s}"))
        .unwrap_or_default();
    let message = format!(
        "Typing Summary v{version} が利用可能です。\n今すぐダウンロードして再起動しますか？{notes}"
    );

    let (tx, rx) = mpsc::channel();
    app.dialog()
        .message(message)
        .title("アップデートが利用可能です")
        .kind(MessageDialogKind::Info)
        .buttons(MessageDialogButtons::OkCancelCustom(
            "更新して再起動".to_string(),
            "あとで".to_string(),
        ))
        .show(move |confirmed| {
            let _ = tx.send(confirmed);
        });

    let confirmed = tauri::async_runtime::spawn_blocking(move || rx.recv().unwrap_or(false))
        .await
        .unwrap_or(false);
    if !confirmed {
        return;
    }

    if let Err(err) = update.download_and_install(|_, _| {}, || {}).await {
        eprintln!("[updater] install failed: {err}");
        let err_msg = format!("アップデートの適用に失敗しました:\n{err}");
        app.dialog()
            .message(err_msg)
            .title("アップデートエラー")
            .kind(MessageDialogKind::Error)
            .show(|_| {});
        return;
    }

    // Stop the sidecar cleanly before restarting into the newly installed bundle.
    shutdown_managed_server(&app);
    app.restart();
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_updater::Builder::new().build())
        .plugin(tauri_plugin_process::init())
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            let requested_port = env::var("TYPING_SUMMARY_PORT")
                .ok()
                .and_then(|v| v.parse::<u16>().ok())
                .unwrap_or(DEFAULT_PORT);

            // Adopt an already-running dev server (`bun run dev`), never a stale
            // orphaned `app`-mode sidecar from a previous version.
            let mut owned: Option<OwnedServer> = None;
            let active_port = if health_is_dev(requested_port) {
                requested_port
            } else {
                let target_port = pick_available_port(requested_port)?;
                match spawn_sidecar(target_port) {
                    Ok(mut server) => {
                        let pid = server.child.id();
                        if wait_for_health(target_port, pid, HEALTH_TIMEOUT) {
                            owned = Some(server);
                            target_port
                        } else {
                            drop(server.stdin.take());
                            let _ = server.child.kill();
                            let _ = server.child.wait();
                            return Err(format!(
                                "Typing Summary server failed to start on 127.0.0.1:{target_port}"
                            )
                            .into());
                        }
                    }
                    Err(err) => {
                        return Err(format!(
                            "Typing Summary dev server is not running on 127.0.0.1:{requested_port} and no bundled server was found ({err}). \
                             Start it with `bun run dev`, or build the desktop bundle with `bun run build:desktop`."
                        )
                        .into());
                    }
                }
            };

            let url: tauri::Url = format!("http://127.0.0.1:{active_port}")
                .parse()
                .expect("valid server URL");
            tauri::WebviewWindowBuilder::new(app, "main", tauri::WebviewUrl::External(url))
                .title("Typing Summary")
                .inner_size(1280.0, 900.0)
                .min_inner_size(940.0, 600.0)
                .center()
                .build()?;

            app.manage(Mutex::new(owned));

            if !cfg!(debug_assertions) && env::var("TYPING_SUMMARY_DISABLE_UPDATER").as_deref() != Ok("1") {
                let handle = app.handle().clone();
                tauri::async_runtime::spawn(async move {
                    check_for_updates(handle).await;
                });
            }

            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building tauri application")
        .run(|app_handle, event| match event {
            tauri::RunEvent::ExitRequested { .. } | tauri::RunEvent::Exit => {
                shutdown_managed_server(app_handle);
            }
            _ => {}
        });
}
