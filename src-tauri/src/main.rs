#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::{
    env, fs,
    io::{Read, Write},
    net::TcpStream,
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};
use tauri::Manager;

const DEFAULT_PORT: u16 = 3000;
const HEALTH_PATH: &str = "/api/health";
const SHUTDOWN_PATH: &str = "/api/app/shutdown";
const SIDECAR_PREFIX: &str = "typing-summary-server";
const HEALTH_TIMEOUT: Duration = Duration::from_secs(30);

/// A server process spawned (and therefore owned) by this shell.
struct OwnedServer {
    child: Child,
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

fn health_ok(port: u16) -> bool {
    let body = http_request(port, "GET", HEALTH_PATH);
    body.contains("\"ok\":true") && body.contains("\"app\":\"typing-summary\"")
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
    let child = Command::new(&sidecar)
        .env("TYPING_SUMMARY_APP_MODE", "1")
        .env("TYPING_SUMMARY_NO_OPEN", "1")
        .env("TYPING_SUMMARY_RESOURCES_DIR", &resources_dir)
        .env("PORT", port.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    Ok(OwnedServer { child, port })
}

fn wait_for_health(port: u16, timeout: Duration) -> bool {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if health_ok(port) {
            return true;
        }
        thread::sleep(Duration::from_millis(200));
    }
    false
}

/// Asks the server to shut down gracefully, then reaps the child process.
fn shutdown_owned(server: OwnedServer) {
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

fn main() {
    tauri::Builder::default()
        .setup(|app| {
            let port = env::var("TYPING_SUMMARY_PORT")
                .ok()
                .and_then(|v| v.parse::<u16>().ok())
                .unwrap_or(DEFAULT_PORT);

            // Adopt an already-running server when present; otherwise spawn
            // the bundled sidecar and wait until it becomes healthy.
            let mut owned: Option<OwnedServer> = None;
            if !health_ok(port) {
                match spawn_sidecar(port) {
                    Ok(server) => {
                        if wait_for_health(port, HEALTH_TIMEOUT) {
                            owned = Some(server);
                        } else {
                            let mut child = server.child;
                            let _ = child.kill();
                            let _ = child.wait();
                            return Err(format!(
                                "Typing Summary server failed to start on 127.0.0.1:{port}"
                            )
                            .into());
                        }
                    }
                    Err(err) => {
                        return Err(format!(
                            "Typing Summary server is not running on 127.0.0.1:{port} and no bundled server was found ({err}). \
                             Start it with `bun run dev`, or build the desktop bundle with `bun run build:desktop`."
                        )
                        .into());
                    }
                }
            }

            let url: tauri::Url = format!("http://127.0.0.1:{port}")
                .parse()
                .expect("valid server URL");
            tauri::WebviewWindowBuilder::new(app, "main", tauri::WebviewUrl::External(url))
                .title("Typing Summary")
                .inner_size(1280.0, 900.0)
                .min_inner_size(940.0, 600.0)
                .center()
                .build()?;

            app.manage(Mutex::new(owned));
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building tauri application")
        .run(|app_handle, event| {
            if let tauri::RunEvent::ExitRequested { .. } = event {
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
        });
}
