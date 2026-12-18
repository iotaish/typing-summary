#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::{
    env,
    io::{Read, Write},
    net::TcpStream,
    time::Duration,
};

const DEFAULT_PORT: u16 = 3000;
const HEALTH_PATH: &str = "/api/health";

/// Minimal HTTP GET against the local Typing Summary server.
/// Returns the raw response (headers + body); empty string on connection failure.
fn http_get(port: u16, path: &str) -> String {
    let mut response = String::new();
    let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) else {
        return response;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(300)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(300)));
    let request = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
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
    let body = http_get(port, HEALTH_PATH);
    body.contains("\"ok\":true") && body.contains("\"app\":\"typing-summary\"")
}

fn main() {
    tauri::Builder::default()
        .setup(|app| {
            let port = env::var("TYPING_SUMMARY_PORT")
                .ok()
                .and_then(|v| v.parse::<u16>().ok())
                .unwrap_or(DEFAULT_PORT);

            if !health_ok(port) {
                return Err(format!(
                    "Typing Summary server is not running on 127.0.0.1:{port}. \
                     Start it first with `bun run dev` (or `bun run start`)."
                )
                .into());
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

            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
