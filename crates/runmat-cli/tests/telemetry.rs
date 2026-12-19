use serde_json::Value;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::Command;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;
use tempfile::TempDir;

fn get_binary_path() -> PathBuf {
    let mut path = std::env::current_exe().unwrap();
    path.pop();
    if path.ends_with("deps") {
        path.pop();
    }
    path.push("runmat");
    path
}

fn write_script() -> (TempDir, PathBuf) {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("script.m");
    // pause gives telemetry thread time to flush before process exit
    fs::write(&path, "pause(0.5);\ndisp('telemetry');").unwrap();
    (dir, path)
}

fn write_config(dir: &TempDir, endpoint: &str, telemetry_enabled: bool) -> PathBuf {
    let path = dir.path().join("runmat.toml");
    let content = format!(
        r#"
[runtime]
[runtime.telemetry]
enabled = {telemetry_enabled}
show_payloads = false
http_endpoint = "{endpoint}"
udp_endpoint = ""
queue_size = 256
sync_mode = true
drain_mode = "all"
drain_timeout_ms = 50
require_ingestion_key = false

[runtime.accelerate]
enabled = false
provider = "inprocess"
allow_inprocess_fallback = true
wgpu_power_preference = "auto"
wgpu_force_fallback_adapter = false

[runtime.accelerate.auto_offload]
enabled = false
calibrate = false
log_level = "off"
"#
    );
    fs::write(&path, content).unwrap();
    path
}

#[test]
fn telemetry_http_events_fire_for_script_execution() {
    let (dir, script) = write_script();
    let (endpoint, rx) = start_http_probe(2);
    let config = write_config(&dir, &endpoint, true);

    let output = Command::new(get_binary_path())
        .env("HOME", dir.path())
        .env("USERPROFILE", dir.path())
        .env_remove("DO_NOT_TRACK")
        .env_remove("RUNMAT_TELEMETRY")
        .env_remove("RUNMAT_RUNTIME__TELEMETRY__ENABLED")
        .arg(script)
        .env("RUNMAT_CONFIG", &config)
        .env("RUNMAT_TELEMETRY_KEY", "test-key")
        .output()
        .expect("runmat execution");
    assert!(
        output.status.success(),
        "runmat failed: {}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );

    let first = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("session payload");
    let second = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("value payload");

    assert!(contains_event(&first, "runtime.run.started"));
    assert!(contains_event(&second, "runtime.run.finished"));
    assert!(contains_uuid(&first));
    assert!(contains_uuid(&second));
}

#[test]
fn telemetry_respects_each_opt_out_before_creating_an_identifier() {
    for (disable_cli, flag) in [
        (true, None),
        (false, None),
        (false, Some(("DO_NOT_TRACK", "1"))),
        (false, Some(("RUNMAT_TELEMETRY", "0"))),
        (false, Some(("RUNMAT_RUNTIME__TELEMETRY__ENABLED", "false"))),
    ] {
        let (dir, script) = write_script();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let endpoint = format!("http://{}/ingest", listener.local_addr().unwrap());
        let config = write_config(&dir, &endpoint, disable_cli || flag.is_some());
        let mut command = Command::new(get_binary_path());
        if disable_cli {
            command.arg("--no-telemetry");
        }
        command
            .arg(script)
            .env("RUNMAT_CONFIG", &config)
            .env("HOME", dir.path())
            .env("USERPROFILE", dir.path())
            .env_remove("DO_NOT_TRACK")
            .env_remove("RUNMAT_TELEMETRY")
            .env_remove("RUNMAT_RUNTIME__TELEMETRY__ENABLED");
        if let Some((name, value)) = flag {
            command.env(name, value);
        }
        let output = command.output().expect("runmat execution");
        assert!(
            output.status.success(),
            "{flag:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            listener.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock,
            "unexpected telemetry connection with {flag:?}"
        );
        assert!(
            !dir.path().join(".runmat/telemetry_id").exists(),
            "unexpected telemetry ID with {flag:?}"
        );
    }
}

fn start_http_probe(expected: usize) -> (String, mpsc::Receiver<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        for stream in listener.incoming().flatten().take(expected) {
            if let Some(body) = read_http_request(stream) {
                let _ = tx.send(body);
            }
        }
    });
    (format!("http://127.0.0.1:{}/ingest", addr.port()), rx)
}

fn read_http_request(stream: TcpStream) -> Option<String> {
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let mut content_length = 0usize;
    let mut line = String::new();
    loop {
        line.clear();
        reader.read_line(&mut line).ok()?;
        if line == "\r\n" {
            break;
        }
        let lower = line.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("content-length:") {
            content_length = rest.trim().parse().ok()?;
        }
    }
    let mut body = vec![0u8; content_length];
    reader.read_exact(&mut body).ok()?;
    let mut writer = stream;
    let _ = writer.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK");
    Some(String::from_utf8_lossy(&body).to_string())
}

fn contains_event(body: &str, expected: &str) -> bool {
    serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|value| value.get("event_label").cloned())
        .and_then(|label| label.as_str().map(|s| s == expected))
        .unwrap_or(false)
}

fn contains_uuid(body: &str) -> bool {
    serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|value| value.get("uuid").cloned())
        .and_then(|value| value.as_str().map(|s| !s.trim().is_empty()))
        .unwrap_or(false)
}
