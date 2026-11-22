use serde_json::{json, Value};
use std::{process::Command, time::Duration};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    time::timeout,
};

#[path = "support/local_offline.rs"]
mod local_offline;

const PROJECT: &str = "proj_00000000000000000000000000000001";
const SNAPSHOT: &str = "snap_00000000000000000000000000000002";
const RESTORE_ID: &str = "00000000-0000-0000-0000-000000000003";

async fn read_post(socket: &mut TcpStream, path: &str) -> Value {
    let mut bytes = Vec::new();
    let end = loop {
        let mut buffer = [0; 1024];
        let read = socket.read(&mut buffer).await.unwrap();
        assert_ne!(read, 0);
        bytes.extend_from_slice(&buffer[..read]);
        assert!(bytes.len() < 16 * 1024);
        if let Some(end) = bytes.windows(4).position(|window| window == b"\r\n\r\n") {
            break end + 4;
        }
    };
    let head = std::str::from_utf8(&bytes[..end]).unwrap();
    assert!(head.starts_with(&format!(
        "POST /v1/projects/{PROJECT}/fs/snapshots/{SNAPSHOT}/restore{path} HTTP/1.1\r\n"
    )));
    let head = head.to_ascii_lowercase();
    assert!(head.contains("authorization: bearer fixture-key\r\n"));
    assert!(head.contains("content-type: application/json\r\n"));
    let size: usize = head
        .lines()
        .find_map(|line| line.strip_prefix("content-length:"))
        .map_or(0, |value| value.trim().parse().unwrap());
    assert!(size < 16 * 1024);
    while bytes.len() < end + size {
        let mut buffer = [0; 1024];
        let read = socket.read(&mut buffer).await.unwrap();
        assert_ne!(read, 0);
        bytes.extend_from_slice(&buffer[..read]);
    }
    if size == 0 {
        Value::Null
    } else {
        serde_json::from_slice(&bytes[end..end + size]).unwrap()
    }
}

#[tokio::test]
async fn snapshot_restore_uses_prepared_protocol_and_never_falls_back() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let (commands_done, done) = tokio::sync::oneshot::channel();
    let server = tokio::spawn(async move {
        let options = json!({"mode":"replace_active"});
        let resume = json!({"restoreId":RESTORE_ID,"options":options});
        let entry = runmat_server_client::ids::FsEntryId::from_uuid(uuid::Uuid::from_u128(5));
        let receipt = json!({
            "restoreId": RESTORE_ID,
            "baselineSnapshotId": "snap_00000000000000000000000000000004",
            "appendedSnapshotId": null,
        });
        let start = || {
            (
                "/start",
                options.clone(),
                200,
                json!({"restoreId":RESTORE_ID}),
            )
        };
        let documents = || {
            (
                "/documents",
                json!({"restore":resume,"after":null}),
                200,
                json!({"entryIds":[],"next":null}),
            )
        };
        let denied = json!({"error":{"code":"collaboration.restore_conflict","message":"fixture-private-details"}});
        let unavailable = json!({"error":{"message":"fixture-private-details"}});
        for (path, input, status, output) in [
            start(),
            (
                "/documents",
                json!({"restore":resume,"after":null}),
                200,
                json!({"entryIds":[entry],"next":null}),
            ),
            (
                "/prepare",
                json!({"restore":resume,"entryId":entry}),
                204,
                Value::Null,
            ),
            ("/finish", resume.clone(), 200, receipt.clone()),
            start(),
            documents(),
            ("/finish", resume.clone(), 503, unavailable.clone()),
            ("/finish", resume.clone(), 200, receipt),
            start(),
            documents(),
            ("/finish", resume.clone(), 409, denied),
            start(),
            documents(),
            ("/finish", resume.clone(), 503, unavailable.clone()),
            ("/finish", resume.clone(), 503, unavailable.clone()),
            ("/start", options.clone(), 404, unavailable),
        ] {
            let (mut socket, _) = timeout(Duration::from_secs(15), listener.accept())
                .await
                .unwrap()
                .unwrap();
            let body = timeout(Duration::from_secs(5), read_post(&mut socket, path))
                .await
                .unwrap();
            assert_eq!(body, input);
            let output = if status == 204 {
                String::new()
            } else {
                output.to_string()
            };
            socket.write_all(format!("HTTP/1.1 {status} Fixture\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{output}", output.len()).as_bytes()).await.unwrap();
        }
        // Keep the endpoint live until the final CLI exits. A fallback after
        // the unavailable Start must be observed, not hidden by closing it.
        timeout(Duration::from_secs(15), async {
            tokio::select! {
                biased;
                unexpected = listener.accept() => panic!("unexpected restore request: {:?}", unexpected.map(|(_, addr)| addr)),
                completed = done => completed.unwrap(),
            }
        }).await.unwrap();
    });
    let output = tokio::task::spawn_blocking(move || {
        let temp = tempfile::tempdir().unwrap();
        [(); 5].map(|()| {
            let mut command = Command::new(env!("CARGO_BIN_EXE_runmat"));
            local_offline::configure(&mut command, temp.path());
            command
                .current_dir(temp.path())
                .env("RUNMAT_SERVER_URL", &endpoint)
                .env("RUNMAT_API_KEY", "fixture-key")
                .env("NO_COLOR", "1")
                .args(["fs", "snapshot-restore", SNAPSHOT, "--project", PROJECT]);
            command.output().unwrap()
        })
    })
    .await
    .unwrap();
    let _ = commands_done.send(());
    server.await.unwrap();
    for result in &output[..2] {
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&result.stdout).trim(),
            format!("Restored snapshot {SNAPSHOT}")
        );
    }
    for (result, message) in [
        (&output[2], "The project changed during snapshot restore"),
        (&output[3], "Snapshot restore may have completed"),
        (
            &output[4],
            "RunMat Server rejected snapshot restore during Start (HTTP 404)",
        ),
    ] {
        assert!(!result.status.success());
        assert!(result.stdout.is_empty());
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(stderr.contains(message));
        assert!(!stderr.contains("fixture-private-details"));
        assert!(!stderr.contains("fixture-key"));
    }
}
