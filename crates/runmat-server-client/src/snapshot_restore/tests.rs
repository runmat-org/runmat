use super::*;
use serde_json::{json, Value};
use std::future::pending;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
    sync::oneshot,
    task::JoinHandle,
    time::timeout,
};

enum Reply {
    Json(u16, Value),
    Prepared,
    FinishDispatched(oneshot::Sender<()>),
}

async fn fixture(
    steps: Vec<(SnapshotRestoreStep, Reply)>,
) -> (PreparedSnapshotRestore, JoinHandle<Vec<Value>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let project = ProjectId::from_uuid(Uuid::from_u128(1));
    let snapshot = SnapshotId::from_uuid(Uuid::from_u128(2));
    let client = PreparedSnapshotRestore::new(
        &endpoint,
        "test-key",
        &project,
        &snapshot,
        SnapshotRestoreOptions {
            mode: SnapshotRestoreMode::AppendSnapshot,
            message: Some("Before edits".into()),
            tag: Some("history-test".into()),
        },
    )
    .unwrap();
    let server = tokio::spawn(async move {
        let mut bodies = Vec::new();
        for (step, reply) in steps {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut bytes = Vec::new();
            let header_end = loop {
                let mut chunk = [0; 1024];
                let read = socket.read(&mut chunk).await.unwrap();
                assert_ne!(read, 0);
                bytes.extend_from_slice(&chunk[..read]);
                assert!(bytes.len() < 16 * 1024);
                if let Some(end) = bytes.windows(4).position(|part| part == b"\r\n\r\n") {
                    break end + 4;
                }
            };
            let header = std::str::from_utf8(&bytes[..header_end]).unwrap();
            assert!(header.starts_with(&format!(
                "POST /v1/projects/{project}/fs/snapshots/{snapshot}/restore/{} HTTP/1.1\r\n",
                step.segment()
            )));
            let header = header.to_ascii_lowercase();
            assert!(header.contains("authorization: bearer test-key\r\n"));
            let length: usize = header
                .lines()
                .find_map(|line| line.strip_prefix("content-length:"))
                .unwrap()
                .trim()
                .parse()
                .unwrap();
            assert!(length < 16 * 1024);
            while bytes.len() < header_end + length {
                let mut chunk = [0; 1024];
                let read = socket.read(&mut chunk).await.unwrap();
                assert_ne!(read, 0);
                bytes.extend_from_slice(&chunk[..read]);
            }
            bodies.push(serde_json::from_slice(&bytes[header_end..header_end + length]).unwrap());
            let (status, body) = match reply {
                Reply::Json(status, body) => (status, body.to_string()),
                Reply::Prepared => (204, String::new()),
                Reply::FinishDispatched(cancel) => {
                    cancel.send(()).unwrap();
                    // The Server received the finish, but its receipt never reaches the client.
                    continue;
                }
            };
            socket.write_all(format!("HTTP/1.1 {status} Test\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()).as_bytes()).await.unwrap();
        }
        bodies
    });
    (client, server)
}

fn receipt(id: Uuid) -> Value {
    json!({"restoreId":id,"baselineSnapshotId":SnapshotId::from_uuid(Uuid::from_u128(3)),
        "appendedSnapshotId":SnapshotId::from_uuid(Uuid::from_u128(4))})
}

#[tokio::test]
async fn pages_selected_restore_and_recovers_only_the_same_finish() {
    use SnapshotRestoreStep::*;
    let restore_id = Uuid::from_u128(9);
    let entry_a = FsEntryId::from_uuid(Uuid::from_u128(1));
    let entry_b = FsEntryId::from_uuid(Uuid::from_u128(2));
    let (client, fixture) = fixture(vec![
        (Start, Reply::Json(200, json!({"restoreId": restore_id}))),
        (
            Documents,
            Reply::Json(200, json!({"entryIds":[entry_a],"next":entry_a})),
        ),
        (Prepare, Reply::Prepared),
        (
            Documents,
            Reply::Json(200, json!({"entryIds":[entry_b],"next":null})),
        ),
        (Prepare, Reply::Prepared),
        (
            Finish,
            Reply::Json(503, json!({"message":"internal details"})),
        ),
        (
            Finish,
            Reply::Json(
                409,
                json!({"message":"the retry does not disprove the first commit"}),
            ),
        ),
        (Finish, Reply::Json(200, receipt(restore_id))),
    ])
    .await;
    let Err(SnapshotRestoreError::FinishUncertain(pending_finish)) =
        timeout(Duration::from_secs(5), client.restore(pending()))
            .await
            .unwrap()
    else {
        panic!("a failed replay must keep the original uncertain outcome");
    };
    let completed = timeout(Duration::from_secs(5), pending_finish.reconcile(pending()))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        completed,
        serde_json::from_value(receipt(restore_id)).unwrap()
    );
    let options = json!({"mode":"append_snapshot","message":"Before edits","tag":"history-test"});
    let resume = json!({"restoreId":restore_id,"options":options});
    assert_eq!(
        fixture.await.unwrap(),
        vec![
            options,
            json!({"restore":resume,"after":null}),
            json!({"restore":resume,"entryId":entry_a}),
            json!({"restore":resume,"after":entry_a}),
            json!({"restore":resume,"entryId":entry_b}),
            resume.clone(),
            resume.clone(),
            resume
        ]
    );
}

#[tokio::test]
async fn cancellation_before_dispatch_is_not_the_same_as_cancellation_during_finish() {
    use SnapshotRestoreStep::*;
    let restore_id = Uuid::from_u128(10);
    let (cancel, cancelled) = oneshot::channel();
    let (client, fixture) = fixture(vec![
        (Start, Reply::Json(200, json!({"restoreId":restore_id}))),
        (
            Documents,
            Reply::Json(200, json!({"entryIds":[],"next":null})),
        ),
        (Finish, Reply::FinishDispatched(cancel)),
        (Finish, Reply::Json(200, receipt(restore_id))),
    ])
    .await;
    assert!(matches!(
        client.restore(std::future::ready(())).await,
        Err(SnapshotRestoreError::Cancelled)
    ));
    let Err(SnapshotRestoreError::FinishUncertain(pending_finish)) = timeout(
        Duration::from_secs(5),
        client.restore(async {
            cancelled.await.unwrap();
        }),
    )
    .await
    .unwrap() else {
        panic!("a dispatched finish can commit after local cancellation");
    };
    let Err(SnapshotRestoreError::FinishUncertain(pending_finish)) =
        pending_finish.reconcile(std::future::ready(())).await
    else {
        panic!("a cancelled recovery cannot establish the first outcome");
    };
    let complete = timeout(Duration::from_secs(5), pending_finish.reconcile(pending()))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(complete.restore_id, restore_id);
    let bodies = fixture.await.unwrap();
    assert_eq!(bodies[2], bodies[3]);
}

#[test]
fn rejects_missing_nonadvancing_or_out_of_order_document_cursors() {
    let a = FsEntryId::from_uuid(Uuid::from_u128(1));
    let b = FsEntryId::from_uuid(Uuid::from_u128(2));
    assert!(serde_json::from_value::<DocumentPage>(json!({"entryIds":[a]})).is_err());
    for (after, page) in [
        (None, json!({"entryIds":[b,a],"next":null})),
        (Some(&a), json!({"entryIds":[a],"next":a})),
        (None, json!({"entryIds":[a],"next":b})),
        (Some(&a), json!({"entryIds":[],"next":null})),
    ] {
        assert!(matches!(
            serde_json::from_value::<DocumentPage>(page)
                .unwrap()
                .check(after),
            Err(SnapshotRestoreError::InvalidResponse(
                SnapshotRestoreStep::Documents
            ))
        ));
    }
}
