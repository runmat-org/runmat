#[cfg(unix)]
#[tokio::test]
async fn dropping_server_releases_authority_with_silent_connections_and_live_runtime() {
    let base = tempfile::tempdir().unwrap();
    let temp = tempfile::Builder::new()
        .prefix(&"long".repeat(30))
        .tempdir_in(base.path())
        .unwrap();
    let config = crate::supervisor::tests::test_config(&temp);
    let paths = config.paths.clone();
    let client = crate::supervisor::LocalSupervisorClient::new(config.clone());
    let server = tokio::spawn(crate::supervisor::run_local_supervisor(config.clone()));
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            if client.ping().await.is_ok() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert!(paths.socket.exists());
    let (socket, _alias) = paths.socket_address().unwrap();
    let silent = tokio::net::UnixStream::connect(socket).await.unwrap();
    // A real ping lets the listener accept and poll the silent connection too.
    client.ping().await.unwrap();
    server.abort();
    assert!(server.await.unwrap_err().is_cancelled());
    assert!(
        runmat_filesystem::ExclusiveFileLock::try_acquire(&paths.root.join("supervisor.lock"))
            .unwrap()
            .is_some(),
        "a detached service task retained original authority"
    );
    drop(silent);
    let reopened = crate::supervisor::LocalSupervisor::open(config).unwrap();
    drop(reopened);
}

#[tokio::test]
async fn oversized_response_delivers_a_bounded_failure_on_the_original_frame() {
    use super::*;
    let response = SupervisorResponse::Error {
        code: "original".into(),
        message: "x".repeat(SUPERVISOR_MAX_MESSAGE_BYTES as usize),
    };
    let payload = response_payload(&response).unwrap();
    assert!(payload.len() < 1024);
    let limits = FrameLimits {
        max_message_bytes: SUPERVISOR_MAX_MESSAGE_BYTES,
    };
    let (mut producer, mut consumer) = tokio::io::duplex(4096);
    write_payload(&mut producer, &payload, limits)
        .await
        .unwrap();
    let received = read_payload(&mut consumer, limits).await.unwrap();
    let decoded: SupervisorResponse = serde_json::from_slice(&received).unwrap();
    assert!(matches!(decoded, SupervisorResponse::Error { code, .. }
        if code == "response_encoding_failed"));
}

#[tokio::test]
async fn ping_decode_does_not_wait_for_bulk_preparation_capacity() {
    use super::*;
    let preparation = super::super::preparation::Preparation::new();
    let other = preparation.clone();
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let work = tokio::spawn(async move {
        other
            .run(move || {
                let _ = started_tx.send(());
                release_rx.recv().unwrap();
                Ok(())
            })
            .await
    });
    started_rx.await.unwrap();
    let request = SupervisorRequest {
        protocol_version: SUPERVISOR_PROTOCOL_VERSION,
        config_identity: runmat_execution::Digest::sha256(b"test config"),
        authentication_token: "test token".into(),
        local_fea_organization: Default::default(),
        command: super::super::protocol::SupervisorCommand::Ping,
    };
    let result = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        decode_request(&preparation, serde_json::to_vec(&request).unwrap()),
    )
    .await;
    release_tx.send(()).unwrap();
    work.await.unwrap().unwrap();
    assert!(matches!(
        result.unwrap().unwrap().command,
        super::super::protocol::SupervisorCommand::Ping
    ));
}

#[tokio::test]
async fn dropping_preparation_waiter_releases_authority_before_readonly_work_finishes() {
    let temp = tempfile::tempdir().unwrap();
    let config = crate::supervisor::tests::test_config(&temp);
    let paths = config.paths.clone();
    let supervisor = crate::supervisor::LocalSupervisor::open(config).unwrap();
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let (finished_tx, finished_rx) = tokio::sync::oneshot::channel();
    let waiter = tokio::spawn(async move {
        supervisor
            .preparation
            .run(move || {
                let _ = started_tx.send(());
                release_rx.recv().unwrap();
                let _ = finished_tx.send(());
                Ok(())
            })
            .await
    });
    started_rx.await.unwrap();
    waiter.abort();
    assert!(waiter.await.unwrap_err().is_cancelled());
    let authority = runmat_filesystem::ExclusiveFileLock::try_acquire(&paths.lock).unwrap();
    release_tx.send(()).unwrap();
    finished_rx.await.unwrap();
    assert!(
        authority.is_some(),
        "read-only preparation retained the durable owner after its waiter dropped"
    );
}
