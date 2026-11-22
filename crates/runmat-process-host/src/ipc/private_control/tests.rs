use std::io::{Read, Write};

use tokio::io::{AsyncReadExt, AsyncWriteExt};

use super::{PrivateControlEndpoint, PrivateControlListener};
use crate::ipc::{HostHandshake, SessionSecret};

const FILE_CONTROL_SECRET_ENV: &str = "RUNMAT_TEST_FILE_CONTROL_SECRET";
const CONTROL_PROBE: &[u8] = b"file_control_only_probe";
const CONTROL_REPLY: &[u8] = b"file_control_only_reply";

fn file_control_handshake() -> HostHandshake {
    HostHandshake::new("process-host-file-control-test", 1, 1024)
}

#[tokio::test]
async fn separate_control_channels_round_trip_and_writer_shutdown_reaches_host() {
    let listener = PrivateControlListener::bind().expect("private listener");
    let endpoint = PrivateControlEndpoint::decode(&listener.endpoint().encode().unwrap()).unwrap();
    let host = std::thread::spawn(move || {
        let mut control = endpoint.connect_blocking().expect("host connects");
        let mut input = Vec::new();
        control.reader.read_to_end(&mut input).expect("driver EOF");
        assert_eq!(input, b"request");
        control.writer.write_all(b"response").unwrap();
        control.writer.flush().unwrap();
    });
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        let mut control = listener.accept().await.expect("parent accepts");
        control.writer.write_all(b"request").await.unwrap();
        control.writer.shutdown().await.unwrap();
        let mut output = Vec::new();
        control.reader.read_to_end(&mut output).await.unwrap();
        assert_eq!(output, b"response");
    })
    .await
    .expect("half-close must not wait for parent drop");
    host.join().unwrap();
}

#[test]
fn bootstrap_decode_rejects_a_shared_channel() {
    let encoded = r#"{"request":"same","response":"same"}"#;
    assert!(PrivateControlEndpoint::decode(encoded).is_err());
}

#[tokio::test]
async fn async_host_keeps_response_after_request_half_close() {
    let listener = PrivateControlListener::bind().unwrap();
    let endpoint = listener.endpoint().clone();
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        let host = async {
            let mut control = endpoint.connect().await.unwrap();
            let mut request = Vec::new();
            control.reader.read_to_end(&mut request).await.unwrap();
            assert_eq!(request, b"request");
            control.writer.write_all(b"response").await.unwrap();
            control.writer.shutdown().await.unwrap();
        };
        let driver = async {
            let mut control = listener.accept().await.unwrap();
            control.writer.write_all(b"request").await.unwrap();
            control.writer.shutdown().await.unwrap();
            let mut response = Vec::new();
            control.reader.read_to_end(&mut response).await.unwrap();
            assert_eq!(response, b"response");
        };
        tokio::join!(host, driver);
    })
    .await
    .expect("async half-close must not wait for the whole connection to drop");
}

#[tokio::test]
async fn application_stdout_and_stderr_do_not_enter_the_child_control_channel() {
    use crate::StdioPolicy;

    let listener = PrivateControlListener::bind().unwrap();
    let mut command = application_output_command();
    command.stdio = StdioPolicy::PrivateControl(listener.endpoint().clone());
    let mut child = command.spawn().await.unwrap();
    let mut output = child.take_application_output().unwrap();
    let exchange = async {
        let mut control = listener.accept().await.unwrap();
        control.writer.write_all(b"request").await.unwrap();
        control.writer.shutdown().await.unwrap();
        let mut response = Vec::new();
        control.reader.read_to_end(&mut response).await.unwrap();
        assert_eq!(response, b"response");
    };
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let ((), stdout_read, stderr_read) =
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            tokio::join!(
                exchange,
                output.stdout.read_to_end(&mut stdout),
                output.stderr.read_to_end(&mut stderr)
            )
        })
        .await
        .expect("child application output must not block its control protocol");
    stdout_read.unwrap();
    stderr_read.unwrap();
    let diagnostics = child.captured_stderr();
    assert!(
        diagnostics.begin_capture().is_err(),
        "application pipe has one diagnostic producer"
    );
    output.stderr_diagnostics.observe(&stderr).unwrap();
    output.stderr_diagnostics.finish(Ok(()));
    assert_eq!(diagnostics.bytes(), stderr);
    assert_eq!(
        diagnostics.completion(),
        crate::ProcessOutputCompletion::EndOfStream
    );
    assert!(child.wait_and_retire_tree().await.unwrap().success);
    assert!(String::from_utf8(stdout)
        .unwrap()
        .contains("application stdout"));
    assert!(String::from_utf8(stderr)
        .unwrap()
        .contains("application stderr"));
}

#[tokio::test]
async fn owned_child_logs_and_authenticated_control_stay_separate() {
    use crate::ipc::{authenticate_driver, read_payload, write_payload};
    use crate::{ChildLifetime, ProcessSpawnEvidence, StdioPolicy};

    let logs = tempfile::tempdir().unwrap();
    let stdout = logs.path().join("stdout.log");
    let stderr = logs.path().join("stderr.log");
    std::fs::write(&stdout, "previous stdout\n").unwrap();
    std::fs::write(&stderr, "previous stderr\n").unwrap();
    let listener = PrivateControlListener::bind().unwrap();
    let secret = SessionSecret::generate();
    let mut command = application_output_command();
    command.stdio = StdioPolicy::Files {
        stdout: stdout.clone(),
        stderr: stderr.clone(),
    };
    command
        .environment
        .insert(FILE_CONTROL_SECRET_ENV.into(), secret.expose_hex());
    command
        .environment
        .insert(super::BOOTSTRAP_ENV.into(), "unselected endpoint".into());
    let evidence = ProcessSpawnEvidence::default();
    let mut detached = command.clone();
    detached.lifetime = ChildLifetime::Detached;
    assert!(matches!(
        detached
            .spawn_observed_with_file_control(&evidence, listener.endpoint())
            .await,
        Err(crate::ProcessHostError::Configuration(_)),
    ));
    assert!(!evidence.is_unverified());
    let mut child = command
        .spawn_observed_with_file_control(&evidence, listener.endpoint())
        .await
        .unwrap();
    assert!(evidence.is_unverified());
    assert!(child.owns_process_tree());
    let exit = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        let mut control = listener.accept().await.unwrap();
        let session = authenticate_driver(
            &mut control.reader,
            &mut control.writer,
            file_control_handshake(),
            &secret,
        )
        .await
        .unwrap();
        write_payload(&mut control.writer, CONTROL_PROBE, session.limits)
            .await
            .unwrap();
        control.writer.shutdown().await.unwrap();
        let reply = read_payload(&mut control.reader, session.limits)
            .await
            .unwrap();
        assert_eq!(reply.as_slice(), CONTROL_REPLY);
        child.wait_and_retire_tree().await.unwrap()
    })
    .await;
    let exit = match exit {
        Ok(exit) => exit,
        Err(error) => {
            child.terminate_tree().await.unwrap();
            panic!("file-backed private child did not complete before deadline: {error}");
        }
    };
    assert!(exit.success);
    let stdout = std::fs::read_to_string(stdout).unwrap();
    let stderr = std::fs::read_to_string(stderr).unwrap();
    assert!(stdout.starts_with("previous stdout\n"));
    assert!(stderr.starts_with("previous stderr\n"));
    assert!(stdout.contains("application stdout"));
    assert!(stderr.contains("application stderr"));
    assert!(!stdout.contains("application stderr"));
    assert!(!stderr.contains("application stdout"));
    for content in [&stdout, &stderr] {
        assert!(!content.contains(std::str::from_utf8(CONTROL_PROBE).unwrap()));
        assert!(!content.contains(std::str::from_utf8(CONTROL_REPLY).unwrap()));
    }
}

fn application_output_command() -> crate::HostCommand {
    let mut command = crate::HostCommand::new(std::env::current_exe().unwrap());
    command.arguments = vec![
        "--exact".into(),
        "ipc::private_control::tests::application_output_fixture".into(),
        "--nocapture".into(),
    ];
    command
}

#[test]
fn application_output_fixture() {
    if std::env::var_os(super::BOOTSTRAP_ENV).is_none() {
        return;
    }
    let mut control = super::connect_host_blocking().unwrap();
    println!("application stdout");
    eprintln!("application stderr");
    if let Ok(secret) = std::env::var(FILE_CONTROL_SECRET_ENV) {
        use crate::ipc::{
            authenticate_host_blocking, read_payload_blocking, write_payload_blocking,
        };

        std::env::remove_var(FILE_CONTROL_SECRET_ENV);
        let session = authenticate_host_blocking(
            &mut control.reader,
            &mut control.writer,
            file_control_handshake(),
            &SessionSecret::from_hex(&secret).unwrap(),
        )
        .unwrap();
        let request = read_payload_blocking(&mut control.reader, session.limits).unwrap();
        assert_eq!(request.as_slice(), CONTROL_PROBE);
        write_payload_blocking(&mut control.writer, CONTROL_REPLY, session.limits).unwrap();
        return;
    }
    let mut request = Vec::new();
    control.reader.read_to_end(&mut request).unwrap();
    assert_eq!(request, b"request");
    control.writer.write_all(b"response").unwrap();
    control.writer.flush().unwrap();
}
