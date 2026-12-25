use runmat_execution::console::{ConsoleCompletion, ConsoleLimits, ConsoleStream};

use super::*;
use crate::remote::test_ids::worker_allocation;
use crate::remote::test_worker::RelayServer;
use crate::remote::worker_entry::{run_remote_worker_relay, RemoteWorkerRelayRequest};

/// A script on a worker behind the relay returns everything it printed, in order.
#[tokio::test]
async fn a_worker_behind_the_relay_returns_the_output_of_its_script() {
    let _gc = runmat_gc::gc_test_guard();
    let run_id = "run-worker-console";
    let (program, _, bytes) = crate::remote::pool_tests::executable_bundle_of(
        "function y = answer(); disp('start'); for k = 1:300; fprintf('line %d\\n', k); end; \
         fprintf(2, 'note\\n'); disp('end'); y = 42; end\n",
    )
    .await;
    let bundle =
        runmat_execution_artifact::archive::read_bundle(bytes.as_slice(), ArchiveLimits::default())
            .unwrap();

    let relay = RelayServer::bind().await;
    let relay_url = relay.ws_url("worker");
    let allocation = worker_allocation(run_id, "worker-1", 11, &resource_request());
    let worker = runmat_execution_runner::WorkerSpec {
        id: runmat_execution::identity::WorkerId::derive(&[run_id.as_bytes(), b"worker-1"]),
        pool_id: runmat_execution::PoolId::derive(&[run_id.as_bytes(), b"remote-pool"]),
        resources: crate::remote::pool_resources::inventory(&resource_request(), &[]).unwrap(),
        host: allocation.host.clone(),
    };
    let end = RunEnd {
        worker: Some((relay.http_base(), allocation)),
        console: Some(ConsoleLimits {
            max_records: 4096,
            max_text_bytes: 1024 * 1024,
        }),
        ..RunEnd::default()
    };
    let worker = run_remote_worker_relay(RemoteWorkerRelayRequest {
        url: &relay_url,
        headers: &[],
        run_identity: run_id.into(),
        worker,
        driver_fence: 1,
        session_id: crate::remote::worker_env::session_id(run_id, "worker-1"),
        run_key: RunKeyMaterial::from_entropy([9; 32]).unwrap(),
        limits: runmat_execution_transport_native::frame::FrameLimits::default(),
        ready_v1: false,
    });
    let relay = tokio::spawn(relay.forward_pair());
    let driver = drive_encrypted_request(run_id, bundle, None, Some(program.callable), end);
    tokio::pin!(worker, driver);
    let (control, run_key) = tokio::select! {
        driven = &mut driver => driven,
        ended = &mut worker => {
            ended.expect("the worker serves its driver until the run ends");
            driver.await
        }
    };
    relay.abort();

    let state = control.state.lock().unwrap();
    let diagnostics = state
        .diagnostics
        .iter()
        .filter_map(|(_, id)| state.downloads.get(id.as_ref()?))
        .map(|text| open_object(&run_key, text, run_id, EncryptionPurpose::DetailedEvent).unwrap())
        .map(|text| String::from_utf8_lossy(&text).into_owned())
        .collect::<Vec<_>>();
    let (target, result) = state.transitions.last().unwrap();
    assert_eq!(*target, DriverRunTarget::Succeeded, "{diagnostics:?}");
    let result = open_object(
        &run_key,
        &state.downloads[result.as_ref().unwrap()],
        run_id,
        EncryptionPurpose::Result,
    )
    .unwrap();
    let outputs = serde_json::from_slice::<ProgramExecutionOutputs>(&result).unwrap();
    outputs.validate().unwrap();
    assert!(outputs.console_scopes.is_empty());
    let console = outputs.root_console().unwrap();
    assert_eq!(console.completion(), ConsoleCompletion::Complete);
    let text = |stream: ConsoleStream| {
        console
            .records()
            .iter()
            .filter(|record| record.stream == stream)
            .map(|record| &*record.text)
            .collect::<String>()
    };
    let lines = (1..=300).map(|k| format!("line {k}\n")).collect::<String>();
    assert_eq!(text(ConsoleStream::Stdout), format!("start\n{lines}end\n"));
    assert_eq!(text(ConsoleStream::Stderr), "note\n");
}
