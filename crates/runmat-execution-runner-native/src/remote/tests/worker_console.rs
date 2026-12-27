use runmat_execution::console::{ConsoleCompletion, ConsoleLimits, ConsoleStream};

use super::*;
use crate::remote::test_ids::worker_allocation;
use crate::remote::test_worker::RelayServer;
use crate::remote::worker_entry::{run_remote_worker_relay, RemoteWorkerRelayRequest};

/// The end of a run of `source` that keeps its console, on a worker behind the relay or in the
/// driver itself, with the texts that say why it failed.
async fn run(
    run_id: &str,
    source: &str,
    with_worker: bool,
) -> (
    DriverRunTarget,
    Option<ProgramExecutionOutputs>,
    Vec<String>,
) {
    let (program, _, bytes) = crate::remote::pool_tests::executable_bundle_of(source).await;
    let bundle =
        runmat_execution_artifact::archive::read_bundle(bytes.as_slice(), ArchiveLimits::default())
            .unwrap();
    let end = RunEnd {
        console: Some(ConsoleLimits::CLUSTER_RUN),
        ..RunEnd::default()
    };
    let (control, run_key) = if with_worker {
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
            ..end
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
        let driven = tokio::select! {
            driven = &mut driver => driven,
            ended = &mut worker => {
                ended.expect("the worker serves its driver until the run ends");
                driver.await
            }
        };
        relay.abort();
        driven
    } else {
        drive_encrypted_request(run_id, bundle, None, Some(program.callable), end).await
    };

    let state = control.state.lock().unwrap();
    let diagnostics = state
        .diagnostics
        .iter()
        .filter_map(|(_, id)| state.downloads.get(id.as_ref()?))
        .map(|text| open_object(&run_key, text, run_id, EncryptionPurpose::DetailedEvent).unwrap())
        .map(|text| String::from_utf8_lossy(&text).into_owned())
        .collect::<Vec<_>>();
    let (target, result) = state.transitions.last().unwrap();
    let outputs = result.as_ref().map(|result| {
        let result = open_object(
            &run_key,
            &state.downloads[result],
            run_id,
            EncryptionPurpose::Result,
        )
        .unwrap();
        let outputs = serde_json::from_slice::<ProgramExecutionOutputs>(&result).unwrap();
        outputs.validate().unwrap();
        outputs
    });
    (*target, outputs, diagnostics)
}

/// What the main program printed to one stream.
fn text(outputs: &ProgramExecutionOutputs, stream: ConsoleStream) -> String {
    assert!(outputs.console_scopes.is_empty());
    let console = outputs.root_console().unwrap();
    assert_eq!(console.completion(), ConsoleCompletion::Complete);
    console
        .records()
        .iter()
        .filter(|record| record.stream == stream)
        .map(|record| &*record.text)
        .collect()
}

fn lines(count: usize) -> String {
    (1..=count).map(|k| format!("line {k}\n")).collect()
}

/// A script on a worker behind the relay returns everything it printed, in order.
#[tokio::test]
async fn a_worker_behind_the_relay_returns_the_output_of_its_script() {
    let _gc = runmat_gc::gc_test_guard();
    let source =
        "function y = answer(); disp('start'); for k = 1:300; fprintf('line %d\\n', k); end; \
         fprintf(2, 'note\\n'); disp('end'); y = 42; end\n";
    let (target, outputs, diagnostics) = run("run-worker-console", source, true).await;
    assert_eq!(target, DriverRunTarget::Succeeded, "{diagnostics:?}");
    let outputs = outputs.unwrap();
    assert_eq!(
        text(&outputs, ConsoleStream::Stdout),
        format!("start\n{}end\n", lines(300))
    );
    assert_eq!(text(&outputs, ConsoleStream::Stderr), "note\n");
}

const LEFT_OUT: &str =
    "This run printed more than a cluster run keeps, so the rest of its output isn't shown.\n";

/// A script that prints more than the run keeps still returns its result.
#[tokio::test]
async fn a_script_that_prints_too_much_returns_its_result() {
    let _gc = runmat_gc::gc_test_guard();
    let source =
        "function y = answer(); for k = 1:5000; fprintf('line %d\\n', k); end; y = 42; end\n";
    for (run_id, with_worker) in [("run-prints-alone", false), ("run-prints-worker", true)] {
        let (target, outputs, diagnostics) = run(run_id, source, with_worker).await;
        assert_eq!(target, DriverRunTarget::Succeeded, "{diagnostics:?}");
        let outputs = outputs.unwrap();
        assert_eq!(text(&outputs, ConsoleStream::Stdout), lines(4095));
        assert_eq!(text(&outputs, ConsoleStream::Stderr), LEFT_OUT);
        assert!(
            format!("{:?}", outputs.response).contains("42"),
            "{:?}",
            outputs.response
        );
    }
}

/// A script that fails after it printed too much still says why it failed.
#[tokio::test]
async fn a_script_that_fails_after_printing_too_much_says_why() {
    let _gc = runmat_gc::gc_test_guard();
    let source = "function y = answer(); for k = 1:5000; fprintf('line %d\\n', k); end; \
         y = 42; error('the pump is missing'); end\n";
    for (run_id, with_worker) in [("run-fails-alone", false), ("run-fails-worker", true)] {
        let (target, outputs, diagnostics) = run(run_id, source, with_worker).await;
        assert_eq!(target, DriverRunTarget::Failed);
        let reason = format!("{:?} {diagnostics:?}", outputs.map(|end| end.response));
        assert!(reason.contains("the pump is missing"), "{reason}");
    }
}
