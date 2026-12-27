#![cfg(unix)]
//! The command that sends a cluster run waits for a machine, and ends the run when it gives up.

use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const PROJECT: &str = "018f0000-0000-7000-8000-000000000001";
const TIME: &str = "2020-01-01T00:00:00Z";

fn run_in(state: &str) -> serde_json::Value {
    let resources = serde_json::json!({
        "accelerators": [], "cpuMillicores": 1000, "maximumWallMillis": 3_600_000,
        "memoryBytes": 1, "scratchBytes": 1,
    });
    serde_json::json!({
        "id": "run", "orgId": "org", "projectId": PROJECT, "submittedBy": "person",
        "clusterId": "cluster", "queue": "default", "projectRevision": "revision",
        "bundleCiphertextSizeClass": "small", "compatibilityFingerprints": {},
        "resources": resources, "workerCount": 0, "workerResources": resources,
        "billingState": "none", "reservedCoreMicroHours": 0, "state": state,
        "version": 1, "createdAt": TIME, "updatedAt": TIME,
    })
}

/// The identity of a machine that nobody signed.
fn unsigned_machine() -> serde_json::Value {
    let recipient = serde_json::json!({
        "suite": "suite", "publicKey": "AA", "fingerprint": "f",
        "validAfterUnixMillis": 0, "validBeforeUnixMillis": 1,
    });
    serde_json::json!({
        "runId": "run", "state": "awaiting-identity-verification", "allocationLeaseId": "lease",
        "fencingToken": 1, "relayPath": "/relay", "relayTicket": "ticket",
        "relayProtocol": "relay", "evidenceDigest": "digest",
        "endpointIdentity": {
            "leaseId": "lease", "nodeId": "node", "createdAt": TIME,
            "evidence": {
                "schemaVersion": 1, "orgId": "org", "clusterId": "cluster", "nodeId": "node",
                "allocationLeaseId": "lease", "fencingToken": 1, "runIdentity": "run",
                "identityPublicKey": "AA", "identityFingerprint": "f", "recipient": recipient,
                "directQuicEndpoints": [], "trustTier": "customer-trusted",
                "issuedAtUnixMillis": 0, "expiresAtUnixMillis": 1, "signature": "AA",
            },
        },
    })
}

/// A server that keeps its run open until it is cancelled. The run gets `machine`, or none.
/// Returns the address and the state of the run, which is empty before there is one.
fn serve(machine: Option<serde_json::Value>) -> (String, Arc<Mutex<&'static str>>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let state = Arc::new(Mutex::new(""));
    let current = Arc::clone(&state);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut request = String::new();
            reader.read_line(&mut request).unwrap();
            let mut length = 0;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let line = line.trim().to_ascii_lowercase();
                if line.is_empty() {
                    break;
                }
                if let Some(value) = line.strip_prefix("content-length:") {
                    length = value.trim().parse().unwrap();
                }
            }
            reader.read_exact(&mut vec![0; length]).unwrap();
            let mut state = current.lock().unwrap();
            let answer = if request.contains("/clusters") {
                Some(serde_json::json!({
                    "id": format!("cls_{:032x}", 1), "orgId": "org", "name": "shop",
                    "state": "active", "queues": ["default"], "version": 1, "createdAt": TIME,
                    "updatedAt": TIME,
                }))
            } else if request.contains("/execution/policy ") {
                Some(serde_json::json!({
                    "orgId": "org", "maxActiveRuns": 9, "maxActiveRunsPerProject": 9,
                    "maxActiveRunsPerPrincipal": 9, "version": 1, "updatedAt": TIME,
                }))
            } else if request.contains("/runs/run/cancel ") {
                *state = "cancelled";
                Some(run_in("cancelled"))
            } else if request.starts_with("POST") && request.contains("/execution/runs ") {
                *state = "admitted";
                Some(run_in("admitted"))
            } else if request.contains("/runs/run/admission ") {
                machine.clone()
            } else if request.contains("/runs/run ") {
                Some(run_in(*state))
            } else {
                None
            };
            let (status, body) = match answer {
                Some(answer) => ("200 OK", answer.to_string()),
                None => (
                    "409 Conflict",
                    serde_json::json!({"error": {
                        "code": "execution.run_not_allocated",
                        "message": "Run has not received an allocation", "requestId": "request",
                    }})
                    .to_string(),
                ),
            };
            let _ = write!(
                stream,
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
        }
    });
    (address, state)
}

fn send_a_run(server: &str, root: &std::path::Path) -> std::process::Child {
    std::fs::write(
        root.join("runmat.toml"),
        "[package]\nname = \"wait\"\n\n[sources]\nroots = [\".\"]\n",
    )
    .unwrap();
    std::fs::write(root.join("hello.m"), "disp(1)\n").unwrap();
    Command::new(env!("CARGO_BIN_EXE_runmat"))
        .args(["run", "hello.m", "--cluster", "shop"])
        .current_dir(root)
        .env("RUNMAT_CLI_CONFIG_DIR", root.join("config"))
        .env("RUNMAT_PACKAGE_CACHE_DIR", root.join("package-cache"))
        .env("RUNMAT_SERVER_URL", server)
        .env("RUNMAT_API_KEY", "token")
        .env("RUNMAT_PROJECT_ID", PROJECT)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap()
}

#[test]
fn a_command_that_refuses_the_machine_ends_the_run() {
    let (server, state) = serve(Some(unsigned_machine()));
    let directory = tempfile::tempdir().unwrap();
    let output = send_a_run(&server, directory.path())
        .wait_with_output()
        .unwrap();
    let text = String::from_utf8(output.stderr).unwrap();
    assert_eq!(output.status.code(), Some(1), "{text}");
    assert!(!text.contains("Waiting"), "{text}");
    assert!(!text.contains("cancelled"), "{text}");
    assert_eq!(*state.lock().unwrap(), "cancelled", "{text}");
}

#[test]
fn a_command_without_a_machine_waits_until_ctrl_c_ends_the_run() {
    let (server, state) = serve(None);
    let directory = tempfile::tempdir().unwrap();
    let mut command = send_a_run(&server, directory.path());
    let mut errors = BufReader::new(command.stderr.take().unwrap()).lines();
    let mut printed = Vec::new();
    while !printed
        .iter()
        .any(|line: &String| line.contains("Waiting for a free machine."))
    {
        match errors.next() {
            Some(line) => printed.push(line.unwrap()),
            None => panic!("the command ended: {printed:?}"),
        }
    }
    assert_eq!(*state.lock().unwrap(), "admitted");
    let interrupted = Instant::now();
    assert_eq!(unsafe { libc::kill(command.id() as i32, libc::SIGINT) }, 0);
    let rest = errors.map(Result::unwrap).collect::<Vec<_>>().join("\n");
    assert_eq!(command.wait().unwrap().code(), Some(1), "{rest}");
    assert!(interrupted.elapsed() < Duration::from_secs(5));
    assert!(rest.contains("The run was cancelled."), "{rest}");
    assert_eq!(*state.lock().unwrap(), "cancelled");
}
