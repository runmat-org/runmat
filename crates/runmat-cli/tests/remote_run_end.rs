//! What the command that waits for a cluster run says when the run ends without a result.

use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::process::Command;

use runmat_execution::Digest;
use runmat_execution_artifact::encryption::{
    encode_encrypted_run_object, EncryptionContext, EncryptionPurpose, RunKeyMaterial,
    RunObjectEncryption,
};

const PROJECT: &str = "018f0000-0000-7000-8000-000000000001";

/// The text that the program of the run stored under the id `diagnostic`.
const OWN_ERROR: &str = "The program's own error.";

fn sealed_error() -> Vec<u8> {
    // The bytes of the key in the saved run below.
    let key = std::array::from_fn(|index| [0x10, 0x41, 0x04][index % 3]);
    let context = EncryptionContext {
        schema_version: 1,
        run_identity: "run".into(),
        purpose: EncryptionPurpose::DetailedEvent,
        object_digest: Digest::sha256(OWN_ERROR),
        task_identity: None,
        attempt_identity: None,
        chunk_index: 0,
        total_length: OWN_ERROR.len() as u64,
        key_epoch: 1,
    };
    let key = RunKeyMaterial::from_entropy(key).unwrap();
    let object = RunObjectEncryption
        .seal_with_entropy(&key, [7; 32], context, OWN_ERROR.as_bytes())
        .unwrap();
    encode_encrypted_run_object(&object).unwrap()
}

/// The answers of a server on the way to the text that is stored under the id `diagnostic`.
fn stored_error(request: &str, address: &str) -> Option<Vec<u8>> {
    let sealed = sealed_error();
    let time = "2020-01-01T00:00:00Z";
    let answer = if request.contains("/artifacts/diagnostic ") {
        serde_json::json!({
            "id": "diagnostic", "externalObjectId": "object", "orgId": "org",
            "projectId": PROJECT, "kind": "diagnostic",
            "ciphertextDigest": format!("sha256:{}", hex::encode(Digest::sha256(&sealed).bytes())),
            "ciphertextSizeBytes": sealed.len(), "mediaType": "application/octet-stream",
            "encryptionSuite": "suite", "state": "available", "retainUntil": time,
            "legalHold": false, "version": 1, "createdAt": time, "updatedAt": time,
        })
    } else if request.contains("/artifacts/diagnostic/grants ") {
        serde_json::json!({
            "id": "grant", "artifactId": "diagnostic", "subjectKind": "person",
            "subjectId": "person", "permission": "download", "maximumBytes": sealed.len(),
            "expiresAt": time,
        })
    } else if request.contains("/artifact-grants/grant/transfers ") {
        serde_json::json!({
            "transferId": "transfer", "artifactId": "diagnostic", "method": "GET",
            "url": format!("{address}/object"), "headers": {}, "expiresAt": time,
        })
    } else if request.contains("/transfers/transfer/complete ") {
        serde_json::json!({
            "id": "transfer", "artifactId": "diagnostic", "state": "complete",
            "bytesTransferred": sealed.len(), "expiresAt": time, "updatedAt": time,
        })
    } else if request.contains(" /object ") {
        return Some(sealed);
    } else {
        return None;
    };
    Some(answer.to_string().into_bytes())
}

/// A server that knows one run and the error text that its program stored.
fn serve(end: serde_json::Value) -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let resources = serde_json::json!({
        "accelerators": [], "cpuMillicores": 1000, "maximumWallMillis": 3_600_000,
        "memoryBytes": 1, "scratchBytes": 1,
    });
    let mut run = serde_json::json!({
        "id": "run", "orgId": "org", "projectId": PROJECT, "submittedBy": "person",
        "clusterId": "cluster", "queue": "default", "projectRevision": "revision",
        "bundleCiphertextSizeClass": "small", "compatibilityFingerprints": {},
        "resources": resources, "workerCount": 0, "workerResources": resources,
        "billingState": "none", "reservedCoreMicroHours": 0, "state": "failed",
        "version": 1, "createdAt": "2020-01-01T00:00:00Z", "updatedAt": "2020-01-01T00:00:00Z",
    });
    run.as_object_mut()
        .unwrap()
        .extend(end.as_object().unwrap().clone());
    let server = address.clone();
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
            let body = if request.contains("/runs/run ") {
                Some(run.to_string().into_bytes())
            } else {
                stored_error(&request, &server)
            };
            let status = if body.is_some() {
                "200 OK"
            } else {
                "404 Not Found"
            };
            let body = body.unwrap_or_default();
            write!(
                stream,
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                body.len()
            )
            .unwrap();
            stream.write_all(&body).unwrap();
        }
    });
    address
}

/// The exit code and the error output of `runmat job attach`.
fn attach(end: serde_json::Value) -> (Option<i32>, String) {
    let server = serve(end);
    let directory = tempfile::tempdir().unwrap();
    let runs = directory.path().join("execution-runs");
    std::fs::create_dir(&runs).unwrap();
    let saved = serde_json::json!({
        "schemaVersion": 2, "runId": "run", "serverUrl": server, "projectId": PROJECT,
        "endpointFingerprint": "endpoint", "runKey": "E".repeat(43),
        "outputIntent": {"kind": "generic"}, "console": null, "consoleBudget": null,
    });
    std::fs::write(runs.join("run.json"), saved.to_string()).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_runmat"))
        .args(["job", "attach", "run"])
        .env("RUNMAT_CLI_CONFIG_DIR", directory.path())
        .env("RUNMAT_SERVER_URL", server)
        .env("RUNMAT_API_KEY", "token")
        .env("RUNMAT_PROJECT_ID", PROJECT)
        .output()
        .unwrap();
    (
        output.status.code(),
        String::from_utf8(output.stderr).unwrap(),
    )
}

#[test]
fn the_command_prints_why_the_run_failed() {
    let sentence = "The run had to store data that is larger than the server accepts, so it was ended. Save or return less data.";
    for end in [
        serde_json::json!({"reasonCode": "data-too-large"}),
        serde_json::json!({"reasonCode": "data-too-large", "diagnosticArtifactId": "lost"}),
        serde_json::json!({"reasonCode": "other", "reasonMessage": sentence}),
    ] {
        let (code, text) = attach(end);
        assert_eq!(code, Some(1), "{text}");
        assert!(text.contains(sentence), "{text}");
        assert!(!text.contains("headers"), "{text}");
    }
}

#[test]
fn the_error_of_the_program_comes_before_the_reason_of_the_server() {
    let sentence = "The sentence of the server.";
    for code in ["program-ended", "other"] {
        let (code, text) = attach(serde_json::json!({
            "reasonCode": code, "reasonMessage": sentence, "diagnosticArtifactId": "diagnostic",
        }));
        assert_eq!(code, Some(1), "{text}");
        assert!(text.contains(OWN_ERROR), "{text}");
        assert!(!text.contains(sentence), "{text}");
    }
}

#[test]
fn the_end_of_the_cluster_time_comes_before_the_error_of_the_program() {
    let (code, text) = attach(serde_json::json!({
        "reasonCode": "cluster-time-over", "diagnosticArtifactId": "diagnostic",
    }));
    assert_eq!(code, Some(1), "{text}");
    let sentence = "The run reached the end of its cluster time of 60 min.";
    assert!(text.contains(sentence), "{text}");
    assert!(!text.contains(OWN_ERROR), "{text}");
}
