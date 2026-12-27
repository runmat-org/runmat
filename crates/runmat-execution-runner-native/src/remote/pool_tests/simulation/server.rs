//! A stand-in for the server that gives simulation permits.
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

pub(in crate::remote) const CREDENTIAL: &str = "credential-of-the-driver-only";

#[derive(Clone, Debug)]
pub(in crate::remote) struct Request {
    /// `leases` for a new permit, else `usage` or `settle`.
    pub(in crate::remote) action: String,
    pub(in crate::remote) authenticated: bool,
    pub(in crate::remote) body: Value,
}

pub(in crate::remote) struct PermitServer {
    pub(in crate::remote) url: String,
    requests: Arc<Mutex<Vec<Request>>>,
}

impl PermitServer {
    /// `refusal` is the status and body for every new permit, if it isn't given.
    pub(in crate::remote) async fn start(refusal: Option<(&'static str, Value)>) -> Self {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&requests);
        tokio::spawn(async move {
            loop {
                let (socket, _) = listener.accept().await.unwrap();
                tokio::spawn(answer(socket, Arc::clone(&seen), refusal.clone()));
            }
        });
        Self { url, requests }
    }

    pub(in crate::remote) fn requests(&self) -> Vec<Request> {
        self.requests.lock().unwrap().clone()
    }

    pub(in crate::remote) fn actions(&self) -> Vec<String> {
        self.requests().into_iter().map(|one| one.action).collect()
    }

    /// The outcomes of the permits given back, once there are `count` of them.
    pub(in crate::remote) async fn outcomes(&self, count: usize) -> Vec<String> {
        let given_back = || {
            self.requests()
                .iter()
                .filter(|one| one.action == "settle")
                .map(|one| one.body["outcome"].as_str().unwrap().to_owned())
                .collect::<Vec<_>>()
        };
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            while given_back().len() < count {
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("every permit is given back");
        given_back()
    }
}

async fn answer(
    mut socket: tokio::net::TcpStream,
    seen: Arc<Mutex<Vec<Request>>>,
    refusal: Option<(&'static str, Value)>,
) {
    let mut bytes = Vec::new();
    let head = loop {
        if let Some(end) = bytes.windows(4).position(|part| part == b"\r\n\r\n") {
            break end + 4;
        }
        if socket.read_buf(&mut bytes).await.unwrap() == 0 {
            return;
        }
    };
    let headers = String::from_utf8(bytes[..head].to_vec()).unwrap();
    let length = headers
        .lines()
        .filter_map(|line| line.split_once(':'))
        .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
        .map_or(0, |(_, length)| length.trim().parse().unwrap());
    while bytes.len() < head + length {
        assert_ne!(socket.read_buf(&mut bytes).await.unwrap(), 0);
    }
    let body: Value = serde_json::from_slice(&bytes[head..head + length]).unwrap();
    let path = headers.split_whitespace().nth(1).unwrap();
    let action = path
        .split('?')
        .next()
        .and_then(|path| path.rsplit('/').next())
        .unwrap()
        .to_owned();
    seen.lock().unwrap().push(Request {
        action: action.clone(),
        authenticated: headers.contains(CREDENTIAL),
        body: body.clone(),
    });
    let (status, reply) = match (action.as_str(), refusal) {
        ("leases", Some(refusal)) => refusal,
        ("leases", None) => (
            "200 OK",
            json!({"leaseId": lease(), "state": "active", "grantedOps": "1000",
                "budgetOps": "1000", "expiresAt": "2099-01-01T00:00:00Z",
                "heartbeatSeconds": 30, "waived": false}),
        ),
        ("settle", _) => ("200 OK", receipt(&body)),
        _ => (
            "200 OK",
            json!({"state": "active", "grantedOps": "1000", "budgetOps": "1000",
                "totalOps": body["usedOps"]["solve"], "expiresAt": "2099-01-01T00:00:00Z"}),
        ),
    };
    let reply = reply.to_string();
    let _ = socket
        .write_all(
            format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nConnection: close\r\n\
                 Content-Length: {}\r\n\r\n{reply}",
                reply.len()
            )
            .as_bytes(),
        )
        .await;
}

fn lease() -> String {
    runmat_server_client::ids::SimulationLeaseId::from_uuid(uuid::Uuid::from_u128(2)).to_string()
}

fn receipt(body: &Value) -> Value {
    use runmat_server_client::ids::{SimulationReceiptId, SimulationRunId};
    let total = &body["usedOps"]["solve"];
    json!({
        "receiptId": SimulationReceiptId::from_uuid(uuid::Uuid::from_u128(3)),
        "leaseId": lease(),
        "orgId": crate::remote::test_ids::TEST_ORG_ID,
        "runId": SimulationRunId::from_uuid(uuid::Uuid::from_u128(4)),
        "attempt": 1, "measurementVersion": body["measurementVersion"],
        "kind": "solve", "client": "cluster", "outcome": body["outcome"],
        "usedOps": body["usedOps"], "otherDetail": null, "totalOps": total,
        "grantedOps": "1000", "budgetOps": "1000", "estimateOps": null, "chargedOps": total,
        "waived": false, "settledAt": "2099-01-01T00:00:00Z"
    })
}
