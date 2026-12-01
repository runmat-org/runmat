//! The secret store of a cluster run. A run reads secrets from the account
//! vault of the person who submitted it, through the run-scoped driver route;
//! it never reads the runner machine's credential store (frozen-environment
//! sessions install none).
//!
//! The driver holds the only server credential. A remote worker attempt
//! relays each request to the driver over its authenticated attempt route
//! ([`RelayedSecretVault`]); the driver answers through the same driver route
//! and fencing token, so the reply is the run owner's vault and the worker
//! never receives a token or the store.

use std::sync::{Arc, Mutex};

use futures::channel::oneshot;
use runmat_execution::CancellationToken;
use runmat_execution_transport_native::control::DriverAuthority;
use runmat_runtime::context::secret_vault_wire::{
    parse_reply, parse_request, reply_json, request_json,
};
use runmat_runtime::context::{
    RuntimeSecretVault, RuntimeServiceFuture, SecretVaultError, SecretVaultRelay, SecretVaultReply,
    SecretVaultRequest,
};

use crate::protocol::SecretWire;

#[derive(Clone)]
pub(crate) enum RunSecretVault {
    /// The cluster driver reads the owner's vault through the driver route.
    Driver {
        request_url: String,
        credential: String,
    },
    /// A remote worker attempt asks its driver.
    Relayed(RelayedSecretVault),
}

impl RunSecretVault {
    pub(crate) fn for_driver(authority: &DriverAuthority) -> Result<Self, String> {
        let request_url = runmat_server_client::secret_vault::driver_request_url(
            &authority.server_url,
            &authority.driver_lease_id,
            authority.fencing_token,
        )
        .map_err(|error| format!("secret vault route: {error}"))?;
        Ok(Self::Driver {
            request_url,
            credential: authority.credential.clone(),
        })
    }

    pub(crate) fn install(&self, session: &mut runmat_core::RunMatSession) -> Result<(), String> {
        match self {
            Self::Driver {
                request_url,
                credential,
            } => session
                .install_server_secret_vault(
                    request_url,
                    runmat_runtime::context::ServerSecretVaultAuthority::Driver(
                        zeroize::Zeroizing::new(credential.clone()),
                    ),
                )
                .map_err(|error| format!("failed to install the run's secret vault: {error}")),
            Self::Relayed(vault) => {
                session.install_secret_vault(std::rc::Rc::new(vault.clone()));
                Ok(())
            }
        }
    }
}

impl RunSecretVault {
    /// A thread-safe handle to the owner's vault through the driver route,
    /// for answering a worker's relayed requests. Must be called on the
    /// driver's runtime.
    pub(crate) fn driver_relay(&self) -> Option<Arc<dyn SecretVaultRelay>> {
        let Self::Driver {
            request_url,
            credential,
        } = self
        else {
            return None;
        };
        let vault = runmat_runtime::context::ServerAccountSecretVault::new(
            tokio::runtime::Handle::try_current().ok()?,
            request_url,
            runmat_runtime::context::ServerSecretVaultAuthority::Driver(zeroize::Zeroizing::new(
                credential.clone(),
            )),
        )
        .ok()?;
        Some(Arc::new(vault))
    }
}

/// The relay that answers a local worker process's secret requests: the
/// submitting session's store when another thread can reach it.
pub(crate) fn capture_relay() -> Option<Arc<dyn SecretVaultRelay>> {
    runmat_runtime::context::legacy::active().and_then(|runtime| {
        runtime
            .service_ports()
            .secret_vault()
            .and_then(|vault| vault.relay())
    })
}

/// Answer one wire request from `relay` on the calling (blocking) thread. A
/// run without a store answers `Unavailable`; the request and reply never
/// enter a log.
pub(crate) fn answer(
    relay: Option<&Arc<dyn SecretVaultRelay>>,
    request: &SecretWire,
) -> SecretWire {
    let reply = match relay {
        Some(relay) => parse_request(&request.0).and_then(|request| relay.request(request)),
        None => Err(SecretVaultError::Unavailable),
    };
    SecretWire(reply_json(&reply))
}

/// The store of one remote worker attempt. Requests leave through `outgoing`
/// (the worker server sends them to the driver) and the driver's reply returns
/// through [`RelayedSecretVault::complete`]. Dropping the last handle at
/// attempt end fails a request still waiting.
#[derive(Clone)]
pub(crate) struct RelayedSecretVault {
    shared: Arc<RelayedShared>,
}

struct RelayedShared {
    outgoing: tokio::sync::mpsc::Sender<SecretWire>,
    pending: Mutex<Option<oneshot::Sender<SecretWire>>>,
    /// Blocking relay callers (local worker processes under this attempt)
    /// take turns: the driver route carries one request at a time.
    relay_turn: Mutex<()>,
}

impl RelayedSecretVault {
    pub(crate) fn new() -> (Self, tokio::sync::mpsc::Receiver<SecretWire>) {
        let (outgoing, receiver) = tokio::sync::mpsc::channel(1);
        (
            Self {
                shared: Arc::new(RelayedShared {
                    outgoing,
                    pending: Mutex::new(None),
                    relay_turn: Mutex::new(()),
                }),
            },
            receiver,
        )
    }

    /// Hand the driver's reply to the waiting request.
    pub(crate) fn complete(&self, reply: SecretWire) -> Result<(), &'static str> {
        let waiting = self
            .shared
            .pending
            .lock()
            .map_err(|_| "secret reply lock poisoned")?
            .take()
            .ok_or("secret reply has no live worker request")?;
        waiting
            .send(reply)
            .map_err(|_| "the secret request stopped before its reply")
    }

    /// Fail the waiting request, if any, with a store failure.
    pub(crate) fn fail(&self, detail: &str) {
        let waiting = self.shared.pending.lock().ok().and_then(|mut p| p.take());
        if let Some(waiting) = waiting {
            let _ = waiting.send(SecretWire(reply_json(&Err(SecretVaultError::HostFailure(
                detail.to_owned(),
            )))));
        }
    }
}

impl RuntimeSecretVault for RelayedSecretVault {
    fn request(
        &self,
        request: SecretVaultRequest,
        cancellation: CancellationToken,
    ) -> RuntimeServiceFuture<Result<SecretVaultReply, SecretVaultError>> {
        let shared = Arc::clone(&self.shared);
        Box::pin(async move {
            if cancellation.is_cancelled() {
                return Err(transport("the request was cancelled"));
            }
            let wire = SecretWire(request_json(&request));
            let (sender, receiver) = oneshot::channel();
            {
                let mut pending = shared
                    .pending
                    .lock()
                    .map_err(|_| transport("the relay is unavailable"))?;
                if pending.is_some() {
                    return Err(transport("another secret request is pending"));
                }
                *pending = Some(sender);
            }
            if shared.outgoing.try_send(wire).is_err() {
                shared.pending.lock().ok().and_then(|mut p| p.take());
                return Err(transport("the driver route is unavailable"));
            }
            let reply = receiver
                .await
                .map_err(|_| transport("the driver route stopped"))?;
            parse_reply(&request, &reply.0)
        })
    }

    fn relay(&self) -> Option<Arc<dyn SecretVaultRelay>> {
        Some(Arc::new(self.clone()))
    }
}

/// Local worker processes started under a remote attempt (a Graph attempt's
/// isolated child, or a parfor pool inside it) reach the run owner's vault
/// through the same driver route. Callers run this on a blocking thread.
impl SecretVaultRelay for RelayedSecretVault {
    fn request(&self, request: SecretVaultRequest) -> Result<SecretVaultReply, SecretVaultError> {
        let _turn = self
            .shared
            .relay_turn
            .lock()
            .map_err(|_| transport("the relay is unavailable"))?;
        futures::executor::block_on(RuntimeSecretVault::request(
            self,
            request,
            CancellationToken::default(),
        ))
    }
}

fn transport(detail: &str) -> SecretVaultError {
    SecretVaultError::HostFailure(format!("worker secret relay: {detail}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn driver_runs_use_the_driver_secret_route() {
        let authority = DriverAuthority {
            server_url: "https://api.example.test".into(),
            run_id: "run".into(),
            org_id: crate::remote::test_ids::test_org_id(),
            project_id: "project".into(),
            allocation_lease_id: "allocation".into(),
            driver_lease_id: crate::remote::test_ids::test_driver_lease_id(3),
            fencing_token: 3,
            credential: "driver-credential".into(),
        };
        let vault = RunSecretVault::for_driver(&authority).unwrap();
        let RunSecretVault::Driver { request_url, .. } = &vault else {
            panic!("driver vault");
        };
        assert_eq!(
            request_url,
            "https://api.example.test/v1/execution/drivers/drv_00000000000000000000000000000003/secret-vault/requests?fencingToken=3"
        );
        let mut session =
            runmat_core::RunMatSession::with_frozen_environment(false, false, Vec::new()).unwrap();
        vault.install(&mut session).unwrap();
    }

    fn wire(request: &SecretVaultRequest) -> SecretWire {
        SecretWire(request_json(request))
    }

    fn read_request(name: &str) -> SecretVaultRequest {
        SecretVaultRequest::Read(runmat_runtime::context::SecretName::parse(name).unwrap())
    }

    #[test]
    fn answer_serves_the_relay_and_reports_a_missing_store() {
        let store = runmat_runtime::context::MemorySecretVault::new();
        let relay: Arc<dyn SecretVaultRelay> = store.relay().expect("memory store relays");
        let name = runmat_runtime::context::SecretName::parse("Team/Api").unwrap();
        relay
            .request(SecretVaultRequest::Write {
                name,
                value: runmat_runtime::context::SecretValue::new("value-1".into()).unwrap(),
                overwrite: false,
            })
            .unwrap();
        let request = read_request("Team/Api");
        let reply = answer(Some(&relay), &wire(&request));
        match parse_reply(&request, &reply.0).unwrap() {
            SecretVaultReply::Value(value) => assert_eq!(value.expose(), "value-1"),
            other => panic!("{other:?}"),
        }
        let missing = answer(Some(&relay), &wire(&read_request("Team/Absent")));
        assert!(matches!(
            parse_reply(&read_request("Team/Absent"), &missing.0),
            Err(SecretVaultError::NotFound)
        ));
        let none = answer(None, &wire(&request));
        assert!(matches!(
            parse_reply(&request, &none.0),
            Err(SecretVaultError::Unavailable)
        ));
        let malformed = answer(
            Some(&relay),
            &SecretWire(serde_json::json!({"op": "bogus"})),
        );
        assert!(parse_reply(&request, &malformed.0).is_err());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn relayed_vault_sends_one_request_and_returns_the_driver_reply() {
        let (vault, mut outgoing) = RelayedSecretVault::new();
        let driver = vault.clone();
        let source = runmat_runtime::context::MemorySecretVault::new();
        source
            .relay()
            .unwrap()
            .request(SecretVaultRequest::Write {
                name: runmat_runtime::context::SecretName::parse("Team/Api").unwrap(),
                value: runmat_runtime::context::SecretValue::new("value-2".into()).unwrap(),
                overwrite: false,
            })
            .unwrap();
        let relay = source.relay();
        let served = tokio::spawn(async move {
            let request = outgoing.recv().await.expect("worker request");
            let reply = answer(relay.as_ref(), &request);
            driver.complete(reply).expect("one live request");
            assert!(driver.complete(SecretWire(serde_json::json!({}))).is_err());
        });
        let token = runmat_execution::cancellation::CancellationSource::new().token();
        let reply = RuntimeSecretVault::request(&vault, read_request("Team/Api"), token.clone())
            .await
            .unwrap();
        match reply {
            SecretVaultReply::Value(value) => assert_eq!(value.expose(), "value-2"),
            other => panic!("{other:?}"),
        }
        served.await.unwrap();
        // The attempt ending fails a request nobody answers.
        let (vault, outgoing) = RelayedSecretVault::new();
        drop(outgoing);
        let stopped = RuntimeSecretVault::request(&vault, read_request("Team/Api"), token).await;
        assert!(matches!(stopped, Err(SecretVaultError::HostFailure(_))));
    }

    /// A worker process under a remote attempt (the Graph child, or a pool
    /// inside it) asks through the attempt's blocking relay; the request goes
    /// to the driver route and the driver's answer comes back.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn attempt_vault_relays_blocking_worker_requests_to_the_driver() {
        let (vault, mut outgoing) = RelayedSecretVault::new();
        let driver = vault.clone();
        let source = runmat_runtime::context::MemorySecretVault::new();
        source
            .relay()
            .unwrap()
            .request(SecretVaultRequest::Write {
                name: runmat_runtime::context::SecretName::parse("Team/Api").unwrap(),
                value: runmat_runtime::context::SecretValue::new("value-3".into()).unwrap(),
                overwrite: false,
            })
            .unwrap();
        let relay = source.relay();
        let served = tokio::spawn(async move {
            for _ in 0..2 {
                let request = outgoing.recv().await.expect("worker request");
                driver
                    .complete(answer(relay.as_ref(), &request))
                    .expect("one live request");
            }
        });
        let blocking = RuntimeSecretVault::relay(&vault).expect("attempt vault relays");
        let replies = tokio::task::spawn_blocking(move || {
            (
                blocking.request(read_request("Team/Api")),
                blocking.request(SecretVaultRequest::Exists(
                    runmat_runtime::context::SecretName::parse("Team/Absent").unwrap(),
                )),
            )
        })
        .await
        .unwrap();
        match replies.0 {
            Ok(SecretVaultReply::Value(value)) => assert_eq!(value.expose(), "value-3"),
            other => panic!("unexpected reply kind: {}", other.is_ok()),
        }
        assert!(matches!(replies.1, Ok(SecretVaultReply::Exists(false))));
        served.await.unwrap();
    }

    #[test]
    fn secret_wire_never_shows_a_value_in_debug_output() {
        let reply = SecretWire(serde_json::json!({"value": "debug-leak-canary"}));
        assert!(!format!("{reply:?}").contains("debug-leak-canary"));
        let command = crate::remote::RemoteWorkerCommand::CompleteSecret {
            attempt_id: runmat_execution::identity::AttemptId::derive(&[b"debug-attempt"]),
            reply: reply.clone(),
        };
        assert!(!format!("{command:?}").contains("debug-leak-canary"));
        let outcome = crate::remote::RemoteWorkerOutcome::SecretRequest {
            attempt_id: runmat_execution::identity::AttemptId::derive(&[b"debug-attempt"]),
            request: reply,
        };
        assert!(!format!("{outcome:?}").contains("debug-leak-canary"));
    }

    /// The driver answers a worker through the run-scoped driver route: the
    /// driver credential and fencing token authenticate it, and the request
    /// carries no worker credential.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn driver_relay_reaches_the_owner_vault_with_the_driver_credential() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let head = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut buffer = [0u8; 4096];
            loop {
                let read = socket.read(&mut buffer).await.unwrap();
                request.extend_from_slice(&buffer[..read]);
                let text = String::from_utf8_lossy(&request).into_owned();
                if let Some(end) = text.find("\r\n\r\n") {
                    let length = text[..end]
                        .lines()
                        .find_map(|line| {
                            line.to_ascii_lowercase()
                                .strip_prefix("content-length: ")
                                .map(|value| value.trim().parse::<usize>().unwrap())
                        })
                        .unwrap_or(0);
                    if request.len() >= end + 4 + length || read == 0 {
                        break;
                    }
                }
            }
            let body = r#"{"value":"owner-value"}"#;
            let reply = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(reply.as_bytes()).await.unwrap();
            socket.shutdown().await.ok();
            String::from_utf8_lossy(&request).into_owned()
        });
        let authority = DriverAuthority {
            server_url: format!("http://{address}"),
            run_id: "run".into(),
            org_id: crate::remote::test_ids::test_org_id(),
            project_id: "project".into(),
            allocation_lease_id: "allocation".into(),
            driver_lease_id: crate::remote::test_ids::test_driver_lease_id(3),
            fencing_token: 3,
            credential: "driver-credential".into(),
        };
        let relay = RunSecretVault::for_driver(&authority)
            .unwrap()
            .driver_relay()
            .expect("driver relay");
        let request = read_request("Team/Api");
        let reply = {
            let request = wire(&request);
            tokio::task::spawn_blocking(move || answer(Some(&relay), &request))
                .await
                .unwrap()
        };
        match parse_reply(&read_request("Team/Api"), &reply.0).unwrap() {
            SecretVaultReply::Value(value) => assert_eq!(value.expose(), "owner-value"),
            other => panic!("{other:?}"),
        }
        let seen = head.await.unwrap().to_ascii_lowercase();
        assert!(seen.starts_with("post /v1/execution/drivers/drv_00000000000000000000000000000003/secret-vault/requests?fencingtoken=3 "));
        assert!(seen.contains("x-runmat-driver-credential: driver-credential"));
        assert!(!seen.contains("authorization:"));
    }

    /// A worker's request names the secret; only the reply carries a value,
    /// and only when the store has one.
    #[test]
    fn worker_requests_carry_names_never_values() {
        let text = wire(&read_request("Team/Api")).0.to_string();
        assert!(text.contains("Team/Api"));
        assert!(!text.contains("value"));
    }
}
