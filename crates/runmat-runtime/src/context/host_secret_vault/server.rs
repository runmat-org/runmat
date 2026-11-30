//! Server vault: the getSecret family answered by the RunMat Server account
//! vault. Every request is one `POST` of the [`super::wire`] JSON to a request
//! route:
//!
//! - a person's session: `/v1/orgs/{org}/secret-vault/requests` with the
//!   person's bearer token;
//! - a cluster run: `/v1/execution/drivers/{lease}/secret-vault/requests` with
//!   the run-scoped driver credential. The server answers from the vault of the
//!   person who submitted the run, so the runner never holds a personal token.
//!
//! The credential is a sensitive header (never printed by the HTTP client).
//! Values travel only in request and reply bodies, and errors name the status
//! and server code, never a value.

use super::wire;
use super::*;
use std::sync::Arc;
use zeroize::Zeroizing;

/// The largest reply body read: a full listing of names and metadata.
const MAX_REPLY_BYTES: usize = 16 * 1024 * 1024;

/// Who the server vault request speaks for.
pub enum ServerSecretVaultAuthority {
    /// A signed-in person: `Authorization: Bearer <token>`.
    Person(Zeroizing<String>),
    /// A cluster run's driver: `X-RunMat-Driver-Credential: <credential>`.
    Driver(Zeroizing<String>),
}

#[derive(Clone)]
pub struct ServerAccountSecretVault {
    driver: tokio::runtime::Handle,
    client: Arc<reqwest::Client>,
    url: url::Url,
}

impl ServerAccountSecretVault {
    /// `request_url` is the full request route, including any query (the
    /// driver route carries `fencingToken`). Plain `http` is accepted only for
    /// loopback hosts.
    pub fn new(
        driver: tokio::runtime::Handle,
        request_url: &str,
        authority: ServerSecretVaultAuthority,
    ) -> Result<Self, SecretVaultError> {
        let url = url::Url::parse(request_url)
            .map_err(|_| SecretVaultError::HostFailure("invalid RunMat Server URL".into()))?;
        let loopback = matches!(
            url.host(),
            Some(url::Host::Ipv4(address)) if address.is_loopback()
        ) || matches!(url.host(), Some(url::Host::Ipv6(address)) if address.is_loopback())
            || url.host_str() == Some("localhost");
        if !(url.scheme() == "https" || (url.scheme() == "http" && loopback)) {
            return Err(SecretVaultError::HostFailure(
                "the RunMat Server URL must use https".into(),
            ));
        }
        let (name, value) = match &authority {
            ServerSecretVaultAuthority::Person(token) => (
                reqwest::header::AUTHORIZATION,
                Zeroizing::new(format!("Bearer {}", token.as_str())),
            ),
            ServerSecretVaultAuthority::Driver(credential) => (
                reqwest::header::HeaderName::from_static("x-runmat-driver-credential"),
                credential.clone(),
            ),
        };
        let mut value = reqwest::header::HeaderValue::from_str(&value).map_err(|_| {
            SecretVaultError::HostFailure("invalid RunMat Server credential".into())
        })?;
        value.set_sensitive(true);
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert(name, value);
        let client = reqwest::Client::builder()
            .default_headers(headers)
            .redirect(reqwest::redirect::Policy::none())
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .map_err(|_| SecretVaultError::HostFailure("HTTP client unavailable".into()))?;
        Ok(Self {
            driver,
            client: Arc::new(client),
            url,
        })
    }
}

async fn send(
    client: Arc<reqwest::Client>,
    url: url::Url,
    request: SecretVaultRequest,
) -> Result<SecretVaultReply, SecretVaultError> {
    let unreachable = |_| SecretVaultError::HostFailure("the RunMat Server is unreachable".into());
    let body = Zeroizing::new(
        serde_json::to_vec(&wire::request_json(&request))
            .map_err(|_| SecretVaultError::HostFailure("could not encode the request".into()))?,
    );
    let mut response = client
        .post(url)
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(body.to_vec())
        .send()
        .await
        .map_err(unreachable)?;
    let status = response.status();
    let mut bytes = Zeroizing::new(Vec::new());
    while let Some(chunk) = response.chunk().await.map_err(unreachable)? {
        if bytes.len().saturating_add(chunk.len()) > MAX_REPLY_BYTES {
            return Err(SecretVaultError::InvalidResponse);
        }
        bytes.extend_from_slice(&chunk);
    }
    if !status.is_success() {
        return Err(wire::server_refusal(
            status.as_u16(),
            wire::server_error_code(&bytes).as_deref(),
        ));
    }
    let reply: serde_json::Value = if bytes.is_empty() {
        serde_json::json!({})
    } else {
        serde_json::from_slice(&bytes).map_err(|_| SecretVaultError::InvalidResponse)?
    };
    wire::parse_reply(&request, &reply)
}

struct AbortOnDrop<T>(tokio::task::JoinHandle<T>);

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

impl RuntimeSecretVault for ServerAccountSecretVault {
    fn request(
        &self,
        request: SecretVaultRequest,
        cancellation: CancellationToken,
    ) -> RuntimeServiceFuture<Result<SecretVaultReply, SecretVaultError>> {
        let driver = self.driver.clone();
        let client = Arc::clone(&self.client);
        let url = self.url.clone();
        Box::pin(async move {
            if cancellation.is_cancelled() {
                return Err(SecretVaultError::HostFailure(
                    "the request was cancelled".into(),
                ));
            }
            // Dropping the carrier (cancellation) aborts the request.
            let mut task = AbortOnDrop(crate::execution::native_task::spawn(
                &driver,
                send(client, url, request),
                None,
            ));
            (&mut task.0).await.map_err(|_| {
                SecretVaultError::HostFailure("the RunMat Server request stopped".into())
            })?
        })
    }

    fn relay(&self) -> Option<Arc<dyn SecretVaultRelay>> {
        Some(Arc::new(self.clone()))
    }
}

impl SecretVaultRelay for ServerAccountSecretVault {
    fn request(&self, request: SecretVaultRequest) -> Result<SecretVaultReply, SecretVaultError> {
        // The request runs on the session's host driver; this thread only waits.
        let task = self
            .driver
            .spawn(send(Arc::clone(&self.client), self.url.clone(), request));
        futures::executor::block_on(task).map_err(|_| {
            SecretVaultError::HostFailure("the RunMat Server request stopped".into())
        })?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::RuntimeServicePorts;
    use std::rc::Rc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// Serve canned replies keyed by request op and record each request head.
    async fn serve(
        listener: tokio::net::TcpListener,
        replies: Vec<(&'static str, &'static str)>,
        seen: Arc<std::sync::Mutex<Vec<String>>>,
    ) {
        for (status, body) in replies {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut buffer = [0u8; 4096];
            loop {
                let read = socket.read(&mut buffer).await.unwrap();
                request.extend_from_slice(&buffer[..read]);
                let text = String::from_utf8_lossy(&request);
                if let Some(end) = text.find("\r\n\r\n") {
                    let length = text[..end]
                        .lines()
                        .find_map(|line| {
                            line.to_ascii_lowercase()
                                .strip_prefix("content-length: ")
                                .map(|value| value.trim().parse::<usize>().unwrap())
                        })
                        .unwrap_or(0);
                    if request.len() >= end + 4 + length {
                        break;
                    }
                }
                if read == 0 {
                    break;
                }
            }
            seen.lock()
                .unwrap()
                .push(String::from_utf8_lossy(&request).into_owned());
            let reply = format!(
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(reply.as_bytes()).await.unwrap();
            socket.shutdown().await.ok();
        }
    }

    #[test]
    fn server_vault_forwards_requests_and_maps_refusals() {
        let driver = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let listener = driver
            .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
            .unwrap();
        let address = listener.local_addr().unwrap();
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        driver.spawn(serve(
            listener,
            vec![
                ("200 OK", r#"{"value":"server-secret"}"#),
                (
                    "404 Not Found",
                    r#"{"error":{"code":"secret_vault.not_found","message":"no such secret"}}"#,
                ),
                (
                    "503 Service Unavailable",
                    r#"{"error":{"code":"secret_vault.disabled","message":"off"}}"#,
                ),
                ("200 OK", "{}"),
            ],
            Arc::clone(&seen),
        ));
        let vault = ServerAccountSecretVault::new(
            driver.handle().clone(),
            &format!("http://{address}/v1/execution/drivers/lease-1/secret-vault/requests?fencingToken=7"),
            ServerSecretVaultAuthority::Driver(Zeroizing::new("driver-credential".into())),
        )
        .unwrap();
        let runtime = crate::context::RuntimeContext::new(Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ))
        .with_service_ports(RuntimeServicePorts::default().with_secret_vault(Rc::new(vault)));
        let send = |request| {
            futures::executor::block_on(runtime.secret_vault_request(
                "getSecret",
                Some("ApiKey"),
                request,
            ))
        };
        let name = SecretName::parse("ApiKey").unwrap();
        match send(SecretVaultRequest::Read(name.clone())).unwrap() {
            SecretVaultReply::Value(value) => assert_eq!(value.expose(), "server-secret"),
            other => panic!("{other:?}"),
        }
        let missing = send(SecretVaultRequest::Read(name.clone())).unwrap_err();
        assert_eq!(missing.identifier(), Some("RunMat:getSecret:NotFound"));
        assert!(missing.message().contains("'ApiKey' does not exist"));
        let disabled = send(SecretVaultRequest::Exists(name.clone())).unwrap_err();
        assert_eq!(disabled.identifier(), Some("RunMat:getSecret:Unavailable"));
        let written = send(SecretVaultRequest::Write {
            name,
            value: SecretValue::new("new-value".into()).unwrap(),
            overwrite: true,
        });
        assert!(matches!(written, Ok(SecretVaultReply::Done)));
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 4);
        for request in seen.iter() {
            assert!(request.starts_with(
                "POST /v1/execution/drivers/lease-1/secret-vault/requests?fencingToken=7 "
            ));
            assert!(request
                .to_ascii_lowercase()
                .contains("x-runmat-driver-credential: driver-credential"));
        }
        assert!(seen[0].contains(r#""op":"read""#) && seen[0].contains(r#""name":"ApiKey""#));
        assert!(seen[3].contains(r#""value":"new-value""#));
    }

    #[test]
    fn server_vault_requires_https_off_loopback() {
        let driver = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let refused = ServerAccountSecretVault::new(
            driver.handle().clone(),
            "http://api.example.test/v1/orgs/o/secret-vault/requests",
            ServerSecretVaultAuthority::Person(Zeroizing::new("token".into())),
        );
        assert!(matches!(refused, Err(SecretVaultError::HostFailure(_))));
        assert!(ServerAccountSecretVault::new(
            driver.handle().clone(),
            "https://api.example.test/v1/orgs/o/secret-vault/requests",
            ServerSecretVaultAuthority::Person(Zeroizing::new("token".into())),
        )
        .is_ok());
    }
}
