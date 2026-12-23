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
mod tests;
