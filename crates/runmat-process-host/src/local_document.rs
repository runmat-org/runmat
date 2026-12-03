//! One isolated loopback origin for one already-admitted passive document.
//! This module never opens a filesystem path or accepts a resource resolver.
use bytes::Bytes;
use http_body_util::Full;
use hyper::{
    body::Incoming,
    header::{self, HeaderName, HeaderValue},
    server::conn::http1,
    service::service_fn,
    Method, Request, Response, StatusCode,
};
use hyper_util::rt::{TokioIo, TokioTimer};
use rand::{rngs::OsRng, RngCore};
use std::{
    borrow::Cow, collections::BTreeMap, convert::Infallible, fmt::Write, io, net::Ipv4Addr,
    sync::Arc, time::Duration,
};
use tokio::{
    net::TcpListener,
    task::{JoinHandle, JoinSet},
    time::{self, Instant},
};
use url::Url;

const MAX_DOCUMENT_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_PASSIVE_ASSETS: usize = 256;
const MAX_RESOURCES: usize = MAX_PASSIVE_ASSETS + 1;
const MAX_NAME_BYTES: usize = 1024;
const MAX_REQUEST_BYTES: usize = 8192;
const MAX_CONNECTIONS: usize = 8;
const MAX_LIFETIME: Duration = Duration::from_secs(15 * 60);
const CONNECTION_TIMEOUT: Duration = Duration::from_secs(5);
const RECHECK_INTERVAL: Duration = Duration::from_secs(1);

/// Relative UTF-8 name on the isolated origin, never an OS path.
pub fn is_resource_name(name: &str) -> bool {
    name.len() <= MAX_NAME_BYTES
        && !name.contains('\\')
        && !name.chars().any(char::is_control)
        && name.split('/').all(|part| !matches!(part, "" | "." | ".."))
}

struct Resource {
    mime: &'static str,
    body: Bytes,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PassiveAssetKind {
    Stylesheet,
    RasterImage,
}

pub fn passive_asset_kind(name: &str) -> Option<PassiveAssetKind> {
    passive_type(name).map(|mime| {
        if mime == CSS_MIME {
            PassiveAssetKind::Stylesheet
        } else {
            PassiveAssetKind::RasterImage
        }
    })
}

const HTML_MIME: &str = "text/html; charset=utf-8";
const CSS_MIME: &str = "text/css; charset=utf-8";

/// Exactly one primary HTML document and a finite map of passive resources.
/// The host constructs this only from a selected document lease.
pub struct LocalDocumentSnapshot {
    primary: String,
    resources: BTreeMap<String, Resource>,
}

impl LocalDocumentSnapshot {
    pub fn new(
        primary: &str,
        resources: impl IntoIterator<Item = (String, Bytes)>,
    ) -> io::Result<Self> {
        if !is_resource_name(primary)
            || primary.contains('/')
            || !primary.rsplit_once('.').is_some_and(|(_, extension)| {
                extension.eq_ignore_ascii_case("html") || extension.eq_ignore_ascii_case("htm")
            })
        {
            return Err(invalid("invalid local HTML document name"));
        }
        let mut files = BTreeMap::new();
        let mut remaining = MAX_DOCUMENT_BYTES;
        for (name, body) in resources {
            if !is_resource_name(&name) || files.len() >= MAX_RESOURCES || body.len() > remaining {
                return Err(invalid("invalid or oversized local HTML resource set"));
            }
            let mime = if name == primary {
                HTML_MIME
            } else {
                passive_type(&name).ok_or_else(|| invalid("unsupported passive HTML resource"))?
            };
            remaining -= body.len();
            if files.insert(name, Resource { mime, body }).is_some() {
                return Err(invalid("duplicate local HTML resource"));
            }
        }
        if !files.contains_key(primary) {
            return Err(invalid("local HTML resource set has no primary document"));
        }
        Ok(Self {
            primary: primary.to_owned(),
            resources: files,
        })
    }
}

fn passive_type(name: &str) -> Option<&'static str> {
    let extension = name.rsplit_once('.')?.1.to_ascii_lowercase();
    Some(match extension.as_str() {
        "css" => CSS_MIME,
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "avif" => "image/avif",
        "ico" => "image/x-icon",
        _ => return None,
    })
}

/// A host-owned socket and server task. Dropping this object also aborts its
/// connections. No process-wide registration or listener survives the lease.
pub struct LocalDocumentOrigin {
    address: Url,
    task: JoinHandle<()>,
}

impl LocalDocumentOrigin {
    pub async fn bind(
        snapshot: LocalDocumentSnapshot,
        query: Option<&str>,
        fragment: Option<&str>,
        is_current: impl Fn() -> bool + Send + Sync + 'static,
    ) -> io::Result<Self> {
        if !is_current() {
            return Err(unavailable());
        }
        if [query, fragment]
            .into_iter()
            .flatten()
            .any(|part| part.len() > MAX_NAME_BYTES)
        {
            return Err(invalid("local HTML address suffix is too large"));
        }
        let mut nonce = [0u8; 32];
        OsRng.try_fill_bytes(&mut nonce).map_err(io::Error::other)?;
        let token = nonce
            .iter()
            .fold(String::with_capacity(64), |mut token, byte| {
                write!(token, "{byte:02x}").expect("writing to String is infallible");
                token
            });
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await?;
        let host = listener.local_addr()?.to_string();
        let root = format!("http://{host}/{token}/");
        let mut address = Url::parse(&root).map_err(io::Error::other)?;
        address
            .path_segments_mut()
            .map_err(|_| invalid("cannot represent the selected HTML address"))?
            .pop_if_empty()
            .push(&snapshot.primary);
        address.set_query(query);
        address.set_fragment(fragment);
        if !is_current() {
            return Err(unavailable());
        }
        // Sandbox the primary (no scripts, forms or storage), and allow
        // passive subresources only from this document's opaque URL prefix.
        let csp = HeaderValue::from_str(&format!(
            "sandbox; default-src 'none'; base-uri 'none'; frame-ancestors 'none'; \
             form-action 'none'; style-src {root} 'unsafe-inline'; img-src {root}"
        ))
        .map_err(io::Error::other)?;
        let state = Arc::new(OriginState {
            host,
            token,
            csp,
            snapshot,
            expiry: Instant::now() + MAX_LIFETIME,
            is_current,
        });
        let task = tokio::spawn(serve(listener, state));
        Ok(Self { address, task })
    }

    /// Pass this exact address to the selected browser launcher. It includes
    /// an unguessable capability and must not be logged.
    pub fn address(&self) -> &Url {
        &self.address
    }

    /// The selected host can prune completed origins before reserving a slot.
    pub fn is_running(&self) -> bool {
        !self.task.is_finished()
    }
}

impl Drop for LocalDocumentOrigin {
    fn drop(&mut self) {
        self.task.abort();
    }
}

struct OriginState<F> {
    host: String,
    token: String,
    csp: HeaderValue,
    snapshot: LocalDocumentSnapshot,
    expiry: Instant,
    is_current: F,
}

impl<F: Fn() -> bool> OriginState<F> {
    fn current(&self) -> bool {
        Instant::now() < self.expiry && (self.is_current)()
    }

    fn respond(&self, request: Request<Incoming>) -> Response<Full<Bytes>> {
        let select_resource = || {
            // Do not parse an absolute request-target or use a forwarded
            // host. Reject DNS aliases and duplicate Host fields.
            let mut hosts = request.headers().get_all(header::HOST).iter();
            if request.uri().scheme().is_some()
                || request.uri().authority().is_some()
                || hosts.next()?.as_bytes() != self.host.as_bytes()
                || hosts.next().is_some()
                || (request.method() != Method::GET && request.method() != Method::HEAD)
                || !self.current()
            {
                return None;
            }
            let (token, name) = request.uri().path().strip_prefix('/')?.split_once('/')?;
            if !same_token(token.as_bytes(), self.token.as_bytes()) {
                return None;
            }
            let name = decode_name(name)?;
            let resource = self.snapshot.resources.get(&name)?;
            self.current().then_some(resource)
        };
        let Some(resource) = select_resource() else {
            // The primary policy contains the capability URL. A refusal
            // must not disclose it to an unauthenticated local request.
            return response(
                StatusCode::NOT_FOUND,
                self.csp_for_inert_resource(),
                None,
                false,
            );
        };
        let csp = if resource.mime == HTML_MIME {
            self.csp.clone()
        } else {
            self.csp_for_inert_resource()
        };
        response(
            StatusCode::OK,
            csp,
            Some(resource),
            request.method() == Method::HEAD,
        )
    }

    fn csp_for_inert_resource(&self) -> HeaderValue {
        HeaderValue::from_static("sandbox; default-src 'none'; frame-ancestors 'none'")
    }
}

/// Compare the capability without an early exit, so response timing does not
/// reveal how many leading characters of a guessed token were correct.
fn same_token(candidate: &[u8], token: &[u8]) -> bool {
    candidate.len() == token.len()
        && candidate
            .iter()
            .zip(token)
            .fold(0u8, |difference, (left, right)| difference | (left ^ right))
            == 0
}

fn decode_name(name: &str) -> Option<String> {
    // Decode one URL hierarchy component at a time. Reject encoded
    // separators instead of treating them as equivalent path hierarchy.
    if name.len() > 3 * MAX_NAME_BYTES {
        return None;
    }
    let mut derived = String::new();
    for encoded in name.split('/') {
        let decoded = decode_resource_url_segment(encoded)?;
        if !derived.is_empty() {
            derived.push('/');
        }
        derived.push_str(&decoded);
    }
    is_resource_name(&derived).then_some(derived)
}

/// Decode a URL hierarchy component once, with the same rules as the origin.
/// A separator or encoded dot segment cannot change the resource hierarchy.
pub fn decode_resource_url_segment(encoded: &str) -> Option<Cow<'_, str>> {
    let raw = encoded.as_bytes();
    let mut cursor = 0;
    while cursor < raw.len() {
        if raw[cursor] == b'%' {
            if !raw
                .get(cursor + 1..cursor + 3)
                .is_some_and(|pair| pair.iter().all(u8::is_ascii_hexdigit))
            {
                return None;
            }
            cursor += 3;
        } else {
            cursor += 1;
        }
    }
    let decoded = percent_encoding::percent_decode_str(encoded)
        .decode_utf8()
        .ok()?;
    (!decoded.contains('/') && is_resource_name(&decoded)).then_some(decoded)
}

fn response(
    status: StatusCode,
    csp: HeaderValue,
    resource: Option<&Resource>,
    head: bool,
) -> Response<Full<Bytes>> {
    let mut response = Response::builder()
        .status(status)
        .header(header::CACHE_CONTROL, "no-store")
        .header(header::CONTENT_SECURITY_POLICY, csp)
        .header(header::X_CONTENT_TYPE_OPTIONS, "nosniff")
        .header(header::REFERRER_POLICY, "no-referrer")
        .header(
            HeaderName::from_static("cross-origin-opener-policy"),
            "same-origin",
        );
    let body = match resource {
        Some(resource) => {
            response = response
                .header(header::CONTENT_TYPE, resource.mime)
                .header(header::CONTENT_LENGTH, resource.body.len());
            if head {
                Bytes::new()
            } else {
                resource.body.clone()
            }
        }
        None => Bytes::new(),
    };
    response
        .body(Full::new(body))
        .expect("static HTTP headers are valid")
}

async fn serve<F>(listener: TcpListener, state: Arc<OriginState<F>>)
where
    F: Fn() -> bool + Send + Sync + 'static,
{
    let mut connections = JoinSet::new();
    let mut timer = time::interval(RECHECK_INTERVAL);
    while state.current() {
        tokio::select! {
            _ = timer.tick() => {}
            _ = connections.join_next(), if !connections.is_empty() => {}
            result = listener.accept(), if connections.len() < MAX_CONNECTIONS => {
                let Ok((stream, peer)) = result else { break };
                if !peer.ip().is_loopback() {
                    continue;
                }
                let state = state.clone();
                connections.spawn(async move {
                    let service = service_fn(move |request| {
                        let state = state.clone();
                        async move { Ok::<_, Infallible>(state.respond(request)) }
                    });
                    let mut server = http1::Builder::new();
                    server.keep_alive(false)
                        .max_buf_size(MAX_REQUEST_BYTES)
                        .timer(TokioTimer::new())
                        .header_read_timeout(CONNECTION_TIMEOUT);
                    let _ = time::timeout(
                        CONNECTION_TIMEOUT,
                        server.serve_connection(TokioIo::new(stream), service),
                    ).await;
                });
            }
        }
    }
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn unavailable() -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        "selected HTML document has retired",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpStream,
    };

    async fn request(port: u16, host: &str, method: &str, path: &str) -> String {
        let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, port))
            .await
            .unwrap();
        let message =
            format!("{method} {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n");
        stream.write_all(message.as_bytes()).await.unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).await.unwrap();
        response
    }

    #[tokio::test]
    async fn isolated_document_origin_only_serves_admitted_relative_bytes() {
        let live = Arc::new(AtomicBool::new(true));
        let owner = live.clone();
        let html = "<link rel=\"stylesheet\" href=\"assets/a.css\"><p>selected report</p>";
        let css = "p { color: green }";
        let snapshot = LocalDocumentSnapshot::new(
            "a b.html",
            [
                ("a b.html".into(), Bytes::from_static(html.as_bytes())),
                ("assets/a.css".into(), Bytes::from_static(css.as_bytes())),
            ],
        )
        .unwrap();
        let origin =
            LocalDocumentOrigin::bind(snapshot, Some("mode=small"), Some("r"), move || {
                owner.load(Ordering::Acquire)
            })
            .await
            .unwrap();
        let address = origin.address();
        let port = address.port().unwrap();
        let host = format!("127.0.0.1:{port}");
        let (prefix, _) = address.path().rsplit_once('/').unwrap();
        assert_eq!(address.query(), Some("mode=small"));
        assert_eq!(address.fragment(), Some("r"));
        let primary = request(
            port,
            &host,
            "GET",
            &format!("{}?mode=small", address.path()),
        )
        .await;
        assert!(primary.starts_with("HTTP/1.1 200"));
        assert!(primary.ends_with(html));
        assert!(primary.contains("content-security-policy: sandbox;"));
        assert!(primary.contains("referrer-policy: no-referrer"));
        assert!(primary.contains("cache-control: no-store"));
        let asset = format!("{prefix}/assets/a.css");
        let stylesheet = request(port, &host, "GET", &asset).await;
        assert!(stylesheet.starts_with("HTTP/1.1 200"));
        assert!(stylesheet.ends_with(css));
        assert!(stylesheet.contains("content-type: text/css"));
        let head = request(port, &host, "HEAD", &asset).await;
        assert!(head.starts_with("HTTP/1.1 200"));
        assert!(head.ends_with("\r\n\r\n"));
        for (authority, verb, path) in [
            (host.as_str(), "GET", format!("{prefix}/assets/foreign.css")),
            (host.as_str(), "GET", format!("{prefix}/assets%2fa.css")),
            (host.as_str(), "GET", format!("{prefix}/%2e%2e/foreign.css")),
            (host.as_str(), "GET", "/a%20b.html".into()),
            (host.as_str(), "POST", asset.clone()),
            ("foreign.test", "GET", asset.clone()),
        ] {
            let denied = request(port, authority, verb, &path).await;
            assert!(denied.starts_with("HTTP/1.1 404"));
            assert!(!denied.contains(prefix));
        }
        live.store(false, Ordering::Release);
        // Before the owner task exits, admission rejects newly reached
        // requests. The process may instead refuse the connection already.
        if let Ok(mut stream) = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).await {
            let message = format!("GET {asset} HTTP/1.1\r\nHost: {host}\r\n\r\n");
            let mut retired = String::new();
            if stream.write_all(message.as_bytes()).await.is_ok() {
                let _ = stream.read_to_string(&mut retired).await;
            }
            assert!(!retired.contains(css));
        }
        drop(origin);
    }

    fn report_snapshot() -> LocalDocumentSnapshot {
        LocalDocumentSnapshot::new(
            "report.html",
            [
                ("report.html".into(), Bytes::from_static(b"<p>report</p>")),
                (
                    "assets/a.css".into(),
                    Bytes::from_static(b"p { color: red }"),
                ),
            ],
        )
        .unwrap()
    }

    async fn bind_live(live: &Arc<AtomicBool>) -> LocalDocumentOrigin {
        let owner = live.clone();
        LocalDocumentOrigin::bind(report_snapshot(), None, None, move || {
            owner.load(Ordering::Acquire)
        })
        .await
        .unwrap()
    }

    fn token_of(origin: &LocalDocumentOrigin) -> String {
        origin
            .address()
            .path_segments()
            .unwrap()
            .next()
            .unwrap()
            .to_owned()
    }

    #[tokio::test]
    async fn origin_binds_ipv4_loopback_with_a_random_port_and_unguessable_token() {
        let live = Arc::new(AtomicBool::new(true));
        let first = bind_live(&live).await;
        let second = bind_live(&live).await;
        for origin in [&first, &second] {
            assert_eq!(origin.address().scheme(), "http");
            assert_eq!(origin.address().host_str(), Some("127.0.0.1"));
            assert_ne!(origin.address().port(), Some(0));
            let token = token_of(origin);
            assert_eq!(token.len(), 64);
            assert!(token.bytes().all(|byte| byte.is_ascii_hexdigit()));
        }
        assert_ne!(token_of(&first), token_of(&second));
        assert_ne!(first.address().port(), second.address().port());
        let port = first.address().port().unwrap();
        let host = format!("127.0.0.1:{port}");
        // The listener is IPv4 loopback only: the IPv6 loopback and
        // the unspecified address do not reach it.
        assert!(TcpStream::connect((std::net::Ipv6Addr::LOCALHOST, port))
            .await
            .is_err());
        let ok = request(port, &host, "GET", first.address().path()).await;
        assert!(ok.starts_with("HTTP/1.1 200"));
        let token = token_of(&first);
        let mut near_miss = token.clone().into_bytes();
        near_miss[63] = if near_miss[63] == b'0' { b'1' } else { b'0' };
        let near_miss = String::from_utf8(near_miss).unwrap();
        for path in [
            "/report.html".to_owned(),
            "/assets/a.css".to_owned(),
            format!("/{}/report.html", token_of(&second)),
            format!("/{near_miss}/report.html"),
            format!("/{}/report.html", &token[..63]),
            format!("/{token}0/report.html"),
            format!("/x/{token}/report.html"),
        ] {
            let denied = request(port, &host, "GET", &path).await;
            assert!(denied.starts_with("HTTP/1.1 404"), "{path}");
            assert!(!denied.contains(&token));
        }
    }

    #[tokio::test]
    async fn origin_refuses_traversal_listing_and_methods_other_than_get_and_head() {
        let live = Arc::new(AtomicBool::new(true));
        let origin = bind_live(&live).await;
        let port = origin.address().port().unwrap();
        let host = format!("127.0.0.1:{port}");
        let token = token_of(&origin);
        let asset = format!("/{token}/assets/a.css");
        for path in [
            format!("/{token}/../report.html"),
            format!("/{token}/assets/../report.html"),
            format!("/{token}/./report.html"),
            format!("/{token}/%2e%2e/report.html"),
            format!("/{token}/%2E%2E/report.html"),
            format!("/{token}/assets/%2e%2e/report.html"),
            format!("/{token}/assets%2fa.css"),
            format!("/{token}/assets%5ca.css"),
            format!("/{token}/assets\\a.css"),
            format!("/{token}/%00report.html"),
            format!("/{token}/report.html%"),
            format!("/{token}//report.html"),
            format!("/{token}/report.html/"),
            format!("/{token}/"),
            format!("/{token}"),
            format!("/{token}/assets/"),
            format!("/{token}/assets"),
            "/".to_owned(),
        ] {
            // hyper may refuse a malformed request-target before routing.
            let denied = request(port, &host, "GET", &path).await;
            assert!(
                denied.starts_with("HTTP/1.1 404") || denied.starts_with("HTTP/1.1 400"),
                "{path}"
            );
            assert!(!denied.contains("<p>report</p>"), "{path}");
            assert!(!denied.contains(&token));
        }
        for method in ["POST", "PUT", "DELETE", "PATCH", "OPTIONS", "TRACE"] {
            let denied = request(port, &host, method, &asset).await;
            assert!(denied.starts_with("HTTP/1.1 404"), "{method}");
            assert!(!denied.contains("color: red"), "{method}");
        }
        for method in ["GET", "HEAD"] {
            assert!(request(port, &host, method, &asset)
                .await
                .starts_with("HTTP/1.1 200"));
        }
    }

    #[tokio::test]
    async fn origin_responses_forbid_caching_and_scripts() {
        let live = Arc::new(AtomicBool::new(true));
        let origin = bind_live(&live).await;
        let port = origin.address().port().unwrap();
        let host = format!("127.0.0.1:{port}");
        let token = token_of(&origin);
        for path in [
            format!("/{token}/report.html"),
            format!("/{token}/assets/a.css"),
            format!("/{token}/missing.css"),
        ] {
            let response = request(port, &host, "GET", &path).await;
            let policy = response
                .lines()
                .find_map(|line| line.strip_prefix("content-security-policy: "))
                .unwrap();
            assert!(policy.starts_with("sandbox;"), "{policy}");
            assert!(policy.contains("default-src 'none'"), "{policy}");
            for allowed in ["allow-", "script-src", "unsafe-eval", "connect-src", "*"] {
                assert!(!policy.contains(allowed), "{policy}");
            }
            assert!(response.contains("cache-control: no-store\r\n"));
            assert!(response.contains("x-content-type-options: nosniff\r\n"));
        }
    }

    #[tokio::test]
    async fn origin_closes_its_listener_when_the_lease_ends_or_the_origin_drops() {
        let live = Arc::new(AtomicBool::new(true));
        let retired = bind_live(&live).await;
        let retired_port = retired.address().port().unwrap();
        live.store(false, Ordering::Release);
        time::sleep(RECHECK_INTERVAL * 2).await;
        assert!(!retired.is_running());
        assert!(TcpStream::connect((Ipv4Addr::LOCALHOST, retired_port))
            .await
            .is_err());

        let dropped = bind_live(&Arc::new(AtomicBool::new(true))).await;
        let dropped_port = dropped.address().port().unwrap();
        drop(dropped);
        time::sleep(Duration::from_millis(100)).await;
        assert!(TcpStream::connect((Ipv4Addr::LOCALHOST, dropped_port))
            .await
            .is_err());
    }
}
