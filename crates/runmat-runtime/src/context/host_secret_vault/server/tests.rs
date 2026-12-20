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
        &format!(
            "http://{address}/v1/execution/drivers/lease-1/secret-vault/requests?fencingToken=7"
        ),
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
