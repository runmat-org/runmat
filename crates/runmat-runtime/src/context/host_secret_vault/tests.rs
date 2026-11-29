use super::*;
use crate::context::RuntimeServicePorts;
use futures::executor::block_on;
use std::rc::Rc;

fn session(vault: Option<Rc<dyn RuntimeSecretVault>>) -> RuntimeContext {
    let ports = RuntimeServicePorts::default();
    let ports = match vault {
        Some(vault) => ports.with_secret_vault(vault),
        None => ports,
    };
    RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(ports)
}

fn name(text: &str) -> SecretName {
    SecretName::parse(text).unwrap()
}

#[test]
fn memory_vault_applies_every_request() {
    let runtime = session(Some(Rc::new(MemorySecretVault::new())));
    let send = |request| block_on(runtime.secret_vault_request("getSecret", Some("k"), request));
    let write = |text: &str, overwrite| SecretVaultRequest::Write {
        name: name("Team/Api"),
        value: SecretValue::new(text.into()).unwrap(),
        overwrite,
    };
    assert!(matches!(
        send(write("first", false)),
        Ok(SecretVaultReply::Done)
    ));
    let error = send(write("second", false)).unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:getSecret:AlreadyExists"));
    assert!(!error.message().contains("second"));
    send(write("second", true)).unwrap();
    match send(SecretVaultRequest::Read(name("Team/Api"))).unwrap() {
        SecretVaultReply::Value(value) => assert_eq!(value.into_revealed_text(), "second"),
        other => panic!("unexpected {other:?}"),
    }
    send(SecretVaultRequest::WriteMetadata {
        name: name("Team/Api"),
        metadata: vec![("Owner".into(), serde_json::json!("ops"))],
    })
    .unwrap();
    send(SecretVaultRequest::Rename {
        from: name("Team/Api"),
        to: name("api"),
    })
    .unwrap();
    match send(SecretVaultRequest::List).unwrap() {
        SecretVaultReply::List(list) => {
            assert_eq!(list.len(), 1);
            assert_eq!(list[0].name.as_str(), "api");
            assert_eq!(list[0].metadata[0].0, "Owner");
        }
        other => panic!("unexpected {other:?}"),
    }
    assert!(matches!(
        send(SecretVaultRequest::Exists(name("Team/Api"))),
        Ok(SecretVaultReply::Exists(false))
    ));
    send(SecretVaultRequest::Remove(name("api"))).unwrap();
    let error = send(SecretVaultRequest::Read(name("api"))).unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:getSecret:NotFound"));
    assert_eq!(error.message(), "getSecret: secret 'k' does not exist");
}

#[test]
fn missing_vault_reports_unavailable_and_values_stay_redacted() {
    let runtime = session(None);
    let error = block_on(runtime.secret_vault_request("isSecret", None, SecretVaultRequest::List))
        .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:isSecret:Unavailable"));
    let value = SecretValue::new("hidden text".into()).unwrap();
    assert_eq!(format!("{value:?}"), "SecretValue([redacted])");
    assert!(SecretName::parse("").is_err());
    assert!(SecretName::parse("a\nb").is_err());
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn native_index_holds_names_and_metadata_only() {
    let directory = tempfile::tempdir().unwrap();
    let index = directory.path().join("secrets-v1.json");
    std::fs::write(
        &index,
        r#"{"version":1,"secrets":[{"name":"b","metadata":{"Owner":"ops"}},{"name":"a"}]}"#,
    )
    .unwrap();
    let runtime = session(Some(Rc::new(NativeSecretVault::new(index.clone()))));
    match block_on(runtime.secret_vault_request("listSecrets", None, SecretVaultRequest::List))
        .unwrap()
    {
        SecretVaultReply::List(list) => {
            let names: Vec<_> = list.iter().map(|entry| entry.name.as_str()).collect();
            assert_eq!(names, ["a", "b"]);
        }
        other => panic!("unexpected {other:?}"),
    }
    block_on(runtime.secret_vault_request(
        "setSecretMetadata",
        None,
        SecretVaultRequest::WriteMetadata {
            name: name("a"),
            metadata: vec![("Tier".into(), serde_json::json!([1.0, 2.0]))],
        },
    ))
    .unwrap();
    let text = std::fs::read_to_string(&index).unwrap();
    assert!(text.contains("\"Tier\""));
    let error = block_on(runtime.secret_vault_request(
        "getSecretMetadata",
        Some("zzz"),
        SecretVaultRequest::ReadMetadata(name("zzz")),
    ))
    .unwrap_err();
    assert_eq!(
        error.identifier(),
        Some("RunMat:getSecretMetadata:NotFound")
    );
}
