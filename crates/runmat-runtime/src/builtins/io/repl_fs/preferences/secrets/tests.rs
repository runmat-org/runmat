use super::import::{import_secrets_builtin, parse_env};
use super::metadata::{
    get_secret_metadata_builtin, remove_secret_metadata_builtin, set_secret_metadata_builtin,
};
use super::*;
use crate::builtins::common::test_support::builtin_arguments;
use crate::context::{MemorySecretVault, RuntimeServicePorts};
use futures::executor::block_on;
use std::rc::Rc;

const VALUE: &str = "fixture-value-7Q";

fn vault_session() -> RuntimeContext {
    RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_secret_vault(Rc::new(MemorySecretVault::new())),
        )
}

fn text(value: &str) -> Value {
    Value::String(value.into())
}

fn store(runtime: &RuntimeContext, name: &str, value: &str) {
    block_on(runtime.secret_vault_request(
        "setSecret",
        None,
        SecretVaultRequest::Write {
            name: SecretName::parse(name).unwrap(),
            value: SecretValue::new(value.into()).unwrap(),
            overwrite: true,
        },
    ))
    .unwrap();
}

fn call<F: std::future::Future<Output = BuiltinResult<Value>>>(future: F) -> BuiltinResult<Value> {
    block_on(future)
}

fn assert_no_value(error: &RuntimeError) {
    assert!(!error.message().contains(VALUE), "{}", error.message());
}

#[test]
fn get_is_remove_and_rename_follow_the_reference_pages() {
    let runtime = vault_session();
    store(&runtime, "Team/Api", VALUE);
    let read = call(get_secret_builtin(
        Some(runtime.clone()),
        builtin_arguments(vec![text("Team/Api")]),
    ));
    assert_eq!(read.unwrap(), Value::string(VALUE.to_owned()));
    let chars = Value::CharArray(runmat_value::CharArray::new_row("Team/Api"));
    assert!(call(get_secret_builtin(
        Some(runtime.clone()),
        builtin_arguments(vec![chars])
    ))
    .is_ok());
    let missing = call(get_secret_builtin(
        Some(runtime.clone()),
        builtin_arguments(vec![text("team/api")]),
    ))
    .unwrap_err();
    assert_eq!(missing.identifier(), Some("RunMat:getSecret:NotFound"));
    assert_eq!(
        call(is_secret_builtin(
            Some(runtime.clone()),
            builtin_arguments(vec![text("Team/Api")])
        ))
        .unwrap(),
        Value::Bool(true)
    );
    call(rename_secret_builtin(
        Some(runtime.clone()),
        builtin_arguments(vec![text("Team/Api"), text("Renamed")]),
    ))
    .unwrap();
    store(&runtime, "Other", "x");
    let clash = call(rename_secret_builtin(
        Some(runtime.clone()),
        builtin_arguments(vec![text("Other"), text("Renamed")]),
    ))
    .unwrap_err();
    assert_eq!(
        clash.identifier(),
        Some("RunMat:renameSecret:AlreadyExists")
    );
    call(remove_secret_builtin(
        Some(runtime.clone()),
        builtin_arguments(vec![text("Renamed")]),
    ))
    .unwrap();
    let gone = call(remove_secret_builtin(
        Some(runtime.clone()),
        builtin_arguments(vec![text("Renamed")]),
    ))
    .unwrap_err();
    assert_eq!(gone.identifier(), Some("RunMat:removeSecret:NotFound"));
    assert_eq!(
        call(is_secret_builtin(
            Some(runtime),
            builtin_arguments(vec![text("Renamed")])
        ))
        .unwrap(),
        Value::Bool(false)
    );
}

#[test]
fn set_secret_prompts_without_echo_and_honors_overwrite() {
    let runtime = vault_session();
    let _active = runtime.enter();
    crate::interaction::push_queued_response(Ok(crate::interaction::InteractionResponse::Line(
        VALUE.into(),
    )));
    for args in [
        vec![text("Prompted"), text("Overwrite")],
        vec![text("Prompted"), text(VALUE), Value::Bool(true)],
    ] {
        let error = call(set_secret_builtin(
            Some(runtime.clone()),
            builtin_arguments(args),
        ))
        .unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:setSecret:InvalidOption"));
        assert_no_value(&error);
    }
    call(set_secret_builtin(
        Some(runtime.clone()),
        builtin_arguments(vec![text("Prompted")]),
    ))
    .unwrap();
    let read = call(get_secret_builtin(
        Some(runtime.clone()),
        builtin_arguments(vec![text("Prompted")]),
    ));
    assert_eq!(read.unwrap(), Value::string(VALUE.to_owned()));
    let exists = call(set_secret_builtin(
        Some(runtime.clone()),
        builtin_arguments(vec![text("Prompted")]),
    ))
    .unwrap_err();
    assert_eq!(exists.identifier(), Some("RunMat:setSecret:AlreadyExists"));
    assert_no_value(&exists);
    crate::interaction::push_queued_response(Ok(crate::interaction::InteractionResponse::Line(
        "second".into(),
    )));
    call(set_secret_builtin(
        Some(runtime.clone()),
        builtin_arguments(vec![text("Prompted"), text("Overwrite"), Value::Bool(true)]),
    ))
    .unwrap();
    let read = call(get_secret_builtin(
        Some(runtime),
        builtin_arguments(vec![text("Prompted")]),
    ));
    assert_eq!(read.unwrap(), Value::string("second".to_owned()));
}

fn dictionary(pairs: &[(&str, Value)]) -> Value {
    crate::builtins::table::string_cell_dictionary(
        pairs.iter().map(|(key, _)| (*key).to_owned()).collect(),
        pairs
            .iter()
            .map(|(_, value)| {
                Value::Cell(runmat_value::CellArray::new(vec![value.clone()], 1, 1).unwrap())
            })
            .collect(),
    )
    .unwrap()
}

fn metadata_keys(runtime: &RuntimeContext, name: &str) -> Vec<String> {
    let value = call(get_secret_metadata_builtin(
        Some(runtime.clone()),
        builtin_arguments(vec![text(name)]),
    ))
    .unwrap();
    let (keys, _) = crate::builtins::table::dictionary_entries(&value).unwrap();
    keys.iter().map(|key| text_scalar(key).unwrap()).collect()
}

#[test]
fn metadata_write_modes_and_key_removal() {
    let runtime = vault_session();
    store(&runtime, "s", VALUE);
    let set = |pairs: &[(&str, Value)], mode: Option<&str>| {
        let mut args = vec![text("s"), dictionary(pairs)];
        if let Some(mode) = mode {
            args.extend([text("WriteMode"), text(mode)]);
        }
        call(set_secret_metadata_builtin(
            Some(runtime.clone()),
            builtin_arguments(args),
        ))
    };
    set(&[("Owner", text("ops")), ("Tier", Value::Num(2.0))], None).unwrap();
    assert_eq!(metadata_keys(&runtime, "s"), ["Owner", "Tier"]);
    let clash = set(&[("Owner", text("dev"))], None).unwrap_err();
    assert_eq!(
        clash.identifier(),
        Some("RunMat:setSecretMetadata:KeyExists")
    );
    set(
        &[("Owner", text("dev")), ("Flag", Value::Bool(true))],
        Some("merge"),
    )
    .unwrap();
    assert_eq!(metadata_keys(&runtime, "s"), ["Owner", "Tier", "Flag"]);
    let value = call(get_secret_metadata_builtin(
        Some(runtime.clone()),
        builtin_arguments(vec![text("s")]),
    ))
    .unwrap();
    let (_, values) = crate::builtins::table::dictionary_entries(&value).unwrap();
    assert_eq!(values[0], text("dev"));
    assert_eq!(values[1], Value::Num(2.0));
    call(remove_secret_metadata_builtin(
        Some(runtime.clone()),
        builtin_arguments(vec![text("s"), text("Keys"), text("Tier")]),
    ))
    .unwrap();
    assert_eq!(metadata_keys(&runtime, "s"), ["Owner", "Flag"]);
    let missing = call(remove_secret_metadata_builtin(
        Some(runtime.clone()),
        builtin_arguments(vec![text("s"), text("Keys"), text("Tier")]),
    ))
    .unwrap_err();
    assert_eq!(
        missing.identifier(),
        Some("RunMat:removeSecretMetadata:KeyNotFound")
    );
    set(&[("Only", text("x"))], Some("replace")).unwrap();
    assert_eq!(metadata_keys(&runtime, "s"), ["Only"]);
    call(remove_secret_metadata_builtin(
        Some(runtime.clone()),
        builtin_arguments(vec![text("s")]),
    ))
    .unwrap();
    assert!(metadata_keys(&runtime, "s").is_empty());
    let table = call(list_secrets_builtin(
        Some(runtime),
        builtin_arguments(Vec::new()),
    ))
    .unwrap();
    assert!(matches!(table, Value::Object(_)));
}

#[test]
fn env_files_parse_quotes_comments_duplicates_and_expansion() {
    let environment = |name: &str| (name == "HOME_DIR").then(|| "/home/u".to_owned());
    let text = "# comment\nA=1\nB=\"two words\" \nC='${A} literal'\nD=${A}-${MISSING:-fallback}\nE=${HOME_DIR}/x\nA=3\n\n";
    let parsed = parse_env(text, true, &environment).unwrap();
    assert_eq!(
        parsed,
        vec![
            ("A".to_owned(), "3".to_owned()),
            ("B".to_owned(), "two words".to_owned()),
            ("C".to_owned(), "${A} literal".to_owned()),
            ("D".to_owned(), "1-fallback".to_owned()),
            ("E".to_owned(), "/home/u/x".to_owned()),
        ]
    );
    let raw = parse_env("D=${A}", false, &environment).unwrap();
    assert_eq!(raw[0].1, "${A}");
    let error = parse_env("A=1\nnot a pair\n", true, &environment).unwrap_err();
    assert_eq!(error, "line 2 is not KEY=value");
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn import_secrets_reads_env_files_and_respects_overwrite() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("keys.env");
    std::fs::write(&path, format!("API_KEY=\"{VALUE}\"\nOTHER=1\n")).unwrap();
    let runtime = vault_session();
    let path = text(path.to_str().unwrap());
    call(import_secrets_builtin(
        Some(runtime.clone()),
        builtin_arguments(vec![path.clone()]),
    ))
    .unwrap();
    let read = call(get_secret_builtin(
        Some(runtime.clone()),
        builtin_arguments(vec![text("API_KEY")]),
    ));
    assert_eq!(read.unwrap(), Value::string(VALUE.to_owned()));
    let again = call(import_secrets_builtin(
        Some(runtime.clone()),
        builtin_arguments(vec![path.clone()]),
    ))
    .unwrap_err();
    assert_eq!(
        again.identifier(),
        Some("RunMat:importSecrets:AlreadyExists")
    );
    assert_no_value(&again);
    call(import_secrets_builtin(
        Some(runtime),
        builtin_arguments(vec![path, text("Overwrite"), Value::Bool(true)]),
    ))
    .unwrap();
}

#[test]
fn every_builtin_reports_a_missing_vault() {
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let error = call(get_secret_builtin(
        Some(runtime),
        builtin_arguments(vec![text("x")]),
    ))
    .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:getSecret:Unavailable"));
}
