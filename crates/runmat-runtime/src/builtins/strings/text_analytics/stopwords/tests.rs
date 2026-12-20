use super::*;
use crate::context::host_effect::ManagedHostEffectLedger;
use crate::context::{
    ParallelCapability, RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
};
use futures::executor::block_on;
use runmat_value::CharArray;
use std::rc::Rc;

struct ManagedParallel(ManagedHostEffectLedger);

impl RuntimeParallelService for ManagedParallel {
    fn supports(&self, _: ParallelCapability) -> bool {
        false
    }

    fn placement_resources(&self) -> RuntimeParallelResources {
        let snapshot = self.0.snapshot();
        RuntimeParallelResources {
            memory_available_bytes: Some(snapshot.free_bytes()),
            epoch: snapshot.epoch,
            ..RuntimeParallelResources::default()
        }
    }

    fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
        Some(self.0.clone())
    }
}

fn managed_runtime(ledger: &ManagedHostEffectLedger) -> crate::context::RuntimeContext {
    crate::context::RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
        )
}

fn call(args: Vec<Value>) -> BuiltinResult<Value> {
    block_on(stop_words_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
}

fn words(value: Value) -> runmat_value::StringArray {
    match value {
        Value::StringArray(array) => {
            assert_eq!(array.cols, 1);
            array
        }
        other => panic!("expected string array, got {other:?}"),
    }
}

#[test]
fn stop_words_default_returns_english_column() {
    let out = words(call(Vec::new()).expect("stopWords"));
    assert!(out.data().len() > 100);
    assert_eq!(out.data().first().and_then(|text| text.as_str()), Some("a"));
    assert!(out.data().iter().any(|text| text.as_str() == Some("and")));
    assert!(out.data().iter().any(|text| text.as_str() == Some("the")));
    assert!(out
        .data()
        .iter()
        .any(|text| text.as_str() == Some("you're")));
}

#[test]
fn stop_words_language_option_supports_documented_languages() {
    let german = words(
        call(vec![
            Value::String("Language".into()),
            Value::CharArray(CharArray::new_row("de")),
        ])
        .expect("German stop words"),
    );
    assert!(german
        .data()
        .iter()
        .any(|text| text.as_str() == Some("und")));
    assert!(german
        .data()
        .iter()
        .any(|text| text.as_str() == Some("über")));

    let japanese = words(
        call(vec![
            Value::CharArray(CharArray::new_row("Language")),
            Value::String("ja".into()),
        ])
        .expect("Japanese stop words"),
    );
    assert!(japanese
        .data()
        .iter()
        .any(|text| text.as_str() == Some("これ")));
    assert!(japanese
        .data()
        .iter()
        .any(|text| text.as_str() == Some("する")));

    let korean = words(
        call(vec![
            Value::String("language".into()),
            Value::String("ko".into()),
        ])
        .expect("Korean stop words"),
    );
    assert!(korean
        .data()
        .iter()
        .any(|text| text.as_str() == Some("그리고")));
    assert!(korean
        .data()
        .iter()
        .any(|text| text.as_str() == Some("합니다")));
}

#[test]
fn stop_words_rejects_unsupported_forms() {
    let err = call(vec![Value::String("de".into())]).unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:stopWords:InvalidInput"));
    assert!(err.message().contains("expected stopWords"));

    let err = call(vec![
        Value::String("Locale".into()),
        Value::String("en".into()),
    ])
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:stopWords:InvalidInput"));
    assert!(err.message().contains("unsupported option"));

    let err = call(vec![
        Value::String("Language".into()),
        Value::String("fr".into()),
    ])
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:stopWords:InvalidInput"));
    assert!(err.message().contains("language must be"));
}

#[test]
fn managed_vocabulary_claims_original_text_until_last_alias_and_refuses_under_budget() {
    let denied = ManagedHostEffectLedger::new(1);
    let error = output::string_array(Some(&managed_runtime(&denied)), &["a", "über"])
        .expect_err("all output layers require pre-effect admission");
    assert!(error.message().contains("stopWords"));
    assert_eq!(denied.snapshot().live_reserved_bytes, 0);

    let ledger = ManagedHostEffectLedger::new(1 << 20);
    let context = managed_runtime(&ledger);
    let output =
        output::string_array(Some(&context), &["a", "über"]).expect("admitted static vocabulary");
    assert_eq!(output.shape(), &[2, 1]);
    assert_eq!(output.data()[1].as_str(), Some("über"));
    let retained = ledger.snapshot().live_reserved_bytes;
    assert!(retained > 0);
    let alias = output.clone();
    drop(output);
    assert_eq!(ledger.snapshot().live_reserved_bytes, retained);
    drop(alias);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}
