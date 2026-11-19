use super::*;
use crate::builtins::strings::core::compat::pattern_object_in_context;
use crate::context::host_effect::ManagedHostEffectLedger;
use crate::context::{
    ParallelCapability, RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
};
use crate::execution::RuntimeExecutionService;
use std::rc::Rc;

struct ManagedHost(ManagedHostEffectLedger);

impl RuntimeParallelService for ManagedHost {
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

#[test]
fn pattern_concatenation_refuses_finite_workspace_and_preserves_cancellation() {
    let left = Value::from("Var");
    let right = pattern_object_in_context(None, r"\d").unwrap();
    let ledger = ManagedHostEffectLedger::new(1 << 20);
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new())).with_service_ports(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedHost(ledger.clone()))),
    );
    let failure = concatenate(Some(&runtime), &left, &right).unwrap_err();
    assert_eq!(
        failure.identifier(),
        Some("RunMat:Placement:InsufficientResourceEvidence"),
    );
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    let source = runmat_execution::cancellation::CancellationSource::new();
    let right = decimal_pattern_in_context(None, 1, Some(1)).unwrap();
    let runtime = runtime.with_cancellation_token(source.token());
    runtime.set_error_namespace("PatternTest");
    source.cancel(runmat_execution::CancellationReason::User);
    let failure = concatenate(Some(&runtime), &left, &right).unwrap_err();
    assert_eq!(failure.identifier(), Some("PatternTest:Cancelled"));
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn managed_composition_preserves_literal_and_contiguous_decimal_forms() {
    let ledger = ManagedHostEffectLedger::new(1 << 20);
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new())).with_service_ports(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedHost(ledger.clone()))),
    );
    let initial = literal_pattern_in_context(Some(&runtime), TextInput::Borrowed("V.")).unwrap();
    let literal = concatenate(Some(&runtime), &initial, &Value::from("ar")).unwrap();
    drop(initial);
    let Value::Object(literal) = literal else {
        panic!("pattern object")
    };
    assert!(matches!(
        pattern_source(&literal),
        Some(PatternSource::Literal("V.ar"))
    ));
    drop(literal);

    let digits_left = decimal_pattern_in_context(Some(&runtime), 0, Some(1)).unwrap();
    let digits_right = decimal_pattern_in_context(Some(&runtime), 1, Some(2)).unwrap();
    let left = concatenate(Some(&runtime), &Value::from("X"), &digits_left).unwrap();
    let right = concatenate(Some(&runtime), &digits_right, &Value::from("7")).unwrap();
    drop(digits_left);
    drop(digits_right);
    let joined = concatenate(Some(&runtime), &left, &right).unwrap();
    let Value::Object(joined) = joined else {
        panic!("pattern object")
    };
    let pattern = pattern_source(&joined).unwrap();
    for (value, expected) in [
        ("X٢7", true),
        ("X٢𝟞07", true),
        ("X7", false),
        ("X²7", false),
        ("X١2347", false),
    ] {
        assert_eq!(
            pattern
                .try_matches_whole(value, || Ok::<_, ()>(()))
                .unwrap(),
            Some(expected),
            "{value}"
        );
    }
    let mut checkpoints = 0;
    assert_eq!(
        pattern.try_matches_whole("X٢7", || {
            checkpoints += 1;
            if checkpoints == 2 {
                Err("cancelled")
            } else {
                Ok(())
            }
        }),
        Err("cancelled")
    );
    assert!(ledger.snapshot().live_claimed_bytes > 0);
    drop(joined);
    drop(left);
    drop(right);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn finite_literal_alternatives_agree_with_whole_name_regex_and_check_control() {
    for source in [
        "Column",
        "Var1|Var12|Var٢",
        "coût|測定|Var🌐",
        "A B|A_B|A-B|A#B|A&B|A~B",
    ] {
        let compiled = regex::Regex::new(&format!("^(?:{source})$")).unwrap();
        let finite = PatternSource::Regex(source)
            .finite_whole(|| Ok::<_, ()>(()))
            .unwrap()
            .expect("literal-only regex");
        for text in [
            "",
            "Column",
            "Column\n",
            "XColumn",
            "Var1",
            "Var12",
            "Var١",
            "Var٢",
            "Var12suffix",
            "coût",
            "測定",
            "Var🌐",
            "A B",
            "A_B",
            "A-B",
            "A#B",
            "A&B",
            "A~B",
        ] {
            assert_eq!(
                finite.matches(text, || Ok::<_, ()>(())).unwrap(),
                compiled.is_match(text),
                "{source} on {text:?}"
            );
        }
    }
    for source in ["", "A|", "A||B", "A.*", r"A\|B", "(A|B)", "(?i)Var"] {
        assert!(PatternSource::Regex(source)
            .finite_whole(|| Ok::<_, ()>(()))
            .unwrap()
            .is_none());
    }

    let source = format!("{}|B", "A".repeat(10_000));
    let mut checks = 0;
    let mut checkpoint = || {
        checks += 1;
        if checks == 2 {
            Err("cancelled")
        } else {
            Ok(())
        }
    };
    assert!(matches!(
        PatternSource::Regex(&source).finite_whole(&mut checkpoint),
        Err("cancelled")
    ));
    let finite = PatternSource::Regex(&source)
        .finite_whole(|| Ok::<_, ()>(()))
        .unwrap()
        .unwrap();
    let mut checks = 0;
    assert_eq!(
        finite.matches("B", || {
            checks += 1;
            if checks == 2 {
                Err("cancelled")
            } else {
                Ok(())
            }
        }),
        Err("cancelled")
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn decimal_pattern_mat_round_trip_restores_typed_utf8_and_exact_counts() {
    use crate::builtins::common::test_support::builtin_arguments;
    use crate::builtins::io::mat::matfile::{matfile_builtin, matfile_subsasgn};
    use crate::object::indexing::standard_substruct_fixture_from_parts;
    use futures::executor::block_on;
    use runmat_value::{CharArray, IntValue, StructValue};

    let _provider = runmat_filesystem::provider_override_lock();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("pattern.mat");
    let path = Value::string(path.to_string_lossy().into_owned());
    let runtime = || RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    {
        let writer = runtime();
        block_on(writer.scope(async {
            let digits = decimal_pattern_in_context(Some(&writer), 1, Some(1)).unwrap();
            let pattern = concatenate(Some(&writer), &Value::from("Var🌐"), &digits).unwrap();
            let handle = matfile_builtin(
                Some(writer.clone()),
                path.clone(),
                builtin_arguments(vec![Value::from("Writable"), Value::Bool(true)]),
            )
            .await
            .unwrap();
            let member =
                standard_substruct_fixture_from_parts(".", Value::from("pattern")).unwrap();
            matfile_subsasgn(
                Some(writer.clone()),
                handle.value().clone(),
                member,
                pattern,
            )
            .await
            .unwrap();
        }));
    }
    let reader = runtime();
    let restored = block_on(crate::call_builtin_async_in_context(
        &reader,
        "load",
        &[path],
    ))
    .unwrap();
    let Value::Struct(workspace) = restored.value() else {
        panic!("saved workspace")
    };
    let Some(Value::Object(pattern)) = workspace.fields.get("pattern") else {
        panic!("saved Pattern")
    };
    let source = pattern_source(pattern).expect("typed source after fresh MAT load");
    assert_eq!(
        source
            .try_matches_whole("Var🌐٢", || Ok::<_, ()>(()))
            .unwrap(),
        Some(true)
    );
    assert_eq!(
        source
            .try_matches_whole("Var🌐12", || Ok::<_, ()>(()))
            .unwrap(),
        Some(false)
    );
    assert!(matches!(
        pattern.property(decimal::MINIMUM),
        Some(Value::Int(IntValue::U64(1)))
    ));

    let inconsistent = StructValue::from_fields_unbounded([
        (
            decimal::PREFIX.to_owned(),
            Value::CharArray(CharArray::new_row("x")),
        ),
        (
            decimal::SUFFIX.to_owned(),
            Value::CharArray(CharArray::new_row("")),
        ),
        (decimal::MINIMUM.to_owned(), Value::Int(IntValue::U64(2))),
        (decimal::MAXIMUM.to_owned(), Value::Int(IntValue::U64(1))),
    ]);
    assert_eq!(
        persistence::restore_decimal_pattern_mat(Some(&reader), &inconsistent)
            .unwrap_err()
            .identifier(),
        Some("RunMat:load:InvalidPatternSource")
    );
}
