use super::*;
use crate::builtins::strings::core::compat::pattern_object_in_context;
use crate::context::host_effect::ManagedHostEffectLedger;
use crate::context::{
    ParallelCapability, RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
};
use crate::execution::RuntimeExecutionService;
use futures::executor::block_on;
use source::whole::WholePatternWork;
use std::cell::Cell;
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
fn pattern_composition_runs_in_a_finite_workspace_and_preserves_cancellation() {
    let left = Value::from("Var");
    let right = pattern_object_in_context(None, r"\d").unwrap();
    let ledger = ManagedHostEffectLedger::new(1 << 20);
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new())).with_service_ports(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedHost(ledger.clone()))),
    );
    // Regex operands compose into exact admitted expression text.
    let regex_of = |value: &Value| match value {
        Value::Object(object) => {
            let mut text = String::new();
            pattern_source(object)
                .expect("pattern source")
                .append_regex(&mut text, "test", false)
                .unwrap();
            text
        }
        other => panic!("expected a pattern, got {other:?}"),
    };
    let joined = concatenate(Some(&runtime), &left, &right).expect("finite concatenation");
    assert_eq!(regex_of(&joined), r"(?:Var)(?:\d)");
    let either = block_on(alternation::alternate(Some(&runtime), &left, &right))
        .expect("finite alternation");
    assert_eq!(regex_of(&either), r"(?:Var)|(?:\d)");
    drop((joined, either));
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
            pattern.try_matches_whole(value, || Ok(())).unwrap(),
            Some(expected),
            "{value}"
        );
    }
    let checkpoints = Cell::new(0);
    let error = pattern
        .try_matches_whole("X٢7", || {
            checkpoints.set(checkpoints.get() + 1);
            if checkpoints.get() == 2 {
                Err(crate::build_runtime_error("cancelled").build())
            } else {
                Ok(())
            }
        })
        .unwrap_err();
    assert_eq!(error.message(), "cancelled");
    assert!(ledger.snapshot().live_claimed_bytes > 0);
    drop(joined);
    drop(left);
    drop(right);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn finite_whole_patterns_agree_with_the_regex_owner_and_check_control() {
    use crate::execution::{CpuCooperationBudget, CpuCooperationPolicy};
    use runmat_execution::cancellation::CancellationSource;
    use std::num::NonZeroU64;

    let mut unbounded = WholePatternWork::new(None, None, || Ok(()));
    for source in [
        "Column",
        "Var1|Var12|Var٢",
        "coût|測定|Var🌐",
        "A B|A_B|A-B|A#B|A&B|A~B",
        r"A\|B|C\.D|N\\V|測定",
        r"Var\|1|Var\.2|Var\\3|Var\#4",
        ".",
        "Var.*",
        "Var.+?",
        "Var.??suffix",
        ".{2,3}?",
        ".{1,}",
        ".{0}",
    ] {
        let compiled = regex::Regex::new(&format!("^(?:{source})$")).unwrap();
        let finite = block_on(PatternSource::Regex(source).finite_whole(&mut unbounded))
            .unwrap()
            .expect("supported whole-name expression");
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
            "A|B",
            "C.D",
            "CAD",
            r"N\V",
            "Var|1",
            "Var.2",
            "Var\\3",
            "Var#4",
            "Var\n",
            "Varsuffix",
            "a",
            "測定🌐",
            "\r",
            "\n",
        ] {
            assert_eq!(
                block_on(finite.matches(text, &mut unbounded)).unwrap(),
                compiled.is_match(text),
                "{source} on {text:?}"
            );
        }
    }
    for source in [
        "", "A|", "A||B", "A.*B.*", r"A\d", r"A\dB", "(A|B)", "(?i)Var", ".{8,3}",
    ] {
        assert!(
            block_on(PatternSource::Regex(source).finite_whole(&mut unbounded))
                .unwrap()
                .is_none()
        );
    }

    let ledger = ManagedHostEffectLedger::new(1 << 20);
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new())).with_service_ports(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedHost(ledger.clone()))),
    );
    let left = literal_pattern_in_context(Some(&runtime), TextInput::Borrowed("A|B")).unwrap();
    let pair = block_on(alternation::alternate(
        Some(&runtime),
        &left,
        &Value::from("C.D"),
    ))
    .unwrap();
    let joined = block_on(alternation::alternate(
        Some(&runtime),
        &Value::from("測定"),
        &pair,
    ))
    .unwrap();
    drop(pair);
    let Value::Object(joined) = joined else {
        panic!("pattern object");
    };
    let source = pattern_source(&joined).unwrap();
    assert_eq!(
        source.try_matches_whole("A|B", || Ok(())).unwrap(),
        Some(true)
    );
    assert_eq!(
        source.try_matches_whole("C.D", || Ok(())).unwrap(),
        Some(true)
    );
    assert_eq!(
        source.try_matches_whole("測定", || Ok(())).unwrap(),
        Some(true)
    );
    assert_eq!(
        source.try_matches_whole("CAD", || Ok(())).unwrap(),
        Some(false)
    );
    assert!(ledger.snapshot().live_claimed_bytes > 0);
    drop(joined);
    drop(left);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    let source = format!("{}|B", "A".repeat(10_000));
    let original = CancellationSource::new();
    let turns = Rc::new(Cell::new(0));
    let make_budget = || {
        let observed = turns.clone();
        CpuCooperationBudget::with_test_turn(
            CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(128).unwrap()),
            original.token(),
            move || {
                observed.set(observed.get() + 1);
                Box::pin(async { Ok(()) })
            },
        )
    };
    {
        let mut admission = make_budget();
        let mut work = WholePatternWork::new(None, Some(&mut admission), || Ok(()));
        let finite = block_on(PatternSource::Regex(&source).finite_whole(&mut work))
            .unwrap()
            .unwrap();
        assert_eq!(turns.get(), source.len() / 128);
        assert!(block_on(finite.matches("B", &mut work)).unwrap());
        assert_eq!(turns.get(), 2 * source.len() / 128);
    }

    // Revoke the original authority on the first turn of preparation or of
    // the first name match. Neither phase may publish a result on resumption.
    let finite = block_on(PatternSource::Regex(&source).finite_whole(&mut unbounded))
        .unwrap()
        .unwrap();
    for preparing in [true, false] {
        turns.set(0);
        let mut admission = make_budget();
        let mut work = WholePatternWork::new(None, Some(&mut admission), || {
            if turns.get() == 0 {
                Ok(())
            } else {
                Err(crate::build_runtime_error("original pattern authority retired").build())
            }
        });
        let failure = if preparing {
            block_on(PatternSource::Regex(&source).finite_whole(&mut work)).err()
        } else {
            block_on(finite.matches("B", &mut work)).err()
        };
        assert_eq!(
            failure.unwrap().message(),
            "original pattern authority retired"
        );
        assert_eq!(turns.get(), 1);
    }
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
            let regexp = regexp_pattern_in_context(
                Some(&writer),
                &Value::from("A . B # tail comment"),
                RegexpOptions {
                    free_spacing: true,
                    ignore_case: true,
                    ..RegexpOptions::default()
                },
            )
            .unwrap();
            let composed = concatenate(Some(&writer), &regexp, &Value::from("Z")).unwrap();
            for (name, value) in [
                ("pattern", pattern),
                ("typed", regexp),
                ("composed", composed),
            ] {
                let member = standard_substruct_fixture_from_parts(".", Value::from(name)).unwrap();
                matfile_subsasgn(Some(writer.clone()), handle.value().clone(), member, value)
                    .await
                    .unwrap();
            }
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
        source.try_matches_whole("Var🌐٢", || Ok(())).unwrap(),
        Some(true)
    );
    assert_eq!(
        source.try_matches_whole("Var🌐12", || Ok(())).unwrap(),
        Some(false)
    );
    assert!(matches!(
        pattern.property(decimal::MINIMUM),
        Some(Value::Int(IntValue::U64(1)))
    ));
    let typed = workspace.fields.get("typed").unwrap();
    let Value::Object(typed_object) = typed else {
        panic!("restored typed pattern");
    };
    assert!(
        matches!(pattern_source(typed_object), Some(PatternSource::Regexp { options, .. })
        if options.ignore_case && options.free_spacing && !options.dot_except_newline)
    );
    for (name, yes, no) in [("typed", "a\nb", "a\nc"), ("composed", "a\nbZ", "a\nbz")] {
        let value = workspace.fields.get(name).unwrap();
        let fragment =
            crate::builtins::strings::core::compat::pattern_regex(value, "matches").unwrap();
        let regex = regex::Regex::new(&format!("^(?:{fragment})$")).unwrap();
        assert!(regex.is_match(yes));
        assert!(!regex.is_match(no));
    }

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

#[test]
fn regexp_pattern_options_preserve_scoped_composition_and_dot_default() {
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let invoke =
        |name, args: &[Value]| block_on(crate::call_builtin_async_in_context(&runtime, name, args));
    let make = |args: &[Value]| invoke("regexpPattern", args).unwrap().value().clone();
    let default = make(&[Value::from("a.b")]);
    let no_newline = make(&[
        Value::from("a.b"),
        Value::from("DotExceptNewline"),
        Value::Num(1.),
    ]);
    let spaced = make(&[
        Value::from("a . b # comment"),
        Value::from("FreeSpacing"),
        Value::Bool(true),
        Value::from("IgnoreCase"),
        Value::Bool(true),
    ]);
    let list = invoke("characterListPattern", &[Value::from("]-^")]).unwrap();
    let range = invoke(
        "characterListPattern",
        &[Value::from("A"), Value::from("C")],
    )
    .unwrap();
    assert!(invoke(
        "characterListPattern",
        &[Value::from("C"), Value::from("A")]
    )
    .is_err());
    let folded = invoke("caseInsensitivePattern", &[range.value().clone()]).unwrap();
    let joined = concatenate(Some(&runtime), folded.value(), &Value::from("X")).unwrap();
    let composed = concatenate(Some(&runtime), &spaced, &Value::from("Z")).unwrap();
    for (pattern, text, expected) in [
        (&default, "a\nb", true),
        (&no_newline, "a\nb", false),
        (&spaced, "A\nB", true),
        (list.value(), "]", true),
        (list.value(), "-", true),
        (list.value(), "a", false),
        (&joined, "aX", true),
        (&joined, "cX", true),
        (&joined, "cx", false),
        (&joined, "dX", false),
        (&composed, "A\nBZ", true),
        (&composed, "A\nBz", false),
    ] {
        assert_eq!(
            invoke("matches", &[Value::from(text), pattern.clone()])
                .unwrap()
                .value(),
            &Value::Bool(expected)
        );
    }
    for (pattern, expected) in [(&default, true), (&no_newline, false)] {
        let Value::Object(object) = pattern else {
            panic!("pattern object");
        };
        assert_eq!(
            pattern_source(object)
                .unwrap()
                .try_matches_whole("a\nb", || Ok(()))
                .unwrap(),
            Some(expected)
        );
    }
    let line = make(&[
        Value::from("^inner$"),
        Value::from("Anchors"),
        Value::from("line"),
    ]);
    let text = make(&[
        Value::from("^inner$"),
        Value::from("Anchors"),
        Value::from("text"),
    ]);
    for (pattern, expected) in [(&line, true), (&text, false)] {
        assert_eq!(
            invoke(
                "contains",
                &[Value::from("top\ninner\nbottom"), pattern.clone()]
            )
            .unwrap()
            .value(),
            &Value::Bool(expected)
        );
    }
    assert_eq!(
        invoke(
            "contains",
            &[
                Value::from("A-B"),
                default,
                Value::from("IgnoreCase"),
                Value::Bool(true)
            ]
        )
        .unwrap()
        .value(),
        &Value::Bool(true)
    );
    for options in [
        vec![Value::from("Anchors"), Value::from("row")],
        vec![Value::from("DotExceptNewline"), Value::Num(2.)],
        vec![
            Value::from("IgnoreCase"),
            Value::Bool(false),
            Value::from("IgnoreCase"),
            Value::Bool(true),
        ],
    ] {
        let args = [vec![Value::from("a.b")], options].concat();
        assert!(invoke("regexpPattern", &args).is_err());
    }
    // Rust's parser accepts some possessive spelling as ordinary nested
    // repetition. A Pattern consumer must not silently change its meaning.
    for expression in ["a*+a", "a(?=b)b", "(?>a*)a"] {
        assert!(invoke(
            "matches",
            &[Value::from("a"), make(&[Value::from(expression)])]
        )
        .is_err());
    }
}
