use super::*;

async fn nominal_counts(
    runtime: Option<crate::context::RuntimeContext>,
    source: Value,
    dim: Option<Value>,
) -> BuiltinResult<crate::execution::RootedValue> {
    nominal_levelcounts(
        runtime,
        source,
        crate::builtins::common::test_support::builtin_arguments(dim.into_iter().collect()),
    )
    .await
}
use runmat_value::{IntValue, IntegerStorage};

fn member(name: &str) -> Value {
    crate::object::indexing::standard_substruct_fixture_from_parts(
        crate::OBJECT_INDEX_MEMBER,
        Value::from(name),
    )
    .expect("member path")
}

fn key(value: Value) -> Value {
    crate::object::indexing::standard_substruct_fixture_from_parts(
        OBJECT_INDEX_PAREN,
        Value::Cell(CellArray::new(vec![value], 1, 1).expect("one key")),
    )
    .expect("key path")
}

#[test]
fn nominal_read_methods_preserve_levels_class_and_array_geometry() {
    ensure_table_class_registered();
    let source = nominal_from_args(crate::call::FunctionArgumentView::from_slice(&[
        Value::Tensor(Tensor::new(vec![3., 1., f64::NAN, 3.], vec![2, 2]).unwrap()),
        Value::StringArray(
            StringArray::new(
                vec!["low".into(), "high".into(), "unused".into()],
                vec![1, 3],
            )
            .unwrap(),
        ),
        Value::Tensor(Tensor::new(vec![1., 3., 5.], vec![1, 3]).unwrap()),
    ]))
    .unwrap();
    for method in [
        "subsref",
        "addlevels",
        "droplevels",
        "getlabels",
        "getlevels",
        "isundefined",
        "levelcounts",
        "setlabels",
    ] {
        let bound =
            crate::class_registry::lookup_bound_method(&NOMINAL_CLASS.owned(), &method.into())
                .expect("nominal method has an exact runtime binding");
        assert_eq!(
            bound.callable.display_name().unwrap(),
            format!("nominal.{method}")
        );
    }
    let path = key(Value::Tensor(
        Tensor::new(vec![4., 3., 1.], vec![1, 3]).unwrap(),
    ));
    let subset = block_on(nominal_subsref(None, source.clone(), path)).unwrap();
    let Value::Object(object) = subset.value() else {
        panic!("nominal subset")
    };
    assert!(object.is_class(NOMINAL_CLASS));
    let Some(Value::Tensor(codes)) = object.property("Codes") else {
        panic!("codes")
    };
    assert_eq!(codes.shape(), &[1, 3]);
    let codes = codes.materialize_f64();
    assert_eq!(codes[0], 2.);
    assert!(codes[1].is_nan());
    assert_eq!(codes[2], 2.);
    let Value::Object(original) = &source else {
        panic!("source")
    };
    assert_eq!(
        object.property("Categories"),
        original.property("Categories")
    );
    let labels = block_on(nominal_getlabels(None, subset.value().clone())).unwrap();
    let Value::Cell(labels) = labels.value() else {
        panic!("cellstr labels")
    };
    assert_eq!((labels.rows, labels.cols), (1, 3));
    for (label, expected) in labels.data().iter().zip(["low", "high", "unused"]) {
        assert_eq!(label, &Value::CharArray(CharArray::new_row(expected)));
    }
    let through_method = block_on(
        crate::builtins::introspection::call_bound_method::call_bound_method_builtin(
            None,
            source.clone(),
            "getlabels".into(),
            Value::from(""),
            crate::builtins::common::test_support::builtin_arguments(vec![]),
        ),
    )
    .unwrap();
    assert_eq!(through_method.value(), &Value::Cell(labels.clone()));
    let unqualified = block_on(crate::call_builtin_async(
        "getlabels",
        std::slice::from_ref(&source),
    ))
    .expect("ordinary type-directed instance-method dispatch");
    assert_eq!(unqualified, Value::Cell(labels.clone()));
    let levels = block_on(crate::call_builtin_async(
        "getlevels",
        std::slice::from_ref(&source),
    ))
    .expect("ordinary type-directed levels");
    assert!(matches!(levels.value(), Value::Object(object)
        if object.is_class(NOMINAL_CLASS)
        && object.property("Categories") == original.property("Categories")
        && matches!(object.property("Codes"), Some(Value::Tensor(codes))
            if codes.shape() == [1, 3] && codes.as_f64_slice() == Some(&[1., 2., 3.][..]))));
    let counts = block_on(nominal_counts(None, source.clone(), None)).unwrap();
    assert!(matches!(counts.value(), Value::Tensor(tensor)
        if tensor.shape() == [3, 2] && tensor.as_f64_slice() == Some(&[1., 1., 0., 0., 1., 0.][..])));
    let trailing = block_on(nominal_counts(None, source.clone(), Some(Value::Num(3.)))).unwrap();
    assert!(matches!(trailing.value(), Value::Tensor(tensor)
        if tensor.shape() == [2, 2, 3]
        && tensor.as_f64_slice() == Some(&[0., 1., 0., 0., 1., 0., 0., 1., 0., 0., 0., 0.][..])));
    let no_dictionary = nominal_from_args(crate::call::FunctionArgumentView::from_slice(&[
        Value::Tensor(Tensor::new(vec![], vec![0, 0]).unwrap()),
    ]))
    .unwrap();
    let no_levels = block_on(nominal_getlevels(None, no_dictionary.clone())).unwrap();
    assert!(matches!(no_levels.value(), Value::Object(object)
        if matches!(object.property("Codes"), Some(Value::Tensor(codes)) if codes.shape() == [1, 0])));
    let no_counts = block_on(nominal_counts(None, no_dictionary, None)).unwrap();
    assert!(matches!(no_counts.value(), Value::Tensor(tensor) if tensor.shape() == [0, 0]));
    let ordinary_categories =
        categorical_from_args(crate::call::FunctionArgumentView::from_slice(&[
            Value::Num(1.),
        ]))
        .unwrap();
    assert!(block_on(nominal_getlevels(None, ordinary_categories.clone())).is_err());
    assert!(block_on(nominal_counts(None, ordinary_categories, None)).is_err());
    let ordinal = ordinal_from_args(crate::call::FunctionArgumentView::from_slice(&[
        Value::Num(1.),
    ]))
    .unwrap();
    assert!(block_on(nominal_getlevels(None, ordinal.clone())).is_err());
    assert!(block_on(nominal_counts(None, ordinal, None)).is_err());
    let membership = block_on(islevel_builtin(
        None,
        Value::StringArray(
            StringArray::new(vec!["unused".into(), "absent".into()], vec![1, 2]).unwrap(),
        ),
        source.clone(),
    ))
    .unwrap();
    assert!(matches!(membership.value(), Value::LogicalArray(bits)
        if bits.shape.as_slice() == [1, 2] && bits.data.as_slice() == [1, 0]));
    let dropped = block_on(nominal_droplevels(
        None,
        source.clone(),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::string("high")]),
    ))
    .unwrap();
    let Value::Object(dropped) = dropped.value() else {
        panic!("nominal output")
    };
    assert!(dropped.is_class(NOMINAL_CLASS));
    assert!(
        matches!(dropped.property("Codes"), Some(Value::Tensor(codes))
        if codes.shape() == [2, 2] && codes.materialize_f64()[0].is_nan()
        && codes.materialize_f64()[1] == 1. && codes.materialize_f64()[3].is_nan())
    );
    assert!(
        matches!(dropped.property("Categories"), Some(Value::StringArray(dictionary))
        if dictionary.data()[0].as_str() == Some("low") && dictionary.data()[1].as_str() == Some("unused"))
    );
    assert!(
        matches!(original.property("Categories"), Some(Value::StringArray(dictionary)) if dictionary.data().len() == 3)
    );
    assert!(block_on(nominal_droplevels(
        None,
        source.clone(),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::string("absent")])
    ))
    .is_err());
    let appended = block_on(nominal_addlevels(
        None,
        source.clone(),
        Value::CharArray(CharArray::new_row("new")),
    ))
    .unwrap();
    assert!(matches!(appended.value(), Value::Object(object)
        if matches!(object.property("Categories"), Some(Value::StringArray(dictionary))
            if dictionary.data().len() == 4 && dictionary.data()[3].as_str() == Some("new"))));
    for invalid in ["low", ""] {
        assert!(block_on(nominal_addlevels(
            None,
            source.clone(),
            Value::string(invalid)
        ))
        .is_err());
    }
    let selected = || {
        crate::builtins::common::test_support::builtin_arguments(vec![Value::StringArray(
            StringArray::new(vec!["low".into(), "high".into()], vec![1, 2]).unwrap(),
        )])
    };
    let changed = block_on(nominal_setlabels(
        None,
        source.clone(),
        Value::StringArray(
            StringArray::new(vec!["high".into(), "low".into()], vec![1, 2]).unwrap(),
        ),
        selected(),
    ))
    .unwrap();
    assert!(matches!(changed.value(), Value::Object(object)
        if matches!(object.property("Categories"), Some(Value::StringArray(dictionary))
            if dictionary.data()[0].as_str() == Some("high") && dictionary.data()[1].as_str() == Some("low")
            && dictionary.data()[2].as_str() == Some("unused"))));
    assert!(block_on(nominal_setlabels(
        None,
        source.clone(),
        Value::StringArray(StringArray::new(vec!["x".into(), "x".into()], vec![1, 2]).unwrap()),
        selected(),
    ))
    .is_err());
    assert!(block_on(nominal_setlabels(
        None,
        source.clone(),
        Value::string("wrong count"),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .is_err());
    assert!(block_on(nominal_counts(None, source.clone(), Some(Value::Num(0.)))).is_err());
    assert!(block_on(nominal_counts(
        None,
        source.clone(),
        Some(Value::Int(runmat_value::IntValue::I8(1)))
    ))
    .is_err());
    let scalar = block_on(nominal_subsref(None, source.clone(), key(Value::Num(2.)))).unwrap();
    let Value::Object(scalar) = scalar.value() else {
        panic!("nominal scalar")
    };
    let Some(Value::Tensor(codes)) = scalar.property("Codes") else {
        panic!("scalar codes")
    };
    assert_eq!(codes.shape(), &[1, 1]);
    assert_eq!(codes.materialize_f64(), [1.]);
    let empty = block_on(nominal_subsref(
        None,
        source.clone(),
        key(Value::Tensor(Tensor::new(vec![], vec![0, 0]).unwrap())),
    ))
    .unwrap();
    let Value::Object(empty) = empty.value() else {
        panic!("nominal empty")
    };
    let Some(Value::Tensor(codes)) = empty.property("Codes") else {
        panic!("empty codes")
    };
    assert_eq!(codes.len(), 0);
    let empty_levels = block_on(nominal_getlevels(None, Value::Object(empty.clone()))).unwrap();
    assert!(matches!(empty_levels.value(), Value::Object(object)
        if matches!(object.property("Codes"), Some(Value::Tensor(codes)) if codes.shape() == [1, 3])));
    assert_eq!(
        empty.property("Categories"),
        original.property("Categories")
    );
    for (selectors, shape, expected) in [
        (
            vec![Value::from(":"), Value::Num(2.)],
            vec![2, 1],
            vec![f64::NAN, 2.],
        ),
        (
            vec![Value::LogicalArray(
                LogicalArray::new(vec![1, 0, 0, 1], vec![2, 2]).unwrap(),
            )],
            vec![2, 1],
            vec![2., 2.],
        ),
    ] {
        let count = selectors.len();
        let path = crate::object::indexing::standard_substruct_fixture_from_parts(
            OBJECT_INDEX_PAREN,
            Value::Cell(CellArray::new(selectors, 1, count).unwrap()),
        )
        .unwrap();
        let selected = block_on(nominal_subsref(None, source.clone(), path)).unwrap();
        let Value::Object(selected) = selected.value() else {
            panic!("nominal selection")
        };
        let Some(Value::Tensor(codes)) = selected.property("Codes") else {
            panic!("codes")
        };
        assert_eq!(codes.shape(), shape.as_slice());
        for (actual, expected) in codes.materialize_f64().iter().zip(expected) {
            assert!(*actual == expected || actual.is_nan() && expected.is_nan());
        }
    }
    let dotted = crate::object::indexing::ObjectSubscriptPath::new(
        crate::object::indexing::ObjectSubscript::dotted_invoke("getlabels", vec![]).into(),
    )
    .unwrap();
    let dotted = block_on(nominal_subsref(
        None,
        source,
        dotted.to_standard_substruct_value().unwrap(),
    ))
    .unwrap();
    assert_eq!(dotted.value(), &Value::Cell(labels.clone()));
}

#[test]
fn nominal_labels_use_exact_managed_outputs_and_release_their_claims() {
    use crate::context::{
        host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeContext,
        RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
    };
    use std::rc::Rc;
    struct Finite(ManagedHostEffectLedger);
    impl RuntimeParallelService for Finite {
        fn supports(&self, _: ParallelCapability) -> bool {
            false
        }
        fn placement_resources(&self) -> RuntimeParallelResources {
            let snapshot = self.0.snapshot();
            RuntimeParallelResources {
                memory_available_bytes: Some(snapshot.free_bytes()),
                epoch: snapshot.epoch,
                ..Default::default()
            }
        }
        fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
            Some(self.0.clone())
        }
    }
    for budget in [1, 1024 * 1024] {
        // Each ledger owns its own source metadata promotion. A successful
        // exact object copy shares that metadata with this still-live input.
        let source = nominal_from_args(crate::call::FunctionArgumentView::from_slice(&[
            Value::StringArray(
                StringArray::from_elements_unbounded(
                    vec![
                        "α".into(),
                        "😀".into(),
                        runmat_value::StringElement::Missing,
                    ],
                    vec![3, 1],
                )
                .unwrap(),
            ),
        ]))
        .unwrap();
        let Value::Object(object) = &source else {
            panic!("nominal input")
        };
        let quote = object.unclaimed_metadata_quote().unwrap();
        let source_metadata_bytes =
            crate::context::host_allocation::HostAllocationPlan::retained_exact_output_bytes(
                quote.requested_bytes as u64,
                quote.retained_claims,
            )
            .unwrap();
        let ledger = ManagedHostEffectLedger::new(budget);
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(
                    RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
                );
        let result = block_on(nominal_getlabels(Some(runtime.clone()), source.clone()));
        if budget == 1 {
            assert!(result.is_err());
        } else {
            let result = result.unwrap();
            let Value::Cell(labels) = result.value() else {
                panic!("cellstr")
            };
            assert_eq!(labels.data()[0], Value::CharArray(CharArray::new_row("α")));
            assert_eq!(labels.data()[1], Value::CharArray(CharArray::new_row("😀")));
            assert!(ledger.snapshot().live_reserved_bytes > 0);
            drop(result);
        }
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
        let mask = block_on(nominal_isundefined(Some(runtime.clone()), source.clone()));
        if budget == 1 {
            assert!(mask.is_err());
        } else {
            let mask = mask.unwrap();
            let Value::LogicalArray(bits) = mask.value() else {
                panic!("logical mask");
            };
            assert_eq!(bits.shape.as_slice(), &[3, 1]);
            assert_eq!(bits.data.as_slice(), &[0, 0, 1]);
            let expected =
                crate::context::host_allocation::HostAllocationPlan::retained_logical_tensor_bytes(
                    &[3, 1],
                )
                .unwrap();
            assert_eq!(ledger.snapshot().live_claimed_bytes, expected);
            drop(mask);
        }
        assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
        for indices in [
            Value::Num(1.),
            Value::Tensor(Tensor::new(vec![2., 1.], vec![1, 2]).unwrap()),
            Value::Tensor(Tensor::new(vec![], vec![0, 0]).unwrap()),
        ] {
            let selected = block_on(nominal_subsref(
                Some(runtime.clone()),
                source.clone(),
                key(indices),
            ));
            if budget == 1 {
                assert!(selected.is_err());
            } else {
                let selected = selected.unwrap();
                let Value::Object(object) = selected.value() else {
                    panic!("nominal subset")
                };
                assert!(object.is_class(NOMINAL_CLASS));
                assert!(matches!(object.property("Codes"), Some(Value::Tensor(_))));
                assert!(ledger.snapshot().live_reserved_bytes > 0);
                drop(selected);
            }
            let source_bytes = if budget == 1 {
                0
            } else {
                source_metadata_bytes
            };
            assert_eq!(ledger.snapshot().live_claimed_bytes, source_bytes);
            assert_eq!(ledger.snapshot().live_reserved_bytes, source_bytes);
        }
        let prior = ledger.snapshot().live_claimed_bytes;
        let counts = block_on(nominal_counts(Some(runtime.clone()), source.clone(), None));
        let levels = block_on(nominal_getlevels(Some(runtime.clone()), source.clone()));
        let member = block_on(islevel_builtin(
            Some(runtime.clone()),
            Value::CharArray(CharArray::new_row("😀")),
            source.clone(),
        ));
        let mutation = block_on(nominal_droplevels(
            Some(runtime.clone()),
            source.clone(),
            crate::builtins::common::test_support::builtin_arguments(vec![Value::string("α")]),
        ));
        let appended = block_on(nominal_addlevels(
            Some(runtime.clone()),
            source.clone(),
            Value::CharArray(CharArray::new_row("γ")),
        ));
        let renamed = block_on(nominal_setlabels(
            Some(runtime.clone()),
            source.clone(),
            Value::CharArray(CharArray::new_row("β")),
            crate::builtins::common::test_support::builtin_arguments(vec![Value::string("α")]),
        ));
        if budget == 1 {
            assert!(
                counts.is_err()
                    && levels.is_err()
                    && member.is_err()
                    && mutation.is_err()
                    && appended.is_err()
                    && renamed.is_err()
            );
        } else {
            let counts = counts.unwrap();
            let levels = levels.unwrap();
            let member = member.unwrap();
            assert!(matches!(member.value(), Value::LogicalArray(bits)
                if bits.shape.as_slice() == [1, 1] && bits.data.as_slice() == [1]));
            assert!(matches!(counts.value(), Value::Tensor(tensor)
                if tensor.shape() == [2, 1] && tensor.as_f64_slice() == Some(&[1., 1.][..])));
            assert!(matches!(levels.value(), Value::Object(object)
                if object.is_class(NOMINAL_CLASS)
                && matches!(object.property("Codes"), Some(Value::Tensor(codes))
                    if codes.shape() == [1, 2] && codes.as_f64_slice() == Some(&[1., 2.][..]))));
            let mutation = mutation.unwrap();
            let Value::Object(updated) = mutation.value() else {
                panic!("managed nominal output")
            };
            assert!(updated.is_class(NOMINAL_CLASS));
            assert!(
                matches!(updated.property("Codes"), Some(Value::Tensor(codes))
                if codes.shape() == [3, 1] && matches!(codes.as_f64_slice(),
                    Some([first, 1., last]) if first.is_nan() && last.is_nan()))
            );
            assert!(
                matches!(updated.property("Categories"), Some(Value::StringArray(dictionary))
                if dictionary.data().len() == 1 && dictionary.data()[0].as_str() == Some("😀"))
            );
            assert!(
                matches!(object.property("Categories"), Some(Value::StringArray(dictionary))
                if dictionary.data().len() == 2)
            );
            let appended = appended.unwrap();
            let renamed = renamed.unwrap();
            for (result, expected) in [
                (&appended, vec!["α", "😀", "γ"]),
                (&renamed, vec!["β", "😀"]),
            ] {
                let Value::Object(updated) = result.value() else {
                    panic!("managed level update")
                };
                assert!(
                    matches!(updated.property("Categories"), Some(Value::StringArray(dictionary))
                    if dictionary.data().iter().map(|label| label.as_str().unwrap()).eq(expected))
                );
                assert!(
                    matches!(updated.property("Codes"), Some(Value::Tensor(codes))
                    if codes.shape() == [3, 1] && matches!(codes.as_f64_slice(),
                        Some([1., 2., last]) if last.is_nan()))
                );
            }
            assert!(ledger.snapshot().live_claimed_bytes > prior);
            drop((levels, counts, member, mutation, appended, renamed));
        }
        assert_eq!(ledger.snapshot().live_claimed_bytes, prior);
        assert_eq!(ledger.snapshot().live_reserved_bytes, prior);
        let dotted = crate::object::indexing::ObjectSubscriptPath::new(
            crate::object::indexing::ObjectSubscript::dotted_invoke("getlabels", vec![]).into(),
        )
        .unwrap();
        let crate::object::indexing::ObjectIndexSelector::Member(method) =
            dotted.steps()[0].selector()
        else {
            panic!("dotted member")
        };
        let method_bytes =
            crate::context::host_allocation::HostAllocationPlan::retained_exact_output_bytes(
                runmat_value::Utf8Text::requested_bytes_for_capacity(method.capacity()).unwrap()
                    as u64,
                1,
            )
            .unwrap();
        assert!(block_on(nominal_subsref(
            Some(runtime),
            source.clone(),
            dotted.to_standard_substruct_value().unwrap()
        ))
        .is_err());
        let source_bytes = if budget == 1 {
            0
        } else {
            source_metadata_bytes
        };
        let retained_bytes = if budget == 1 {
            0
        } else {
            source_bytes + method_bytes
        };
        // Even a refused dotted call keeps the decoded member text under its
        // managed claim while the original path still shares that text.
        assert_eq!(ledger.snapshot().live_claimed_bytes, retained_bytes);
        assert_eq!(ledger.snapshot().live_reserved_bytes, retained_bytes);
        drop(dotted);
        assert_eq!(ledger.snapshot().live_reserved_bytes, source_bytes);
        drop(source);
        assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }

    // Cancel after the new dictionary and admitted code destination exist.
    // Keep an unclaimed source alias alive to detect any accidental promotion
    // of source labels or class/property metadata.
    use crate::execution::{CpuCooperationPolicy, ExecutionServiceError, RuntimeExecutionService};
    use runmat_execution::{CancellationReason, CancellationSource};
    use std::future::{poll_fn, Future};
    use std::num::NonZeroU64;
    use std::task::Poll;

    fn yield_once() -> crate::context::RuntimeServiceFuture<Result<(), ExecutionServiceError>> {
        Box::pin(async {
            let mut yielded = false;
            poll_fn(|cx| {
                if yielded {
                    Poll::Ready(())
                } else {
                    yielded = true;
                    cx.waker().wake_by_ref();
                    Poll::Pending
                }
            })
            .await;
            Ok(())
        })
    }

    const OBSERVATIONS: usize = 2048;
    let source = nominal_from_args(crate::call::FunctionArgumentView::from_slice(&[
        Value::Tensor(Tensor::new(vec![3.; OBSERVATIONS], vec![OBSERVATIONS, 1]).unwrap()),
        Value::StringArray(
            StringArray::new(vec!["unused".into(), "😀".into()], vec![1, 2]).unwrap(),
        ),
        Value::Tensor(Tensor::new(vec![1., 3.], vec![1, 2]).unwrap()),
    ]))
    .unwrap();
    let ledger = ManagedHostEffectLedger::new(1024 * 1024);
    let cancellation = CancellationSource::new();
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new().with_cpu_task_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
        yield_once,
    )))
    .with_service_ports(
        RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
    )
    .with_cancellation_token(cancellation.token());
    let mut observed_destination = false;
    let result = {
        let mut operation = std::pin::pin!(nominal_droplevels(
            Some(runtime),
            source.clone(),
            crate::builtins::common::test_support::builtin_arguments(vec![]),
        ));
        block_on(poll_fn(|cx| {
            let progress = operation.as_mut().poll(cx);
            if progress.is_pending()
                && ledger.snapshot().live_claimed_bytes >= (OBSERVATIONS * 8) as u64
            {
                observed_destination = true;
                cancellation.cancel(CancellationReason::User);
            }
            progress
        }))
    };
    assert!(
        observed_destination,
        "cancellation must interrupt real admitted work"
    );
    assert!(crate::runtime_error::error_has_control_cancellation_origin(
        &result.expect_err("the new nominal value must not publish after cancellation"),
    ));
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    let Value::Object(original) = &source else {
        panic!("source nominal alias")
    };
    assert!(
        matches!(original.property("Categories"), Some(Value::StringArray(dictionary))
        if dictionary.data().len() == 2 && dictionary.data().iter()
            .all(|label| !label.text_ref().unwrap().has_retained_claim()))
    );
    assert!(
        matches!(original.property("Codes"), Some(Value::Tensor(codes))
        if codes.shape() == [OBSERVATIONS, 1] && codes.as_f64_slice().unwrap()[0] == 2.)
    );
}

#[test]
fn table_methods_preserve_typed_variable_and_return_updated_value() {
    let values = Value::Tensor(
        Tensor::new_integer(
            IntegerStorage::U64(vec![u64::MAX - 1, u64::MAX]),
            vec![2, 1],
        )
        .expect("typed column"),
    );
    let table = block_on(table_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            values,
            Value::from("VariableNames"),
            Value::Cell(CellArray::new(vec![Value::from("Count")], 1, 1).expect("name")),
        ]),
    ))
    .expect("table");
    let row_times = crate::builtins::duration::duration_object_from_days_tensor(
        None,
        Tensor::new(vec![0.0, 1.0], vec![2, 1]).unwrap(),
        "hh:mm:ss",
    )
    .unwrap();
    let timetable = block_on(timetable_builtin(vec![
        row_times,
        Value::Tensor(
            Tensor::new_integer(
                IntegerStorage::U64(vec![u64::MAX - 1, u64::MAX]),
                vec![2, 1],
            )
            .unwrap(),
        ),
        Value::from("VariableNames"),
        Value::Cell(CellArray::new(vec![Value::from("Count")], 1, 1).unwrap()),
    ]))
    .unwrap();
    for receiver in [table.clone(), timetable] {
        let Value::Object(object) = &receiver else {
            panic!("tabular receiver")
        };
        for name in ["subsref", "subsasgn", "uplus", "uminus"] {
            let (method, _) =
                crate::class_registry::lookup_method(object.class_name(), &name.into())
                    .expect("registered tabular method");
            let expected_class = if matches!(name, "subsref" | "subsasgn") {
                "table"
            } else {
                object.class_name().display_name()
            };
            assert_eq!(method.function_name, format!("{expected_class}.{name}"));
            let bound =
                crate::class_registry::lookup_bound_method(object.class_name(), &name.into())
                    .expect("exact registered tabular callable");
            assert_eq!(bound.callable.display_name().unwrap(), method.function_name);
        }
        for (name, expected) in [
            ("uplus", vec![u64::MAX - 1, u64::MAX]),
            ("uminus", vec![0, 0]),
        ] {
            let transformed = block_on(
                crate::builtins::introspection::call_bound_method::call_bound_method_builtin(
                    None,
                    receiver.clone(),
                    name.into(),
                    Value::from(""),
                    crate::builtins::common::test_support::builtin_arguments(vec![]),
                ),
            )
            .expect("bound unary method");
            let dotted = block_on(
                crate::object::dispatch::call_method_or_member_index_named_with_outputs(
                    receiver.clone(),
                    name.into(),
                    vec![],
                    1,
                    None,
                ),
            )
            .expect("zero-argument dotted unary method")
            .try_into_single()
            .expect("one unary result");
            assert_eq!(dotted.value(), transformed.value());
            // The VM's ReadSubscriptPath route calls the owning table.subsref
            // with both steps, not the direct method/member dispatcher above.
            let path = crate::object::indexing::ObjectSubscriptPath::new(
                crate::object::indexing::ObjectSubscript::dotted_invoke(name, vec![]).into(),
            )
            .unwrap();
            let through_protocol = block_on(table_subsref(
                None,
                receiver.clone(),
                path.to_standard_substruct_value().unwrap(),
            ))
            .expect("full dotted subscript path selects the declared unary method");
            assert_eq!(through_protocol.value(), transformed.value());
            let selected = block_on(transformed.with_owned_async(|value| {
                crate::builtins::introspection::call_bound_method::call_bound_method_builtin(
                    None,
                    value,
                    "subsref".into(),
                    Value::from(""),
                    crate::builtins::common::test_support::builtin_arguments(vec![member("Count")]),
                )
            }))
            .expect("bound indexing after unary operation");
            let Value::Tensor(column) = selected.value() else {
                panic!("typed unary column")
            };
            assert_eq!(
                column.integer_storage(),
                Some(&IntegerStorage::U64(expected))
            );
        }
    }
    let selected =
        block_on(table_subsref(None, table.clone(), member("Count"))).expect("read variable");
    let dynamic = |selector: Value| {
        use crate::object::indexing::{ObjectSubscript, ObjectSubscriptPath};
        let step = ObjectSubscript::dynamic_member(None, &selector).unwrap();
        let path = ObjectSubscriptPath::single(step)
            .to_standard_substruct_value()
            .unwrap();
        block_on(table_subsref(None, table.clone(), path))
    };
    assert_eq!(dynamic(Value::Num(1.)).unwrap().value(), selected.value());
    let invalid = Value::Cell(CellArray::new(vec![Value::from("Count")], 1, 1).unwrap());
    let Err(error) = dynamic(invalid) else {
        panic!("cell is not a single column name")
    };
    assert!(error.message().contains("Dot subscripting"));
    let Value::Tensor(selected) = selected.value() else {
        panic!("expected numeric column");
    };
    assert_eq!(
        selected.integer_storage(),
        Some(&IntegerStorage::U64(vec![u64::MAX - 1, u64::MAX]))
    );

    let replacement = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![1, 2]), vec![2, 1]).expect("replacement"),
    );
    let updated = block_on(table_subsasgn(
        None,
        table.clone(),
        member("Count"),
        replacement,
    ))
    .expect("replace variable");
    let original = block_on(table_subsref(None, table, member("Count"))).expect("original read");
    let modified = updated
        .with_owned(|value| block_on(table_subsref(None, value, member("Count"))))
        .expect("updated read");
    let Value::Tensor(original) = original.value() else {
        panic!("expected original column");
    };
    let Value::Tensor(modified) = modified.value() else {
        panic!("expected updated column");
    };
    assert_eq!(
        original.integer_storage(),
        Some(&IntegerStorage::U64(vec![u64::MAX - 1, u64::MAX]))
    );
    assert_eq!(
        modified.integer_storage(),
        Some(&IntegerStorage::U64(vec![1, 2]))
    );
}

#[test]
fn dictionary_methods_compare_wide_keys_and_keep_original_value() {
    let large_key = Value::Int(IntValue::U64(9_007_199_254_740_993));
    let dictionary = block_on(dictionary_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            large_key.clone(),
            Value::Int(IntValue::U64(u64::MAX)),
        ]),
    ))
    .expect("dictionary");
    let selected = block_on(dictionary_subsref(
        None,
        dictionary.clone(),
        key(large_key.clone()),
    ))
    .expect("lookup");
    assert_eq!(selected, Value::Int(IntValue::U64(u64::MAX)));
    let updated = block_on(dictionary_subsasgn(
        None,
        dictionary.clone(),
        key(large_key.clone()),
        Value::Int(IntValue::U64(3)),
    ))
    .expect("replace");
    assert_eq!(
        block_on(dictionary_subsref(None, dictionary, key(large_key.clone()))).expect("original"),
        Value::Int(IntValue::U64(u64::MAX)),
    );
    assert_eq!(
        updated
            .with_owned(|value| block_on(dictionary_subsref(None, value, key(large_key))))
            .expect("updated"),
        Value::Int(IntValue::U64(3)),
    );
}

#[test]
fn method_receivers_reject_wrong_class_and_invalid_path() {
    let wrong = Value::Num(1.0);
    let valid_path = member("Count");
    assert!(block_on(table_subsref(None, wrong.clone(), valid_path.clone())).is_err());
    assert!(block_on(dictionary_subsref(None, wrong.clone(), valid_path.clone())).is_err());
    assert!(block_on(table_subsasgn(
        None,
        wrong.clone(),
        valid_path.clone(),
        Value::Num(2.0)
    ))
    .is_err());
    assert!(block_on(dictionary_subsasgn(
        None,
        wrong,
        valid_path,
        Value::Num(2.0)
    ))
    .is_err());

    let dictionary = block_on(dictionary_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .expect("empty dictionary");
    assert!(block_on(dictionary_subsref(None, dictionary, Value::Num(1.0))).is_err());
}
