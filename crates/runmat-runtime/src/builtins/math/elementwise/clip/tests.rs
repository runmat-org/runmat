use super::*;
use futures::executor::block_on;
use runmat_value::{IntValue, IntegerStorage, NumericDType, SparseTensor, Tensor};

fn unclaimed_object_metadata_bytes(value: &Value) -> u64 {
    let Value::Object(object) = value else {
        panic!("object metadata fixture")
    };
    let quote = object.unclaimed_metadata_quote().unwrap();
    crate::context::host_allocation::HostAllocationPlan::retained_exact_output_bytes(
        u64::try_from(quote.requested_bytes).unwrap(),
        quote.retained_claims,
    )
    .unwrap()
}

fn ordinal_fixture(source: Value, ordinal: bool) -> Value {
    let args = [
        source,
        Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap()),
        Value::StringArray(
            runmat_value::StringArray::new(
                vec!["small".into(), "medium".into(), "large".into()],
                vec![1, 3],
            )
            .unwrap(),
        ),
        Value::from("Ordinal"),
        Value::Bool(ordinal),
    ];
    crate::builtins::table::categorical_from_args(crate::call::FunctionArgumentView::from_slice(
        &args,
    ))
    .unwrap()
}

fn stored_double_scalar(number: f64) -> Value {
    Value::Tensor(Tensor::new(vec![number], vec![1, 1]).unwrap())
}

#[test]
fn clip_respects_output_count_of_the_selected_invocation() {
    use crate::builtins::common::test_support::builtin_arguments;
    use crate::context::RuntimeContext;
    use crate::output_count::push_output_count;
    use std::rc::Rc;

    let make_runtime =
        || RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let selected = make_runtime();
    let foreign = make_runtime();
    let args = || builtin_arguments(vec![Value::Num(8.0), Value::Num(0.0), Value::Num(5.0)]);

    let _selected = selected.enter();
    for (requested, foreign_requested) in [(0, 2), (1, 2), (2, 1)] {
        let _count = push_output_count(Some(requested)).unwrap();
        let _foreign = foreign.enter();
        let _count = push_output_count(Some(foreign_requested)).unwrap();
        let result = block_on(clip_builtin(Some(selected.clone()), args()));
        if requested == 2 {
            assert_eq!(
                result.unwrap_err().identifier(),
                Some("RunMat:clip:InvalidInput")
            );
        } else {
            assert_eq!(result.unwrap().value(), &Value::Num(5.0));
        }
    }
}

#[test]
fn categorical_clip_preserves_dictionary_missing_values_and_ordinal_semantics() {
    let x = ordinal_fixture(
        Value::Tensor(Tensor::new(vec![1.0, f64::NAN, 3.0, 1.0], vec![2, 2]).unwrap()),
        true,
    );
    let upper = ordinal_fixture(Value::Num(3.0), true);
    let positive_infinity = stored_double_scalar(f64::INFINITY);
    let negative_infinity = stored_double_scalar(f64::NEG_INFINITY);
    let medium = ordinal_fixture(Value::Num(2.0), true);
    for (lower, upper, expected) in [
        (Value::from("medium"), &upper, [2.0, 3.0, 2.0]),
        (
            Value::CharArray(runmat_value::CharArray::new_row("medium")),
            &upper,
            [2.0, 3.0, 2.0],
        ),
        (medium.clone(), &upper, [2.0, 3.0, 2.0]),
        (Value::from("medium"), &positive_infinity, [2.0, 3.0, 2.0]),
        (negative_infinity.clone(), &medium, [1.0, 2.0, 1.0]),
    ] {
        let output = block_on(evaluate(None, &x, &lower, upper)).unwrap();
        let Value::Object(output) = output.value() else {
            panic!("categorical result")
        };
        let Value::Tensor(codes) = output.property("Codes").unwrap() else {
            panic!("codes")
        };
        assert_eq!(codes.shape(), &[2, 2]);
        let codes = codes.materialize_f64();
        assert_eq!(codes[0], expected[0]);
        assert!(codes[1].is_nan());
        assert_eq!(&codes[2..], &expected[1..]);
        let Value::Object(input) = &x else {
            unreachable!()
        };
        for field in ["Categories", "Ordinal", "Protected"] {
            assert_eq!(output.property(field), input.property(field));
        }
    }
    assert!(block_on(evaluate(None, &x, &Value::from("absent"), &upper)).is_err());
    assert!(block_on(evaluate(None, &x, &positive_infinity, &upper)).is_err());
    assert!(block_on(evaluate(None, &x, &medium, &negative_infinity)).is_err());
    let nominal = ordinal_fixture(Value::Num(2.0), false);
    assert!(block_on(evaluate(
        None,
        &nominal,
        &Value::from("small"),
        &Value::from("large")
    ))
    .is_err());
    assert!(block_on(evaluate(
        None,
        &x,
        &Value::from("large"),
        &Value::from("small")
    ))
    .is_err());
}

#[test]
fn categorical_text_bound_arrays_use_bounded_managed_code_storage() {
    use crate::context::{
        host_effect::ManagedHostEffectLedger, RuntimeContext, RuntimeServicePorts,
    };
    use std::rc::Rc;
    let x = ordinal_fixture(
        Value::Tensor(Tensor::new(vec![1.0, 1.0, 3.0, 3.0], vec![2, 2]).unwrap()),
        true,
    );
    let lower = Value::StringArray(
        runmat_value::StringArray::new(vec!["small".into(), "medium".into()], vec![1, 2]).unwrap(),
    );
    let ledger = ManagedHostEffectLedger::new(1024 * 1024);
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
    let before = ledger.snapshot().live_reserved_bytes;
    let source_alias = x.clone();
    let source_metadata = unclaimed_object_metadata_bytes(&x);
    assert!(source_metadata > 0);
    let result = block_on(evaluate(Some(&runtime), &x, &lower, &Value::from("medium"))).unwrap();
    let Value::Object(object) = result.value() else {
        panic!("categorical")
    };
    let Value::Tensor(codes) = object.property("Codes").unwrap() else {
        panic!("codes")
    };
    assert_eq!(codes.materialize_f64(), [1.0, 1.0, 2.0, 2.0]);
    assert!(ledger.snapshot().live_reserved_bytes > before + source_metadata);
    drop(result);
    // Replacement admits the original immutable class/key owners in place;
    // these aliases still own that physical metadata after the output retires.
    assert_eq!(
        ledger.snapshot().live_reserved_bytes,
        before + source_metadata
    );
    drop(x);
    assert_eq!(
        ledger.snapshot().live_reserved_bytes,
        before + source_metadata
    );
    drop(source_alias);
    drop(lower);
    assert_eq!(ledger.snapshot().live_reserved_bytes, before);
}

#[test]
fn default_tabular_clipping_reuses_exact_field_owners_under_finite_admission() {
    use crate::context::{
        host_effect::ManagedHostEffectLedger, RuntimeContext, RuntimeServicePorts,
    };
    use std::rc::Rc;
    let date = |values: Vec<f64>| {
        let rows = values.len();
        crate::builtins::datetime::datetime_object_from_serial_tensor(
            None,
            Tensor::new(values, vec![rows, 1]).unwrap(),
            "yyyy-MM-dd",
        )
        .unwrap()
    };
    let source_table = || {
        crate::builtins::table::table_from_columns(
            vec!["Count".into(), "Date".into(), "Label".into()],
            vec![
                Value::Tensor(
                    Tensor::new_integer(IntegerStorage::U64(vec![1, u64::MAX]), vec![2, 1])
                        .unwrap(),
                ),
                date(vec![1.0, 9.0]),
                Value::StringArray(
                    runmat_value::StringArray::new(vec!["keep".into(), "both".into()], vec![2, 1])
                        .unwrap(),
                ),
            ],
        )
        .unwrap()
    };
    let x = source_table();
    let lower = crate::builtins::table::table_from_columns(
        vec!["Date".into(), "Count".into()],
        vec![date(vec![2.0]), Value::Int(IntValue::U64(2))],
    )
    .unwrap();
    // This scalar's retained unit axes would exceed the managed budget if
    // copied into all three broadcast plans instead of using inline Inf.
    let infinity = Tensor::new(vec![f64::INFINITY], vec![1; 32 * 1024]).unwrap();
    assert_eq!(infinity.shape().len(), 32 * 1024);
    let upper = crate::builtins::table::table_from_columns(
        vec!["Count".into(), "Date".into()],
        vec![
            Value::Int(IntValue::U64(u64::MAX - 1)),
            Value::Tensor(infinity),
        ],
    )
    .unwrap();
    let ledger = ManagedHostEffectLedger::new(1024 * 1024);
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
    let result = block_on(crate::builtins::table::clip_tabular(
        Some(&runtime),
        &x,
        &lower,
        &upper,
        crate::call::FunctionArgumentView::from_slice(&[]),
    ))
    .unwrap();
    let Value::Object(object) = result.value() else {
        panic!("table")
    };
    let vars = crate::builtins::table::table_variables_ref(object)
        .unwrap()
        .unwrap();
    let Value::Tensor(count) = vars.fields.get("Count").unwrap() else {
        panic!("count")
    };
    assert_eq!(
        count.integer_storage(),
        Some(&IntegerStorage::U64(vec![2, u64::MAX - 1]))
    );
    let Value::Object(date) = vars.fields.get("Date").unwrap() else {
        panic!("date")
    };
    let Value::Tensor(date) = date
        .property(runmat_builtins::DATETIME_SERIAL_PROPERTY)
        .unwrap()
    else {
        panic!("serial")
    };
    assert_eq!(date.shape(), &[2, 1]);
    assert_eq!(date.materialize_f64(), [2.0, 9.0]);
    let Value::Object(original) = &x else {
        unreachable!()
    };
    assert_eq!(
        object.property("Properties"),
        original.property("Properties")
    );
    {
        let ordinary =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let ordinary_source = source_table();
        let options = [Value::from("DataVariables"), Value::from("Date")];
        let clip = |runtime, source, lower| {
            block_on(crate::builtins::table::clip_tabular(
                Some(runtime),
                source,
                lower,
                &upper,
                crate::call::FunctionArgumentView::from_slice(&options),
            ))
        };
        let Value::Object(lower_object) = &lower else {
            panic!("lower table");
        };
        let lower_vars = crate::builtins::table::table_variables_ref(lower_object)
            .unwrap()
            .unwrap();
        // Only the second bound variable is malformed. The first column
        // still reports height one. Selecting Date does not excuse this
        // invalid bound table; valid extra Count columns are accepted.
        let mut malformed = runmat_value::UnboundedObjectBuilder::new("table");
        malformed.insert(
            "__table_variables".into(),
            Value::Struct(runmat_value::StructValue::from_fields_unbounded([
                (
                    "Date".into(),
                    lower_vars.fields.get("Date").unwrap().clone(),
                ),
                (
                    "Count".into(),
                    Value::Tensor(Tensor::new(vec![0.0, 1.0], vec![2, 1]).unwrap()),
                ),
            ])),
        );
        let malformed = Value::Object(malformed.finish());
        let source_vars = crate::builtins::table::table_variables_ref(original)
            .unwrap()
            .unwrap();
        // The earlier finite replacement promoted the live source's metadata.
        // Give the ordinary path independent owners rather than asking it to
        // edit storage already claimed by the managed ledger.
        let runtime_results =
            [(&ordinary, &ordinary_source), (&runtime, &x)].map(|(runtime, source)| {
                let selected = clip(runtime, source, &lower).unwrap();
                let Value::Object(selected) = selected.value() else {
                    panic!("selected table");
                };
                let selected = crate::builtins::table::table_variables_ref(selected)
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    selected.fields.get("Count"),
                    source_vars.fields.get("Count")
                );
                assert_eq!(selected.fields.get("Date"), vars.fields.get("Date"));

                clip(runtime, source, &malformed).unwrap_err()
            });
        assert_eq!(
            runtime_results[0].identifier(),
            runtime_results[1].identifier()
        );
        assert_eq!(runtime_results[0].message(), runtime_results[1].message());
        assert!(runtime_results[0]
            .message()
            .contains("one-row bound variable"));
    }
    assert!(ledger.snapshot().live_reserved_bytes > 0);
    drop(result);
    drop(x);
    drop(lower);
    drop(upper);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn finite_table_replacement_selectors_borrow_names_and_retain_native_columns() {
    use crate::context::{
        host_effect::ManagedHostEffectLedger, RuntimeContext, RuntimeServicePorts,
    };
    use runmat_value::{CellArray, CharArray, LogicalArray, StringArray};
    use std::rc::Rc;
    let x = crate::builtins::table::table_from_columns(
        vec![
            "Count".into(),
            "Measure".into(),
            "Label".into(),
            "Count_clipped".into(),
        ],
        vec![
            Value::Tensor(
                Tensor::new_integer(IntegerStorage::U64(vec![1, u64::MAX]), vec![2, 1]).unwrap(),
            ),
            Value::Tensor(Tensor::from_f32(vec![-1.0, 3.0], vec![2, 1]).unwrap()),
            Value::StringArray(
                StringArray::new(vec!["keep".into(), "both".into()], vec![2, 1]).unwrap(),
            ),
            Value::Tensor(Tensor::new(vec![10., 20.], vec![2, 1]).unwrap()),
        ],
    )
    .unwrap();
    let mut vartype = runmat_value::UnboundedObjectBuilder::with_property_capacity("vartype", 1);
    vartype.insert(
        "Type".into(),
        Value::CharArray(CharArray::new_row("uint64")),
    );
    let ledger = ManagedHostEffectLedger::new(1024 * 1024);
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
    {
        let ordinary =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let column_name = "Måling";
        let selected_names = [column_name, "B", "C", "D"];
        let all_names = [column_name, "B", "C", "D", "Keep"];
        let characters = || {
            let units = column_name.chars().collect::<Vec<_>>();
            let count = units.len();
            Value::CharArray(CharArray::from_unicode_scalars(units, count, 1).unwrap())
        };
        let string_names = || {
            Value::StringArray(
                StringArray::new(
                    selected_names.iter().map(|name| (*name).into()).collect(),
                    vec![2, 2],
                )
                .unwrap(),
            )
        };
        let cell_names = || {
            let names = std::iter::once(characters())
                .chain(
                    selected_names[1..]
                        .iter()
                        .map(|name| Value::CharArray(CharArray::new_row(name))),
                )
                .collect();
            Value::Cell(CellArray::new(names, 2, 2).unwrap())
        };
        for selected_runtime in [&ordinary, &runtime] {
            // Give each policy its own source so a managed result cannot
            // affect the ordinary path through shared retained metadata.
            let table = crate::builtins::table::table_from_columns(
                all_names.iter().map(|name| (*name).into()).collect(),
                all_names
                    .iter()
                    .map(|_| Value::Tensor(Tensor::new(vec![-1., 9.], vec![2, 1]).unwrap()))
                    .collect(),
            )
            .unwrap();
            let apply = |selector| {
                let args = [Value::from("DataVariables"), selector];
                block_on(crate::builtins::table::clip_tabular(
                    Some(selected_runtime),
                    &table,
                    &Value::Num(0.),
                    &Value::Num(5.),
                    crate::call::FunctionArgumentView::from_slice(&args),
                ))
            };
            for (selector, expected_count) in
                [(characters(), 1), (string_names(), 4), (cell_names(), 4)]
            {
                let result = apply(selector).unwrap();
                let Value::Object(output) = result.value() else {
                    panic!("selected table");
                };
                let columns = crate::builtins::table::table_variables_ref(output)
                    .unwrap()
                    .unwrap();
                for (index, name) in all_names.iter().enumerate() {
                    let Some(Value::Tensor(column)) = columns.fields.get(name) else {
                        panic!("expected column {name}");
                    };
                    assert_eq!(
                        column.materialize_f64(),
                        if index < expected_count {
                            [0., 5.]
                        } else {
                            [-1., 9.]
                        },
                        "{name}"
                    );
                }
            }
            assert!(apply(Value::Tensor(
                Tensor::new(vec![1., 2., 3., 4.], vec![2, 2]).unwrap()
            ))
            .is_err());
            assert!(apply(Value::LogicalArray(
                LogicalArray::new(vec![1, 1, 1, 1], vec![2, 2]).unwrap()
            ))
            .is_err());
        }
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }
    // Empty selections retain the original record and metadata. Neither
    // replacement nor append needs a separately admitted output record.
    for selector in [
        Value::Bool(false),
        Value::LogicalArray(LogicalArray::new(vec![], vec![0, 0]).unwrap()),
        Value::StringArray(StringArray::new(vec![], vec![0, 0]).unwrap()),
        Value::Tensor(Tensor::new_integer(IntegerStorage::U64(vec![]), vec![0, 0]).unwrap()),
        Value::function_handle("ischar".into()),
        crate::builtins::strings::core::compat::literal_pattern_in_context(
            None,
            crate::builtins::strings::common::TextInput::Borrowed("NoSuchVariable"),
        )
        .unwrap(),
    ] {
        let selector_metadata = if let Value::FunctionHandle(handle) = &selector {
            // Selecting the repeatable predicate promotes this original name
            // owner. Both selector and options aliases retain its claim.
            let name = handle.clone().into_text_owner();
            assert!(!name.has_retained_claim());
            crate::context::host_allocation::HostAllocationPlan::retained_exact_output_bytes(
                u64::try_from(
                    runmat_value::Utf8Text::requested_bytes_for_capacity(name.capacity()).unwrap(),
                )
                .unwrap(),
                usize::from(name.capacity() != 0),
            )
            .unwrap()
        } else {
            0
        };
        for replace in [true, false] {
            let options = [
                Value::from("DataVariables"),
                selector.clone(),
                Value::from("ReplaceValues"),
                Value::Bool(replace),
            ];
            let result = block_on(crate::builtins::table::clip_tabular(
                Some(&runtime),
                &x,
                &Value::Num(2.),
                &Value::Num(4.),
                crate::call::FunctionArgumentView::from_slice(&options),
            ))
            .unwrap();
            assert_eq!(result.value(), &x);
            assert_eq!(ledger.snapshot().live_reserved_bytes, selector_metadata);
            drop(result);
            drop(options);
            assert_eq!(ledger.snapshot().live_reserved_bytes, selector_metadata);
        }
        drop(selector);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }
    let empty_table = |height| {
        block_on(crate::builtins::table::builtins::array2table_builtin(
            None,
            Value::Tensor(Tensor::new(vec![], vec![height, 0]).unwrap()),
            crate::builtins::common::test_support::builtin_arguments(vec![]),
        ))
        .unwrap()
    };
    let empty_bound = empty_table(1);
    let empty_input = empty_table(4);
    let unchanged = block_on(crate::builtins::table::clip_tabular(
        Some(&runtime),
        &empty_input,
        &Value::Num(0.),
        &Value::Num(1.),
        crate::call::FunctionArgumentView::from_slice(&[]),
    ))
    .unwrap();
    let Value::Object(empty_output) = unchanged.value() else {
        panic!("empty-width table")
    };
    assert_eq!(
        crate::builtins::table::table_height(empty_output).unwrap(),
        4
    );
    assert_eq!(
        crate::builtins::table::table_width(empty_output).unwrap(),
        0
    );
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    drop(unchanged);
    for managed in [false, true] {
        for append in [false, true] {
            let options = if append {
                vec![Value::from("ReplaceValues"), Value::Bool(false)]
            } else {
                vec![]
            };
            let result = block_on(crate::builtins::table::clip_tabular(
                managed.then_some(&runtime),
                &x,
                &empty_bound,
                &empty_bound,
                crate::call::FunctionArgumentView::from_slice(&options),
            ))
            .unwrap();
            assert_eq!(result.value(), &x);
            assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
            drop(result);
        }
    }
    for height in [0, 2] {
        assert!(block_on(crate::builtins::table::clip_tabular(
            Some(&runtime),
            &x,
            &empty_table(height),
            &Value::Num(4.),
            crate::call::FunctionArgumentView::from_slice(&[]),
        ))
        .is_err());
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }
    let literal_count = block_on(crate::builtins::strings::core::pattern::pattern_builtin(
        Some(runtime.clone()),
        Value::CharArray(CharArray::new_row("Count")),
    ))
    .unwrap();
    let selectors = [
        Value::from("Count"),
        Value::CharArray(CharArray::new_row("Count")),
        Value::StringArray(StringArray::new(vec!["Count".into()], vec![1, 1]).unwrap()),
        Value::Cell(
            runmat_value::CellArray::new(vec![Value::CharArray(CharArray::new_row("Count"))], 1, 1)
                .unwrap(),
        ),
        Value::Int(IntValue::U64(1)),
        Value::Tensor(Tensor::new_integer(IntegerStorage::I64(vec![1]), vec![1, 1]).unwrap()),
        Value::Bool(true),
        Value::LogicalArray(LogicalArray::new(vec![1], vec![1, 1]).unwrap()),
        Value::Object(vartype.finish()),
        literal_count,
        crate::builtins::strings::core::compat::pattern_object_in_context(None, "Count").unwrap(),
    ];
    for selector in selectors {
        let options = [
            Value::from("DataVariables"),
            selector,
            Value::from("ReplaceValues"),
            Value::LogicalArray(LogicalArray::new(vec![1], vec![1, 1]).unwrap()),
        ];
        let result = block_on(crate::builtins::table::clip_tabular(
            Some(&runtime),
            &x,
            &Value::Num(2.0),
            &Value::Int(IntValue::U64(u64::MAX - 1)),
            crate::call::FunctionArgumentView::from_slice(&options),
        ))
        .unwrap();
        let Value::Object(output) = result.value() else {
            panic!("table")
        };
        let columns = crate::builtins::table::table_variables_ref(output)
            .unwrap()
            .unwrap();
        let Value::Tensor(count) = columns.fields.get("Count").unwrap() else {
            panic!("count")
        };
        assert_eq!(
            count.integer_storage(),
            Some(&IntegerStorage::U64(vec![2, u64::MAX - 1]))
        );
        let Value::Tensor(measure) = columns.fields.get("Measure").unwrap() else {
            panic!("measure")
        };
        assert_eq!(measure.numeric_dtype(), NumericDType::F32);
        assert_eq!(measure.materialize_f64(), [-1.0, 3.0]);
        let Value::Object(input) = &x else {
            unreachable!()
        };
        assert_eq!(output.property("Properties"), input.property("Properties"));
    }
    let predicate = [
        Value::from("DataVariables"),
        Value::function_handle("isnumeric".into()),
    ];
    let result = block_on(crate::builtins::table::clip_tabular(
        Some(&runtime),
        &x,
        &Value::Num(2.0),
        &Value::Num(4.0),
        crate::call::FunctionArgumentView::from_slice(&predicate),
    ))
    .unwrap();
    let Value::Object(output) = result.value() else {
        panic!("table")
    };
    let columns = crate::builtins::table::table_variables_ref(output)
        .unwrap()
        .unwrap();
    let Value::Tensor(measure) = columns.fields.get("Measure").unwrap() else {
        panic!("measure")
    };
    assert_eq!(measure.materialize_f64(), [2.0, 3.0]);
    drop(result);
    drop(predicate);
    let append = [
        Value::from("ReplaceValues"),
        Value::Bool(false),
        Value::from("DataVariables"),
        Value::from("Count"),
    ];
    let appended = block_on(crate::builtins::table::clip_tabular(
        Some(&runtime),
        &x,
        &Value::Num(2.),
        &Value::Num(4.),
        crate::call::FunctionArgumentView::from_slice(&append),
    ))
    .unwrap();
    let Value::Object(output) = appended.value() else {
        panic!("appended table")
    };
    let columns = crate::builtins::table::table_variables_ref(output)
        .unwrap()
        .unwrap();
    assert_eq!(
        columns.fields.keys().collect::<Vec<_>>(),
        [
            "Count",
            "Measure",
            "Label",
            "Count_clipped",
            "Count_clipped_2"
        ]
    );
    let Some(Value::Tensor(original)) = columns.fields.get("Count") else {
        panic!("original")
    };
    assert_eq!(
        original.integer_storage(),
        Some(&IntegerStorage::U64(vec![1, u64::MAX]))
    );
    let Some(Value::Tensor(clipped)) = columns.fields.get("Count_clipped_2") else {
        panic!("clipped")
    };
    assert_eq!(
        clipped.integer_storage(),
        Some(&IntegerStorage::U64(vec![2, 4]))
    );
    let Some(Value::Struct(props)) = output.property("Properties") else {
        panic!("metadata")
    };
    assert_eq!(
        output.property("Properties"),
        output.property("__table_properties")
    );
    // No variable has a unit or description, so both lists stay `{}`
    // (table.html "Properties": cell arrays of character vectors).
    for field in ["VariableUnits", "VariableDescriptions"] {
        let Some(Value::Cell(values)) = props.fields.get(field) else {
            panic!("variable metadata")
        };
        assert!(values.data().is_empty(), "{field}");
    }
    drop(appended);
    drop(append);
    let times = crate::builtins::duration::duration_object_from_days_tensor(
        None,
        Tensor::new(vec![0., 1.], vec![2, 1]).unwrap(),
        "hh:mm:ss",
    )
    .unwrap();
    let timetable = block_on(crate::builtins::table::builtins::timetable_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            times.clone(),
            Value::Tensor(Tensor::new(vec![-1., 9.], vec![2, 1]).unwrap()),
            Value::from("VariableNames"),
            Value::StringArray(StringArray::new(vec!["Count".into()], vec![1, 1]).unwrap()),
        ]),
    ))
    .unwrap();
    let append = [Value::from("ReplaceValues"), Value::Bool(false)];
    let appended = block_on(crate::builtins::table::clip_tabular(
        Some(&runtime),
        &timetable,
        &Value::Num(0.),
        &Value::Num(5.),
        crate::call::FunctionArgumentView::from_slice(&append),
    ))
    .unwrap();
    let Value::Object(output) = appended.value() else {
        panic!("timetable")
    };
    assert!(output.is_class(runmat_types::standard::TIMETABLE));
    let Some(Value::Struct(props)) = output.property("Properties") else {
        panic!("properties")
    };
    assert_eq!(props.fields.get("RowTimes"), Some(&times));
    assert_eq!(
        output.property("Properties"),
        output.property("__table_properties")
    );
    drop(appended);
    drop(timetable);
    drop(times);
    drop(append);
    {
        // The input handle retains its admitted name until it is dropped.
        let nonlogical = [
            Value::from("DataVariables"),
            Value::function_handle("numel".into()),
        ];
        let error = block_on(crate::builtins::table::clip_tabular(
            Some(&runtime),
            &x,
            &Value::Num(2.0),
            &Value::Num(4.0),
            crate::call::FunctionArgumentView::from_slice(&nonlogical),
        ))
        .expect_err("a numeric predicate result is not a logical scalar");
        assert!(error
            .message()
            .contains("predicate must return one logical scalar"));
    }
    drop(x);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn integer_vartype_clips_only_integer_columns_in_table_and_timetable() {
    use crate::context::{
        host_effect::ManagedHostEffectLedger, RuntimeContext, RuntimeServicePorts,
    };
    use runmat_value::{LogicalArray, StringArray};
    use std::rc::Rc;

    let ordinary = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let ledger = ManagedHostEffectLedger::new(1024 * 1024);
    let managed = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
    let names = ["Signed", "Count", "Measure", "Flag"];
    let times = crate::builtins::duration::duration_object_from_days_tensor(
        None,
        Tensor::new(vec![0., 1.], vec![2, 1]).unwrap(),
        "hh:mm:ss",
    )
    .unwrap();
    let bound = |signed, count| {
        crate::builtins::table::table_from_columns(
            vec!["Signed".into(), "Count".into()],
            vec![
                Value::Int(IntValue::I16(signed)),
                Value::Int(IntValue::U64(count)),
            ],
        )
        .unwrap()
    };
    for runtime in [&ordinary, &managed] {
        let selector = block_on(crate::builtins::table::builtins::vartype_builtin(
            Some(runtime.clone()),
            Value::from("integer"),
        ))
        .unwrap();
        for timetable in [false, true] {
            // Give each policy independent storage; managed execution may
            // adopt backing still owned by the source and its metadata.
            let columns = vec![
                Value::Tensor(
                    Tensor::new_integer(IntegerStorage::I16(vec![-9, 9]), vec![2, 1]).unwrap(),
                ),
                Value::Tensor(
                    Tensor::new_integer(
                        IntegerStorage::U64(vec![u64::MAX - 3, u64::MAX]),
                        vec![2, 1],
                    )
                    .unwrap(),
                ),
                Value::Tensor(Tensor::from_f32(vec![-9., 9.], vec![2, 1]).unwrap()),
                Value::LogicalArray(LogicalArray::new(vec![0, 1], vec![2, 1]).unwrap()),
            ];
            let input = if timetable {
                let args = std::iter::once(times.clone())
                    .chain(columns)
                    .chain([
                        Value::from("VariableNames"),
                        Value::StringArray(
                            StringArray::new(
                                names.into_iter().map(Into::into).collect(),
                                vec![1, names.len()],
                            )
                            .unwrap(),
                        ),
                    ])
                    .collect();
                block_on(crate::builtins::table::builtins::timetable_builtin(
                    None,
                    crate::builtins::common::test_support::builtin_arguments(args),
                ))
                .unwrap()
            } else {
                crate::builtins::table::table_from_columns(
                    names.into_iter().map(str::to_owned).collect(),
                    columns,
                )
                .unwrap()
            };
            let Value::Object(source) = &input else {
                panic!("tabular source");
            };
            let source_columns = crate::builtins::table::table_variables_ref(source)
                .unwrap()
                .unwrap();
            for replace in [true, false] {
                let args = [
                    input.clone(),
                    bound(-3, u64::MAX - 2),
                    bound(4, u64::MAX - 1),
                    Value::from("DataVariables"),
                    selector.clone(),
                    Value::from("ReplaceValues"),
                    Value::Bool(replace),
                ];
                let result = block_on(crate::call_builtin_sequence_async_with_outputs_in_context(
                    runtime, "clip", &args, 1,
                ))
                .unwrap();
                let [Value::Object(output)] = result.as_slice() else {
                    panic!("one tabular clip result");
                };
                assert_eq!(output.class_name(), source.class_name());
                let columns = crate::builtins::table::table_variables_ref(output)
                    .unwrap()
                    .unwrap();
                assert_eq!(columns.fields.len(), if replace { 4 } else { 6 });
                for name in names {
                    if !replace || matches!(name, "Measure" | "Flag") {
                        assert_eq!(columns.fields[name], source_columns.fields[name], "{name}");
                    }
                }
                for (name, expected) in [
                    (
                        if replace { "Signed" } else { "Signed_clipped" },
                        IntegerStorage::I16(vec![-3, 4]),
                    ),
                    (
                        if replace { "Count" } else { "Count_clipped" },
                        IntegerStorage::U64(vec![u64::MAX - 2, u64::MAX - 1]),
                    ),
                ] {
                    let Some(Value::Tensor(column)) = columns.fields.get(name) else {
                        panic!("missing selected column {name}");
                    };
                    assert_eq!(column.integer_storage(), Some(&expected), "{name}");
                }
                if timetable {
                    let Some(Value::Struct(properties)) = output.property("Properties") else {
                        panic!("timetable properties");
                    };
                    assert_eq!(properties.fields.get("RowTimes"), Some(&times));
                }
            }
        }
    }
    drop(times);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn finite_clip_uses_the_documented_composed_decimal_selector() {
    use crate::context::{
        host_effect::ManagedHostEffectLedger, RuntimeContext, RuntimeServicePorts,
    };
    use std::rc::Rc;

    let ledger = ManagedHostEffectLedger::new(1 << 20);
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
    let digits = block_on(crate::call_builtin_async_in_context(
        &runtime,
        "digitsPattern",
        &[Value::Num(1.)],
    ))
    .unwrap();
    let pattern = block_on(
        crate::object::dispatch::call_rhs_object_operator_method_ordered_in_context(
            &runtime,
            Value::from("Var"),
            digits.value().clone(),
            "plus",
        ),
    )
    .expect("managed ordered Pattern overload");
    let alternatives = block_on(crate::call_builtin_async_in_context(
        &runtime,
        "regexpPattern",
        &[Value::string(r"Var1|Var٢|Var12|Mean\|SD|Rate\.1")],
    ))
    .expect("managed regex-backed Pattern value");
    let authored_alternation = block_on(
        crate::object::dispatch::call_rhs_object_operator_method_ordered_in_context(
            &runtime,
            Value::from("RateX1"),
            alternatives.value().clone(),
            "or",
        ),
    )
    .expect("managed Pattern alternation with typed regexpPattern");
    let wildcard = block_on(crate::call_builtin_async_in_context(
        &runtime,
        "regexpPattern",
        &[Value::string("Var.??suffix")],
    ))
    .unwrap();
    let no_newline = block_on(crate::call_builtin_async_in_context(
        &runtime,
        "regexpPattern",
        &[
            Value::string("Var.??suffix"),
            Value::from("DotExceptNewline"),
            Value::Bool(true),
        ],
    ))
    .unwrap();

    let names = [
        "Var1",
        "Var٢",
        "Var𝟞",
        "Var²",
        "Var12",
        "XVar3",
        "Var1suffix",
        "Var\nsuffix",
        "Varsuffix",
        "Mean|SD",
        "Rate.1",
        "RateX1",
        "var7",
        "prefix\nvar7\nsuffix",
    ];
    let make_input = || {
        crate::builtins::table::table_from_columns(
            names.iter().map(|name| (*name).to_owned()).collect(),
            names
                .iter()
                .map(|_| Value::Tensor(Tensor::new(vec![-1., 9.], vec![2, 1]).unwrap()))
                .collect(),
        )
        .unwrap()
    };
    let input_table = make_input();
    let input_metadata = unclaimed_object_metadata_bytes(&input_table);
    for (pattern, selected) in [
        (pattern.value(), &["Var1", "Var٢", "Var𝟞"][..]),
        (
            alternatives.value(),
            &["Var1", "Var٢", "Var12", "Mean|SD", "Rate.1"][..],
        ),
        (
            authored_alternation.value(),
            &["Var1", "Var٢", "Var12", "Mean|SD", "Rate.1", "RateX1"][..],
        ),
        (
            wildcard.value(),
            &["Var1suffix", "Var\nsuffix", "Varsuffix"][..],
        ),
        (no_newline.value(), &["Var1suffix", "Varsuffix"][..]),
    ] {
        let result = block_on(crate::call_builtin_async_in_context(
            &runtime,
            "clip",
            &[
                input_table.clone(),
                Value::Num(0.),
                Value::Num(5.),
                Value::from("DataVariables"),
                pattern.clone(),
            ],
        ))
        .expect("managed clip using a finite whole-name Pattern");
        let Value::Object(table) = result.value() else {
            panic!("table")
        };
        let columns = crate::builtins::table::table_variables_ref(table)
            .unwrap()
            .unwrap();
        for name in names {
            let Some(Value::Tensor(column)) = columns.fields.get(name) else {
                panic!("numeric column {name}")
            };
            assert_eq!(
                column.materialize_f64(),
                if selected.contains(&name) {
                    [0., 5.]
                } else {
                    [-1., 9.]
                },
                "{name}"
            );
        }
    }
    let make_general = |runtime: &RuntimeContext| {
        block_on(crate::call_builtin_async_in_context(
            runtime,
            "regexpPattern",
            &[Value::string("Var[0-9]+")],
        ))
        .unwrap()
    };
    {
        // The general form uses the ordinary regex owner. Test through the
        // registered builtin and ensure it matches an entire variable name.
        let ordinary =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let general = make_general(&ordinary);
        let result = block_on(crate::call_builtin_async_in_context(
            &ordinary,
            "clip",
            &[
                make_input(),
                Value::Num(0.),
                Value::Num(5.),
                Value::from("ReplaceValues"),
                Value::Num(0.),
                Value::from("DataVariables"),
                general.value().clone(),
            ],
        ))
        .unwrap();
        let Value::Object(table) = result.value() else {
            panic!("ordinary clip table")
        };
        let columns = crate::builtins::table::table_variables_ref(table)
            .unwrap()
            .unwrap();
        assert_eq!(columns.fields.len(), names.len() + 2);
        for suffix_name in ["Var1_clipped", "Var12_clipped"] {
            let Some(Value::Tensor(column)) = columns.fields.get(suffix_name) else {
                panic!("missing clipped column {suffix_name}")
            };
            assert_eq!(column.materialize_f64(), [0., 5.]);
        }

        let options = block_on(crate::call_builtin_async_in_context(
            &ordinary,
            "regexpPattern",
            &[
                Value::from("^ var [0-9] + $ # trailing free-spacing comment"),
                Value::from("IgnoreCase"),
                Value::Bool(true),
                Value::from("FreeSpacing"),
                Value::Bool(true),
                Value::from("Anchors"),
                Value::from("line"),
            ],
        ))
        .unwrap();
        let options = block_on(
            crate::object::dispatch::call_rhs_object_operator_method_ordered_in_context(
                &ordinary,
                Value::from("Mean|SD"),
                options.value().clone(),
                "or",
            ),
        )
        .expect("ordinary Pattern alternation keeps authored regex options scoped");
        let result = block_on(crate::call_builtin_async_in_context(
            &ordinary,
            "clip",
            &[
                make_input(),
                Value::Num(0.),
                Value::Num(5.),
                Value::from("ReplaceValues"),
                Value::Bool(false),
                Value::from("DataVariables"),
                options.value().clone(),
            ],
        ))
        .unwrap();
        let Value::Object(table) = result.value() else {
            panic!("ordinary clip table")
        };
        let columns = crate::builtins::table::table_variables_ref(table)
            .unwrap()
            .unwrap();
        assert_eq!(columns.fields.len(), names.len() + 4);
        for name in [
            "Var1_clipped",
            "Var12_clipped",
            "Mean|SD_clipped",
            "var7_clipped",
        ] {
            let Some(Value::Tensor(value)) = columns.fields.get(name) else {
                panic!("missing whole-name match {name}")
            };
            assert_eq!(value.materialize_f64(), [0., 5.]);
        }
    }
    // A general regular expression compiles through the shared regex owner,
    // funded by the finite session, and matches whole variable names.
    let general = make_general(&runtime);
    let options = [Value::from("DataVariables"), general.value().clone()];
    let live_before = ledger.snapshot().live_reserved_bytes;
    let result = block_on(crate::builtins::table::clip_tabular(
        Some(&runtime),
        &input_table,
        &Value::Num(0.),
        &Value::Num(5.),
        crate::call::FunctionArgumentView::from_slice(&options),
    ))
    .expect("a general regex compiles in the finite session");
    {
        let Value::Object(table) = result.value() else {
            panic!("table")
        };
        let columns = crate::builtins::table::table_variables_ref(table)
            .unwrap()
            .unwrap();
        for name in names {
            let Some(Value::Tensor(column)) = columns.fields.get(name) else {
                panic!("numeric column {name}")
            };
            let selected = matches!(name, "Var1" | "Var12");
            assert_eq!(
                column.materialize_f64(),
                if selected { [0., 5.] } else { [-1., 9.] },
                "{name}"
            );
        }
    }
    drop(result);
    // The compiled expression's scratch peak retires with the call.
    assert_eq!(ledger.snapshot().live_reserved_bytes, live_before);
    drop(options);
    drop(general);
    drop(no_newline);
    drop(wildcard);
    drop(authored_alternation);
    drop(alternatives);
    drop(pattern);
    drop(digits);
    // Replacement admits the source's immutable class and property keys.
    // The input still owns those shared claims after the result is dropped.
    assert_eq!(ledger.snapshot().live_reserved_bytes, input_metadata);
    drop(input_table);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn temporal_clipping_preserves_format_shape_and_missing_components() {
    use runmat_types::{ForeignAffinity, ForeignLifetime, ForeignOwnership, ForeignTypeIdentity};
    use runmat_value::{ForeignRef, ForeignResourceKey, UnboundedObjectBuilder};

    for datetime in [false, true] {
        let make = |data: Vec<f64>, shape: Vec<usize>, format: &str| {
            let tensor = Tensor::new(data, shape).unwrap();
            if datetime {
                crate::builtins::datetime::datetime_object_from_serial_tensor(None, tensor, format)
                    .unwrap()
            } else {
                crate::builtins::duration::duration_object_from_days_tensor(None, tensor, format)
                    .unwrap()
            }
        };
        let x = make(vec![1.0, f64::NAN, 5.0, 9.0], vec![2, 2], "original-format");
        let lower = make(vec![2.0, 6.0], vec![1, 2], "bound-format");
        let upper = make(vec![7.0], vec![1, 1], "other-format");
        let output = block_on(evaluate(None, &x, &lower, &upper)).unwrap();
        let Value::Object(output) = output.value() else {
            panic!("temporal result")
        };
        let field = if datetime {
            runmat_builtins::DATETIME_SERIAL_PROPERTY
        } else {
            runmat_builtins::DURATION_DAYS_PROPERTY
        };
        let Value::Tensor(data) = output.property(field).unwrap() else {
            panic!("component")
        };
        assert_eq!(data.shape(), &[2, 2]);
        let data = data.materialize_f64();
        assert_eq!(data[0], 2.0);
        assert!(data[1].is_nan());
        assert_eq!(&data[2..], &[6.0, 7.0]);
        let Value::Object(original) = &x else {
            unreachable!()
        };
        assert_eq!(output.property("Format"), original.property("Format"));
        let mut lookalike = UnboundedObjectBuilder::new(original.class_name().display_name());
        lookalike.insert(field.to_owned(), Value::Num(3.0));
        let native = Value::Object(lookalike.finish().with_foreign_host_control(
            ForeignRef::detached(
                ForeignResourceKey {
                    host_identity: "clip.native.fixture".into(),
                    handle: 1,
                    generation: 1,
                },
                ForeignTypeIdentity {
                    family: "clip.fixture".into(),
                    name: "TemporalLookalike".into(),
                    version: 1,
                },
                ForeignOwnership::Shared,
                ForeignAffinity::OriginProcess,
                ForeignLifetime::Persistent,
            ),
        ));
        for (input, lower, upper) in [
            (&native, &lower, &upper),
            (&x, &native, &upper),
            (&x, &lower, &native),
        ] {
            let error = block_on(evaluate(None, input, lower, upper)).unwrap_err();
            assert!(error
                .message()
                .contains("built-in datetime or duration storage"));
        }
        for invalid in [
            Value::Num(0.0),
            stored_double_scalar(0.0),
            stored_double_scalar(f64::NAN),
            Value::Tensor(Tensor::new(vec![f64::NEG_INFINITY; 2], vec![1, 2]).unwrap()),
            Value::Tensor(Tensor::from_f32(vec![f32::NEG_INFINITY], vec![1, 1]).unwrap()),
        ] {
            assert!(block_on(evaluate(None, &x, &invalid, &upper)).is_err());
        }
        let upper_only = block_on(evaluate(
            None,
            &x,
            &stored_double_scalar(f64::NEG_INFINITY),
            &upper,
        ))
        .unwrap();
        let Value::Object(upper_only) = upper_only.value() else {
            panic!("temporal result")
        };
        let Value::Tensor(data) = upper_only.property(field).unwrap() else {
            panic!("component")
        };
        assert_eq!(data.shape(), &[2, 2]);
        let data = data.materialize_f64();
        assert_eq!(data[0], 1.0);
        assert!(data[1].is_nan());
        assert_eq!(&data[2..], &[5.0, 7.0]);
    }
}

#[test]
fn datetime_clip_refuses_zone_labels_without_an_instant_owner_on_any_operand() {
    fn date(serial: f64, zone: Option<Value>) -> Value {
        let value = crate::builtins::datetime::datetime_object_from_serial_tensor(
            None,
            Tensor::new(vec![serial], vec![1, 1]).unwrap(),
            "yyyy-MM-dd",
        )
        .unwrap();
        let Value::Object(object) = value else {
            panic!("datetime")
        };
        let mut object = object
            .into_unbounded_builder()
            .expect("ordinary datetime fixture");
        if let Some(zone) = zone {
            object.insert("TimeZone".into(), zone);
        }
        Value::Object(object.finish())
    }
    for position in 0..3 {
        let mut inputs = [date(3., None), date(3., None), date(3., None)];
        inputs[position] = date(3., Some(Value::from("UTC")));
        let error = block_on(evaluate(None, &inputs[0], &inputs[1], &inputs[2])).unwrap_err();
        assert!(error.to_string().contains("absolute-instant"));
        assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
    }
    // Both 01:30 instants during the New York fall-back have the same civil
    // serial and zone label. Equal labels cannot make a bare serial safe.
    let fall_back = chrono::NaiveDate::from_ymd_opt(2024, 11, 3)
        .unwrap()
        .and_hms_opt(1, 30, 0)
        .unwrap();
    let serial = crate::builtins::datetime::datenum_from_naive(fall_back);
    let ambiguous = date(serial, Some(Value::from("America/New_York")));
    let error = block_on(evaluate(None, &ambiguous, &ambiguous, &ambiguous)).unwrap_err();
    assert!(error.to_string().contains("absolute-instant"));
    assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);

    for zone in [
        Value::from(""),
        Value::CharArray(runmat_value::CharArray::new_row("")),
        Value::StringArray(runmat_value::StringArray::new(vec!["".into()], vec![1, 1]).unwrap()),
    ] {
        let input = date(3., Some(zone));
        let output = block_on(evaluate(
            None,
            &input,
            &Value::Num(f64::NEG_INFINITY),
            &Value::Num(f64::INFINITY),
        ))
        .unwrap();
        let Value::Object(original) = &input else {
            panic!("input")
        };
        let Value::Object(output) = output.value() else {
            panic!("output")
        };
        assert_eq!(output.property("TimeZone"), original.property("TimeZone"));
    }
}

#[test]
fn zoned_clip_uses_exact_instants_and_keeps_input_geometry_and_metadata() {
    use crate::context::{
        host_effect::ManagedHostEffectLedger, RuntimeContext, RuntimeServicePorts,
    };
    use runmat_value::zoned_datetime::ZonedArray;
    use std::rc::Rc;
    let ledger = ManagedHostEffectLedger::new(1024 * 1024);
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
    let make = |runtime: &RuntimeContext, values, shape, zone, format| {
        block_on(crate::call_builtin_async_in_context(
            runtime,
            "datetime",
            &[
                Value::Tensor(Tensor::new(values, shape).unwrap()),
                Value::from("ConvertFrom"),
                Value::from("posixtime"),
                Value::from("TimeZone"),
                Value::from(zone),
                Value::from("Format"),
                Value::from(format),
            ],
        ))
        .unwrap()
    };
    let input_seconds = [-1.25, f64::NAN, 1e-9, 11.];
    let shape = [2, 2, 1];
    let format = "yyyy-MM-dd HH:mm:ss.SSSSSSSSS Z";
    let x = make(
        &runtime,
        input_seconds.to_vec(),
        shape.to_vec(),
        "-08:00",
        format,
    );
    let lower = make(
        &runtime,
        vec![0., 2e-9],
        vec![1, 2],
        "+05:30",
        "dd-MMM-yyyy",
    );
    let upper = make(&runtime, vec![5.], vec![1, 1], "UTC", "dd-MMM-yyyy");
    let output = block_on(evaluate(
        Some(&runtime),
        x.value(),
        lower.value(),
        upper.value(),
    ))
    .unwrap();
    let Value::Object(object) = output.value() else {
        panic!("datetime result");
    };
    let Value::Object(input) = x.value() else {
        panic!("datetime input");
    };
    let values = ZonedArray::from_object(object).unwrap().unwrap();
    assert_eq!(values.shape(), &[2, 2, 1]);
    assert_eq!(values.zone(), "-08:00");
    assert_eq!(object.property("Format"), input.property("Format"));
    assert_eq!(
        crate::builtins::common::shape::value_dimensions_borrowed(output.value())
            .unwrap()
            .as_slice(),
        &[2, 2, 1]
    );
    assert_eq!(
        (0..4)
            .map(|i| values.at(i).unwrap().map(|instant| instant.parts()))
            .collect::<Vec<_>>(),
        [Some((0, 0)), None, Some((0, 2)), Some((5, 0))]
    );
    let open = block_on(evaluate(
        Some(&runtime),
        x.value(),
        &Value::Num(f64::NEG_INFINITY),
        &Value::Num(f64::INFINITY),
    ))
    .unwrap();
    let Value::Object(open_values) = open.value() else {
        panic!("open result");
    };
    let open_values = ZonedArray::from_object(open_values).unwrap().unwrap();
    assert_eq!(
        open_values.at(0).unwrap().unwrap().parts(),
        (-2, 750_000_000)
    );
    let error = block_on(evaluate(
        Some(&runtime),
        x.value(),
        &Value::Num(f64::INFINITY),
        upper.value(),
    ))
    .unwrap_err();
    assert!(error.message().contains("open lower bound"));

    // Construct ordinary civil bounds through the public datetime builtin.
    // The fixed offset crosses the epoch without a serial-date round trip.
    let before_civil = ledger.snapshot().live_reserved_bytes;
    {
        let civil = |fields: &[f64], zone: &str| {
            let mut arguments = fields.iter().copied().map(Value::Num).collect::<Vec<_>>();
            arguments.extend([Value::from("TimeZone"), Value::from(zone)]);
            block_on(crate::call_builtin_async_in_context(
                &runtime, "datetime", &arguments,
            ))
        };
        let midnight = civil(&[1970., 1., 1.], "+05:30").unwrap();
        let Value::Object(midnight) = midnight.value() else {
            panic!("fixed-offset civil datetime");
        };
        assert_eq!(
            midnight.property("Format"),
            Some(&Value::from("dd-MMM-yyyy"))
        );
        assert_eq!(
            ZonedArray::from_object(midnight)
                .unwrap()
                .unwrap()
                .at(0)
                .unwrap()
                .unwrap()
                .parts(),
            (-19_800, 0),
        );
        let civil_lower = civil(&[1970., 1., 1., 1., 0., 0., 0.000001], "+01:00").unwrap();
        let civil_upper = civil(&[1970., 1., 1., 0., 0., 0.5], "UTC").unwrap();
        let clipped = block_on(crate::call_builtin_async_in_context(
            &runtime,
            "clip",
            &[
                x.value().clone(),
                civil_lower.value().clone(),
                civil_upper.value().clone(),
            ],
        ))
        .unwrap();
        let Value::Object(clipped) = clipped.value() else {
            panic!("zoned result");
        };
        let values = ZonedArray::from_object(clipped).unwrap().unwrap();
        assert_eq!(values.shape(), &shape);
        assert_eq!(values.zone(), "-08:00");
        assert_eq!(clipped.property("Format"), input.property("Format"));
        assert_eq!(
            (0..4)
                .map(|index| values.at(index).unwrap().map(|instant| instant.parts()))
                .collect::<Vec<_>>(),
            [Some((0, 1)), None, Some((0, 1)), Some((0, 500_000_000))],
        );
        // An ambiguous fall-back local time is a valid datetime (MATLAB
        // resolves it rather than erroring); only invalid fields fail.
        assert!(civil(&[2024., 11., 3., 1., 30., 0.], "America/New_York").is_ok());
        assert!(civil(&[1970., 1., 1., 0., 0., 0.5, 0.], "UTC").is_err());
        assert!(civil(&[1970., 1., 1., 1e16, 0., 0.], "UTC").is_err());
    }
    assert_eq!(ledger.snapshot().live_reserved_bytes, before_civil);

    // These two New York timestamps share the same local 01:30 label. Only
    // the earlier instant needs to move up to the UTC lower bound.
    let before_fold = ledger.snapshot().live_reserved_bytes;
    let fold = make(
        &runtime,
        vec![1_730_611_800.25, 1_730_615_400.5, 1_730_615_402., f64::NAN],
        shape.to_vec(),
        "America/New_York",
        format,
    );
    let lower_fold = make(&runtime, vec![1_730_615_400.25], vec![1, 1], "UTC", format);
    let upper_fold = make(&runtime, vec![1_730_615_401.], vec![1, 1], "+02:00", format);
    let clipped_fold = block_on(evaluate(
        Some(&runtime),
        fold.value(),
        lower_fold.value(),
        upper_fold.value(),
    ))
    .unwrap();
    let Value::Object(clipped_fold_object) = clipped_fold.value() else {
        panic!("named datetime");
    };
    let fold_values = ZonedArray::from_object(clipped_fold_object)
        .unwrap()
        .unwrap();
    assert_eq!(fold_values.zone(), "America/New_York");
    assert_eq!(fold_values.shape(), &shape);
    assert_eq!(
        clipped_fold_object.property("Format"),
        object.property("Format")
    );
    assert_eq!(
        (0..4)
            .map(|i| fold_values.at(i).unwrap().map(|instant| instant.parts()))
            .collect::<Vec<_>>(),
        [
            Some((1_730_615_400, 250_000_000)),
            Some((1_730_615_400, 500_000_000)),
            Some((1_730_615_401, 0)),
            None,
        ]
    );
    {
        let _active = runtime.enter();
        let refusal = crate::builtins::datetime::datetime_string_array(clipped_fold.value())
            .expect_err("finite variable-length formatting is not admitted");
        assert_eq!(
            refusal.identifier(),
            Some("RunMat:datetime:ZoneDisplayAllocation")
        );
    }
    let outside_named_range = (jiff::Timestamp::MAX.as_second() + 1) as f64;
    let far_bound = make(
        &runtime,
        vec![outside_named_range],
        vec![1, 1],
        "UTC",
        format,
    );
    let error = block_on(evaluate(
        Some(&runtime),
        fold.value(),
        far_bound.value(),
        &Value::Num(f64::INFINITY),
    ))
    .unwrap_err();
    assert!(error.message().contains("supported calendar range"));
    drop(far_bound);
    drop(clipped_fold);
    drop(upper_fold);
    drop(lower_fold);
    drop(fold);
    assert_eq!(ledger.snapshot().live_reserved_bytes, before_fold);

    let ordinary = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let make_table = |name: &str, mut inputs: Vec<Value>| {
        inputs.extend([Value::from("VariableNames"), Value::from("Date")]);
        block_on(crate::call_builtin_async_in_context(
            &ordinary, name, &inputs,
        ))
        .unwrap()
    };
    {
        use crate::builtins::table::{
            clip_tabular, select_rows, table_height, table_variables_ref, timetable_row_times,
        };
        let times = crate::builtins::duration::duration_object_from_days_tensor(
            None,
            Tensor::new(vec![0.0, 1.0], vec![2, 1]).unwrap(),
            "hh:mm:ss",
        )
        .unwrap();
        let input = make(
            &ordinary,
            input_seconds.to_vec(),
            shape.to_vec(),
            "-08:00",
            format,
        );
        let table = make_table("table", vec![input.value().clone()]);
        let timetable = make_table("timetable", vec![times.clone(), input.value().clone()]);
        let lower_table = make_table("table", vec![lower.value().clone()]);
        let upper_table = make_table("table", vec![upper.value().clone()]);
        for runtime in [None, Some(&runtime)] {
            for (source, expected_times) in [(&table, None), (&timetable, Some(&times))] {
                let Value::Object(source_object) = source.value() else {
                    panic!("tabular input")
                };
                assert_eq!(table_height(source_object).unwrap(), 2);
                for append in [false, true] {
                    let options = [Value::from("ReplaceValues"), Value::Bool(false)];
                    let options = if append { options.as_slice() } else { &[] };
                    let result = block_on(clip_tabular(
                        runtime,
                        source.value(),
                        lower_table.value(),
                        upper_table.value(),
                        crate::call::FunctionArgumentView::from_slice(options),
                    ))
                    .unwrap();
                    let Value::Object(result) = result.value() else {
                        panic!("clipped table")
                    };
                    assert_eq!(table_height(result).unwrap(), 2);
                    assert_eq!(
                        timetable_row_times(result).unwrap().as_ref(),
                        expected_times
                    );
                    let vars = table_variables_ref(result).unwrap().unwrap();
                    assert_eq!(vars.fields.len(), if append { 2 } else { 1 });
                    let column = if append { "Date_clipped" } else { "Date" };
                    assert_eq!(vars.fields.get(column), Some(output.value()));
                    if append {
                        assert_eq!(vars.fields.get("Date"), Some(input.value()));
                    }
                }
            }
        }
        assert!(select_rows(x.value(), &[0]).is_err());
        let error = block_on(crate::call_builtin_async_in_context(
            &ordinary,
            "timetable",
            &[
                x.value().clone(),
                Value::Tensor(Tensor::new(vec![0., 1.], vec![2, 1]).unwrap()),
            ],
        ))
        .expect_err("a datetime matrix cannot supply one row time per row");
        assert!(
            error.message().contains("RowTimes must be a 2-by-1 vector"),
            "unexpected RowTimes diagnostic: {error:?}"
        );

        // Row times need one instant per row; the matrix above remains a
        // data variable. Use the two distinct instants of the New York fold.
        let zoned_row_times = make(
            &ordinary,
            vec![1_730_611_800.25, 1_730_615_400.5],
            vec![2, 1],
            "America/New_York",
            format,
        );
        let zoned_axis = make_table(
            "timetable",
            vec![
                zoned_row_times.value().clone(),
                Value::Tensor(Tensor::new(vec![0., 1.], vec![2, 1]).unwrap()),
            ],
        );
        let Value::Object(zoned_axis) = zoned_axis.value() else {
            panic!("expected a timetable with zoned row times");
        };
        assert_eq!(table_height(zoned_axis).unwrap(), 2);
        assert_eq!(
            timetable_row_times(zoned_axis).unwrap().as_ref(),
            Some(zoned_row_times.value())
        );
    }
    drop(open);
    drop(output);
    drop(upper);
    drop(lower);
    drop(x);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn temporal_clip_uses_exact_managed_object_replacement_and_releases_claims() {
    use crate::context::{
        host_effect::ManagedHostEffectLedger, RuntimeContext, RuntimeServicePorts,
    };
    use std::rc::Rc;
    let ledger = ManagedHostEffectLedger::new(1024 * 1024);
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
    let x = crate::builtins::duration::duration_object_from_days_tensor(
        None,
        Tensor::new(vec![-2.0, 3.0], vec![2, 1]).unwrap(),
        "hh:mm",
    )
    .unwrap();
    let lower = crate::builtins::duration::duration_object_from_days_tensor(
        None,
        Tensor::new(vec![0.0], vec![1, 1]).unwrap(),
        "hh:mm",
    )
    .unwrap();
    let before = ledger.snapshot().live_reserved_bytes;
    let source_alias = x.clone();
    let source_metadata = unclaimed_object_metadata_bytes(&x);
    assert!(source_metadata > 0);
    let result = block_on(evaluate(
        Some(&runtime),
        &x,
        &lower,
        &Value::Num(f64::INFINITY),
    ))
    .unwrap();
    assert!(ledger.snapshot().live_reserved_bytes > before + source_metadata);
    drop(result);
    assert_eq!(
        ledger.snapshot().live_reserved_bytes,
        before + source_metadata
    );
    drop(x);
    assert_eq!(
        ledger.snapshot().live_reserved_bytes,
        before + source_metadata
    );
    drop(source_alias);
    drop(lower);
    assert_eq!(ledger.snapshot().live_reserved_bytes, before);
}

#[test]
fn host_clip_preserves_missing_values_and_broadcasts_bounds_without_expansion() {
    let x =
        Value::Tensor(Tensor::new(vec![1.0, 3.0, 7.0, 1.0, f64::NAN, 7.0], vec![3, 2]).unwrap());
    let lower = Value::Tensor(Tensor::new(vec![2.0, 4.0], vec![1, 2]).unwrap());
    let output = block_on(numeric::evaluate(None, &x, &lower, &Value::Num(6.0))).unwrap();
    let Value::Tensor(output) = output else {
        panic!("matrix")
    };
    assert_eq!(output.shape(), &[3, 2]);
    let values = output.materialize_f64();
    assert_eq!(&values[..4], &[2.0, 3.0, 6.0, 4.0]);
    assert!(values[4].is_nan());
    assert_eq!(values[5], 6.0);
    assert!(block_on(numeric::evaluate(
        None,
        &Value::Num(1.0),
        &lower,
        &Value::Num(6.0)
    ))
    .is_err());
    for (lo, hi) in [(2.0, 1.0), (f64::NAN, 1.0), (0.0, f64::NAN)] {
        assert!(block_on(numeric::evaluate(
            None,
            &x,
            &Value::Num(lo),
            &Value::Num(hi)
        ))
        .is_err());
    }
    use crate::context::{
        host_effect::ManagedHostEffectLedger, RuntimeContext, RuntimeServicePorts,
    };
    use std::rc::Rc;
    for managed in [false, true] {
        let ledger = ManagedHostEffectLedger::new(1024 * 1024);
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(
                    RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
                );
        let runtime = managed.then_some(&runtime);
        for input in [
            Tensor::new(
                vec![
                    f64::NEG_INFINITY,
                    f64::from_bits(0x7ff8_0000_0000_0001),
                    -0.,
                    f64::INFINITY,
                ],
                vec![2, 2],
            )
            .unwrap(),
            Tensor::from_f32(
                vec![
                    f32::NEG_INFINITY,
                    f32::from_bits(0x7fc0_0001),
                    -0.,
                    f32::INFINITY,
                ],
                vec![2, 2],
            )
            .unwrap(),
        ] {
            let dtype = input.numeric_dtype();
            let input = Value::Tensor(input);
            let Value::Tensor(output) = block_on(numeric::evaluate(
                runtime,
                &input,
                &Value::Num(-1.),
                &Value::Num(1.),
            ))
            .unwrap() else {
                panic!("bounded tensor")
            };
            assert_eq!(output.numeric_dtype(), dtype);
            assert_eq!(output.shape(), &[2, 2]);
            let values = output.materialize_f64();
            assert_eq!(values[0], -1.);
            assert!(values[1].is_nan());
            assert_eq!(values[2].to_bits(), (-0f64).to_bits());
            assert_eq!(values[3], 1.);
            if dtype == NumericDType::F32 {
                assert_eq!(output.as_f32_slice().unwrap()[1].to_bits(), 0x7fc0_0001);
            } else {
                assert_eq!(values[1].to_bits(), 0x7ff8_0000_0000_0001);
            }
            drop(output);
            assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
        }

        let matrix = Value::Tensor(
            Tensor::new(vec![-3.0, 1.0, 9.0, -3.0, f64::NAN, 9.0], vec![3, 2]).unwrap(),
        );
        let sparse_row = Value::SparseTensor(
            SparseTensor::new_f32(1, 2, vec![0, 0, 1], vec![0], vec![2.0]).unwrap(),
        );
        let sparse_column = Value::SparseTensor(
            SparseTensor::new(3, 1, vec![0, 3], vec![0, 1, 2], vec![5.0, 4.0, 6.0]).unwrap(),
        );
        let result = block_on(evaluate(runtime, &matrix, &sparse_row, &sparse_column)).unwrap();
        let Value::Tensor(output) = result.value() else {
            panic!("dense bounded matrix")
        };
        assert_eq!(output.shape(), &[3, 2]);
        assert_eq!(output.numeric_dtype(), NumericDType::F64);
        let values = output.materialize_f64();
        assert_eq!(&values[..4], &[0.0, 1.0, 6.0, 2.0]);
        assert!(values[4].is_nan());
        assert_eq!(values[5], 6.0);
        assert_eq!(ledger.snapshot().live_reserved_bytes > 0, managed);
        drop(result);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

        let base = (1u64 << 53) + 1;
        let pages = Value::Tensor(
            Tensor::new_integer(
                IntegerStorage::U64(vec![base + 3, 1, base + 5, 4, base, base + 3, 1, base]),
                vec![2, 2, 2],
            )
            .unwrap(),
        );
        let sparse_plane = Value::SparseTensor(
            SparseTensor::new_integer(
                2,
                2,
                vec![0, 1, 2],
                vec![1, 0],
                IntegerStorage::U64(vec![base + 1, base + 2]),
            )
            .unwrap(),
        );
        let result = block_on(evaluate(runtime, &pages, &Value::Num(0.0), &sparse_plane)).unwrap();
        let Value::Tensor(output) = result.value() else {
            panic!("dense bounded integer pages")
        };
        assert_eq!(output.shape(), &[2, 2, 2]);
        assert_eq!(
            output.integer_storage(),
            Some(&IntegerStorage::U64(vec![
                0,
                1,
                base + 2,
                0,
                0,
                base + 1,
                1,
                0
            ]))
        );
        drop(result);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

        for (column_end, rows, expected) in [(0, vec![], 0.0), (1, vec![0], 1.0)] {
            let bound = Value::SparseTensor(
                SparseTensor::new_logical(1, 1, vec![0, column_end], rows).unwrap(),
            );
            let result = block_on(evaluate(
                runtime,
                &Value::Num(7.0),
                &Value::Num(f64::NEG_INFINITY),
                &bound,
            ))
            .unwrap();
            assert_eq!(result.value(), &Value::Num(expected));
        }
        let empty = Value::Tensor(Tensor::from_f32(vec![], vec![0, 2]).unwrap());
        let no_rows = Value::SparseTensor(
            SparseTensor::new(0, 2, vec![0, 0, 0], Vec::<usize>::new(), vec![]).unwrap(),
        );
        let result = block_on(evaluate(runtime, &empty, &no_rows, &Value::Num(1.0))).unwrap();
        let Value::Tensor(output) = result.value() else {
            panic!("dense empty tensor")
        };
        assert_eq!(output.shape(), &[0, 2]);
        assert_eq!(output.numeric_dtype(), NumericDType::F32);
        drop(result);

        let nan_bound = Value::SparseTensor(
            SparseTensor::new(1, 1, vec![0, 1], vec![0], vec![f64::NAN]).unwrap(),
        );
        for (lower, upper) in [
            (&Value::Num(1.0), &sparse_row),
            (&nan_bound, &sparse_column),
        ] {
            let error = block_on(evaluate(runtime, &matrix, lower, upper)).unwrap_err();
            assert_eq!(error.identifier(), Some("RunMat:clip:InvalidInput"));
        }
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }
}

#[test]
fn clipping_keeps_wide_integer_values_and_native_single_and_logical_classes() {
    let base = (1u64 << 53) + 1;
    let input = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![base, u64::MAX]), vec![2, 1]).unwrap(),
    );
    let result = block_on(numeric::evaluate(
        None,
        &input,
        &Value::Int(IntValue::U64(base + 1)),
        &Value::Int(IntValue::U64(u64::MAX - 1)),
    ))
    .unwrap();
    let Value::Tensor(result) = result else {
        panic!("uint64 tensor")
    };
    assert_eq!(
        result.integer_storage(),
        Some(&IntegerStorage::U64(vec![base + 1, u64::MAX - 1]))
    );
    let x = Value::Tensor(Tensor::from_f32(vec![-1.0, 2.0], vec![1, 2]).unwrap());
    let Value::Tensor(output) = block_on(numeric::evaluate(
        None,
        &x,
        &Value::Num(0.0),
        &Value::Num(1.0),
    ))
    .unwrap() else {
        panic!("single")
    };
    assert_eq!(output.numeric_dtype(), NumericDType::F32);
    assert_eq!(output.materialize_f64(), vec![0.0, 1.0]);
    assert_eq!(
        block_on(numeric::evaluate(
            None,
            &Value::Bool(true),
            &Value::Bool(false),
            &Value::Bool(false)
        ))
        .unwrap(),
        Value::Bool(false)
    );
    let empty = Value::Tensor(Tensor::from_f32(vec![], vec![0, 3]).unwrap());
    let Value::Tensor(output) = block_on(numeric::evaluate(
        None,
        &empty,
        &Value::Num(f64::NEG_INFINITY),
        &Value::Num(f64::INFINITY),
    ))
    .unwrap() else {
        panic!("empty")
    };
    assert_eq!(output.shape(), &[0, 3]);
    assert_eq!(output.numeric_dtype(), NumericDType::F32);
}

#[test]
fn clipping_preserves_each_native_integer_class_without_float_payload_conversion() {
    for (input, expected) in [
        (
            IntegerStorage::I8(vec![-3, 2, 9]),
            IntegerStorage::I8(vec![1, 2, 5]),
        ),
        (
            IntegerStorage::I16(vec![-3, 2, 9]),
            IntegerStorage::I16(vec![1, 2, 5]),
        ),
        (
            IntegerStorage::I32(vec![-3, 2, 9]),
            IntegerStorage::I32(vec![1, 2, 5]),
        ),
        (
            IntegerStorage::I64(vec![-3, 2, 9]),
            IntegerStorage::I64(vec![1, 2, 5]),
        ),
        (
            IntegerStorage::U8(vec![0, 2, 9]),
            IntegerStorage::U8(vec![1, 2, 5]),
        ),
        (
            IntegerStorage::U16(vec![0, 2, 9]),
            IntegerStorage::U16(vec![1, 2, 5]),
        ),
        (
            IntegerStorage::U32(vec![0, 2, 9]),
            IntegerStorage::U32(vec![1, 2, 5]),
        ),
        (
            IntegerStorage::U64(vec![0, 2, 9]),
            IntegerStorage::U64(vec![1, 2, 5]),
        ),
    ] {
        let x = Value::Tensor(Tensor::new_integer(input, vec![1, 3]).unwrap());
        let Value::Tensor(output) = block_on(numeric::evaluate(
            None,
            &x,
            &Value::Num(1.0),
            &Value::Num(5.0),
        ))
        .unwrap() else {
            panic!("native integer")
        };
        assert_eq!(output.integer_storage(), Some(&expected));
        assert_eq!(output.shape(), &[1, 3]);
    }
}

struct Finite(crate::context::host_effect::ManagedHostEffectLedger);
impl crate::context::RuntimeParallelService for Finite {
    fn supports(&self, _: crate::context::ParallelCapability) -> bool {
        false
    }
    fn placement_resources(&self) -> crate::context::RuntimeParallelResources {
        let s = self.0.snapshot();
        crate::context::RuntimeParallelResources {
            memory_available_bytes: Some(s.free_bytes()),
            epoch: s.epoch,
            ..Default::default()
        }
    }
    fn managed_host_effect_ledger(
        &self,
    ) -> Option<crate::context::host_effect::ManagedHostEffectLedger> {
        Some(self.0.clone())
    }
}

#[test]
fn tabular_clip_does_not_repoll_a_predicate_after_authority_changes() {
    use crate::context::{
        host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeContext,
        RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
    };
    use crate::user_functions::{
        admit_user_function_with, install_local_semantic_function_invoker,
        install_semantic_function_resolver, test_support::rooted_single_value_sequence,
    };
    use runmat_execution::cancellation::CancellationSource;
    use std::{cell::Cell, future::Future, rc::Rc, sync::Arc, task::Poll};

    struct SwitchablePolicy(Finite, Rc<Cell<bool>>);
    impl RuntimeParallelService for SwitchablePolicy {
        fn supports(&self, capability: ParallelCapability) -> bool {
            self.0.supports(capability)
        }
        fn placement_resources(&self) -> RuntimeParallelResources {
            let mut resources = self.0.placement_resources();
            if !self.1.get() {
                resources.memory_available_bytes = None;
            }
            resources
        }
        fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
            self.0.managed_host_effect_ledger()
        }
    }

    let options = [
        Value::from("DataVariables"),
        Value::function_handle("clip_pending_predicate".into()),
    ];
    let lower = Value::Num(0.0);
    let upper = Value::Num(5.0);
    for (managed, remove_bound) in [(false, false), (true, false), (true, true)] {
        let input = crate::builtins::table::table_from_columns(
            vec!["Amount".into()],
            vec![Value::Tensor(
                Tensor::new(vec![-1.0, 9.0], vec![2, 1]).unwrap(),
            )],
        )
        .unwrap();
        let original = CancellationSource::new();
        let enforced_bound = Rc::new(Cell::new(managed));
        let mut ports = RuntimeServicePorts::default();
        if managed {
            ports = ports.with_parallel(Rc::new(SwitchablePolicy(
                Finite(ManagedHostEffectLedger::new(1 << 20)),
                enforced_bound.clone(),
            )));
        }
        let runtime = RuntimeContext::with_cancellation(
            Rc::new(crate::execution::RuntimeExecutionService::new()),
            original.token(),
        )
        .with_service_ports(ports);
        let _active = runtime.enter();
        let _resolver = install_semantic_function_resolver(Some(Arc::new(|name| {
            (name == "clip_pending_predicate").then_some(317)
        })))
        .unwrap();
        let polls = Rc::new(Cell::new(0));
        let predicate_polls = polls.clone();
        let _invoker = install_local_semantic_function_invoker(Rc::new(
            move |selected, function, arguments, outputs| {
                assert_eq!(function, 317);
                assert_eq!(arguments.len(), 1);
                assert_eq!(outputs, 1);
                let polls = predicate_polls.clone();
                admit_user_function_with(selected.as_ref(), move || async move {
                    std::future::poll_fn(|_| {
                        let previous = polls.replace(polls.get() + 1);
                        if previous == 0 {
                            Poll::Pending
                        } else {
                            Poll::Ready(rooted_single_value_sequence(Value::Bool(true)))
                        }
                    })
                    .await
                })
            },
        ))
        .unwrap();
        let mut call = std::pin::pin!(crate::builtins::table::clip_tabular(
            Some(&runtime),
            &input,
            &lower,
            &upper,
            crate::call::FunctionArgumentView::from_slice(&options),
        ));
        let mut context = std::task::Context::from_waker(futures::task::noop_waker_ref());
        assert!(call.as_mut().poll(&mut context).is_pending());
        assert_eq!(polls.get(), 1, "the actual predicate must have started");

        let replacement = CancellationSource::new();
        if remove_bound {
            // Leave the original generation, ledger and epoch intact. Its
            // receipt alone must not permit a move to the unbounded policy.
            enforced_bound.set(false);
        } else {
            runtime.replace_cancellation_token(replacement.token());
        }
        let Poll::Ready(Err(error)) = call.as_mut().poll(&mut context) else {
            panic!("the original clip request cannot continue under replacement authority");
        };
        assert!(!original.token().is_cancelled());
        assert_eq!(polls.get(), 1, "the old predicate must not resume");
        assert_eq!(
            error.identifier(),
            Some("RunMat:parallel:InfrastructureFailure")
        );
        assert_eq!(error.gpu_gather_retry(), crate::GpuGatherRetry::Never);
    }
}

#[test]
fn managed_clip_retains_final_native_storage_and_releases_workspace_and_results() {
    use crate::context::{
        host_effect::ManagedHostEffectLedger, RuntimeContext, RuntimeServicePorts,
    };
    use std::rc::Rc;
    let ledger = ManagedHostEffectLedger::new(1024 * 1024);
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
    let input = Value::Tensor(
        Tensor::new_integer(IntegerStorage::I64(vec![-9, 3, 7, 99]), vec![2, 2]).unwrap(),
    );
    let before = ledger.snapshot().free_bytes();
    let result = block_on(numeric::evaluate(
        Some(&runtime),
        &input,
        &Value::Int(IntValue::I64(0)),
        &Value::Int(IntValue::I64(8)),
    ))
    .unwrap();
    let Value::Tensor(result_tensor) = &result else {
        panic!("int64")
    };
    assert_eq!(
        result_tensor.integer_storage(),
        Some(&IntegerStorage::I64(vec![0, 3, 7, 8]))
    );
    let quote = crate::context::host_allocation::HostAllocationPlan::retained_tensor_bytes(
        NumericDType::I64,
        &[2, 2],
    )
    .unwrap();
    assert_eq!(before - ledger.snapshot().free_bytes(), quote);
    let alias = result.clone();
    drop(result);
    assert_eq!(before - ledger.snapshot().free_bytes(), quote);
    drop(alias);
    assert_eq!(before, ledger.snapshot().free_bytes());
}

#[test]
fn managed_clip_capacity_and_turn_cancellation_release_partial_storage() {
    use crate::context::{
        host_effect::ManagedHostEffectLedger, RuntimeContext, RuntimeServicePorts,
    };
    use crate::execution::{CpuCooperationPolicy, ExecutionServiceError, RuntimeExecutionService};
    use std::{num::NonZeroU64, rc::Rc};
    fn cancelled_turn() -> crate::context::RuntimeServiceFuture<Result<(), ExecutionServiceError>> {
        Box::pin(async { Err(ExecutionServiceError::Cancelled) })
    }
    for cancel in [false, true] {
        let ledger = ManagedHostEffectLedger::new(if cancel { 1024 * 1024 } else { 1 });
        let execution = if cancel {
            RuntimeExecutionService::new().with_cpu_task_turn(
                CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
                cancelled_turn,
            )
        } else {
            RuntimeExecutionService::new()
        };
        let runtime = RuntimeContext::new(Rc::new(execution)).with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
        runtime.set_error_namespace("ClipScope");
        let input = Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap());
        let error = block_on(numeric::evaluate(
            Some(&runtime),
            &input,
            &Value::Num(0.0),
            &Value::Num(3.0),
        ))
        .unwrap_err();
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
        if cancel {
            assert_eq!(error.identifier(), Some("ClipScope:Cancelled"));
            assert!(crate::runtime_error::error_has_control_cancellation_origin(
                &error
            ));
        } else {
            assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
        }
        let table =
            crate::builtins::table::table_from_columns(vec!["Count".into()], vec![input]).unwrap();
        let options = [
            Value::from("DataVariables"),
            Value::from("Count"),
            Value::from("ReplaceValues"),
            Value::Bool(false),
        ];
        let error = block_on(crate::builtins::table::clip_tabular(
            Some(&runtime),
            &table,
            &Value::Num(0.0),
            &Value::Num(3.0),
            crate::call::FunctionArgumentView::from_slice(&options),
        ))
        .unwrap_err();
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
        if cancel {
            assert!(crate::runtime_error::error_has_control_cancellation_origin(
                &error
            ));
        }
    }
}

#[test]
fn zoned_clip_refuses_a_new_ledger_after_its_planes_are_admitted() {
    use crate::context::{
        host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeContext,
        RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
    };
    use crate::execution::{CpuCooperationPolicy, ExecutionServiceError, RuntimeExecutionService};
    use std::{
        cell::Cell,
        future::Future,
        num::NonZeroU64,
        rc::Rc,
        task::{Context, Poll},
    };
    struct SelectedLedger {
        original: ManagedHostEffectLedger,
        other: ManagedHostEffectLedger,
        switched: Cell<bool>,
    }
    impl SelectedLedger {
        fn current(&self) -> &ManagedHostEffectLedger {
            if self.switched.get() {
                &self.other
            } else {
                &self.original
            }
        }
    }
    impl RuntimeParallelService for SelectedLedger {
        fn supports(&self, _: ParallelCapability) -> bool {
            false
        }
        fn placement_resources(&self) -> RuntimeParallelResources {
            let current = self.current().snapshot();
            RuntimeParallelResources {
                memory_available_bytes: Some(current.free_bytes()),
                epoch: current.epoch,
                ..Default::default()
            }
        }
        fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
            Some(self.current().clone())
        }
    }
    fn yield_once() -> crate::context::RuntimeServiceFuture<Result<(), ExecutionServiceError>> {
        let mut yield_now = true;
        Box::pin(std::future::poll_fn(move |cx| {
            if std::mem::take(&mut yield_now) {
                cx.waker().wake_by_ref();
                Poll::Pending
            } else {
                Poll::Ready(Ok(()))
            }
        }))
    }

    let ordinary = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let input = block_on(crate::call_builtin_async_in_context(
        &ordinary,
        "datetime",
        &[
            Value::Tensor(Tensor::new(vec![-1., 2., 8.], vec![3, 1]).unwrap()),
            Value::from("ConvertFrom"),
            Value::from("posixtime"),
            Value::from("TimeZone"),
            Value::from("UTC"),
        ],
    ))
    .unwrap();
    let provider = Rc::new(SelectedLedger {
        original: ManagedHostEffectLedger::new(1 << 20),
        other: ManagedHostEffectLedger::new(1 << 20),
        switched: Cell::new(false),
    });
    // Two shape-axis checks plus the first bounds-validation unit suspend
    // after the original ledger admits both retained output planes.
    let execution = RuntimeExecutionService::new().with_cpu_task_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(3).unwrap()),
        yield_once,
    );
    let runtime = RuntimeContext::new(Rc::new(execution))
        .with_service_ports(RuntimeServicePorts::default().with_parallel(provider.clone()));
    let lower = Value::Num(f64::NEG_INFINITY);
    let upper = Value::Num(f64::INFINITY);
    let mut call = Box::pin(evaluate(Some(&runtime), input.value(), &lower, &upper));
    let waker = futures::task::noop_waker();
    let mut task = Context::from_waker(&waker);
    assert!(matches!(call.as_mut().poll(&mut task), Poll::Pending));
    assert!(provider.original.snapshot().live_claimed_bytes > 0);
    provider.switched.set(true);
    let error = match call.as_mut().poll(&mut task) {
        Poll::Ready(Err(error)) => error,
        _ => panic!("the original walk must not publish under the replacement ledger"),
    };
    assert_eq!(
        error.identifier(),
        Some("RunMat:parallel:InfrastructureFailure")
    );
    drop(call);
    assert_eq!(provider.original.snapshot().live_reserved_bytes, 0);
    assert_eq!(provider.other.snapshot().live_reserved_bytes, 0);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn resident_input_returns_to_its_provider_with_clipped_values() {
    use crate::builtins::common::{gpu_helpers, test_support};
    test_support::with_test_provider(|provider| {
        let source = Tensor::new(vec![-3.0, 0.5, f64::NAN, 7.0], vec![2, 2]).unwrap();
        let handle = gpu_helpers::upload_tensor(provider, &source).expect("upload");
        let device_id = handle.device_id();
        let result = block_on(evaluate(
            None,
            &Value::GpuTensor(handle.clone()),
            &Value::Num(0.0),
            &Value::Num(2.0),
        ))
        .expect("resident clip");
        let Value::GpuTensor(output) = result.value() else {
            panic!("resident output")
        };
        assert_eq!(output.device_id(), device_id);
        let gathered = test_support::gather(result.value().clone()).expect("gather");
        assert_eq!(gathered.shape(), &[2, 2]);
        let values = gathered.materialize_f64();
        assert_eq!(values[0], 0.0);
        assert_eq!(values[1], 0.5);
        assert!(values[2].is_nan());
        assert_eq!(values[3], 2.0);

        // Resident bounds clip a host input on the host.
        let bounds = Tensor::new(vec![1.0, 1.0], vec![1, 2]).unwrap();
        let bounds = gpu_helpers::upload_tensor(provider, &bounds).expect("upload bounds");
        let host = Tensor::new(vec![0.0, 3.0], vec![1, 2]).unwrap();
        let result = block_on(evaluate(
            None,
            &Value::Tensor(host),
            &Value::GpuTensor(bounds),
            &Value::Num(f64::INFINITY),
        ))
        .expect("resident bounds");
        let Value::Tensor(result) = result.value() else {
            panic!("host output for host input")
        };
        assert_eq!(result.materialize_f64(), [1.0, 3.0]);
    });
}
