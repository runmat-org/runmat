use super::*;
use futures::executor::block_on;
use runmat_value::{IntValue, IntegerStorage, NumericDType, StringArray, StructValue};

fn array(data: &[f64], shape: &[usize]) -> Value {
    Value::Tensor(Tensor::new(data.to_vec(), shape.to_vec()).unwrap())
}
fn input() -> Value {
    array(&[1.0, 3.0, f64::NAN, 2.0, 4.0, 6.0], &[3, 2])
}
fn run(args: Vec<Value>) -> BuiltinResult<RootedValue> {
    block_on(evaluate(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
}
fn structure(value: &RootedValue) -> &StructValue {
    let Value::Struct(value) = value.value() else {
        panic!("scalar summary structure")
    };
    value
}
fn numbers(value: &Value) -> Vec<f64> {
    match value {
        Value::Num(value) => vec![*value],
        Value::Int(value) => vec![value.to_f64()],
        Value::Tensor(value) => value.materialize_f64(),
        other => panic!("numeric summary field: {other:?}"),
    }
}
fn list(values: &[&str]) -> Value {
    Value::StringArray(
        StringArray::new(
            values.iter().map(|value| (*value).into()).collect(),
            vec![1, values.len()],
        )
        .unwrap(),
    )
}

#[test]
fn defaults_compose_missing_aware_column_reductions_and_type_metadata() {
    crate::console::reset_thread_buffer();
    let result = run(vec![input()]).unwrap();
    let result = structure(&result);
    assert_eq!(
        result.field_names().collect::<Vec<_>>(),
        [
            "Size",
            "Type",
            "NumMissing",
            "Min",
            "Median",
            "Max",
            "Mean",
            "Std"
        ]
    );
    for (name, expected) in [
        ("Size", vec![3.0, 2.0]),
        ("NumMissing", vec![1.0, 0.0]),
        ("Min", vec![1.0, 2.0]),
        ("Median", vec![2.0, 4.0]),
        ("Max", vec![3.0, 6.0]),
        ("Mean", vec![2.0, 4.0]),
    ] {
        assert_eq!(numbers(&result.fields[name]), expected, "{name}");
    }
    assert_eq!(
        result.fields["Type"],
        Value::CharArray(CharArray::new_row("double"))
    );
    let std = numbers(&result.fields["Std"]);
    assert!((std[0] - 2f64.sqrt()).abs() < 1e-12);
    assert_eq!(std[1], 2.0);
    assert_eq!(crate::console::take_thread_buffer().into_iter().count(), 0);
    let missing = run(vec![array(&[f64::NAN; 3], &[3, 1])]).unwrap();
    assert_eq!(numbers(&structure(&missing).fields["NumMissing"]), [3.0]);
    for name in ["Min", "Median", "Max", "Mean", "Std"] {
        assert!(
            numbers(&structure(&missing).fields[name])[0].is_nan(),
            "{name}"
        );
    }
    let empty = run(vec![
        array(&[], &[0, 3]),
        Value::from("Statistics"),
        Value::from("none"),
    ])
    .unwrap();
    assert_eq!(numbers(&structure(&empty).fields["Size"]), [0.0, 3.0]);
}

#[test]
fn explicit_statistics_preserve_order_and_owning_scalar_vector_and_all_axes() {
    let result = run(vec![
        input(),
        Value::from("Statistics"),
        list(&["default", "var", "sum", "mean"]),
    ])
    .unwrap();
    assert_eq!(
        structure(&result).field_names().collect::<Vec<_>>(),
        [
            "Size",
            "Type",
            "NumMissing",
            "Min",
            "Median",
            "Max",
            "Mean",
            "Std",
            "Var",
            "Sum"
        ]
    );
    assert_eq!(numbers(&structure(&result).fields["Var"]), [2.0, 4.0]);
    assert_eq!(numbers(&structure(&result).fields["Sum"]), [4.0, 12.0]);
    let rows = run(vec![
        input(),
        Value::Num(2.0),
        Value::from("Statistics"),
        list(&["mean", "nummissing"]),
    ])
    .unwrap();
    assert_eq!(numbers(&structure(&rows).fields["Mean"]), [1.5, 3.5, 6.0]);
    assert_eq!(
        numbers(&structure(&rows).fields["NumMissing"]),
        [0.0, 0.0, 1.0]
    );
    let all = run(vec![
        input(),
        Value::from("all"),
        Value::from("Statistics"),
        Value::from("sum"),
    ])
    .unwrap();
    assert_eq!(numbers(&structure(&all).fields["Sum"]), [16.0]);
    let vector = run(vec![
        array(&[1., 2., 3., 4., 5., 6., 7., 8.], &[2, 2, 2]),
        array(&[1., 2., 3.], &[1, 3]),
        Value::from("Statistics"),
        Value::from("mean"),
    ])
    .unwrap();
    assert_eq!(numbers(&structure(&vector).fields["Mean"]), [4.5]);
    let metadata = run(vec![
        input(),
        Value::from("Statistics"),
        Value::from("none"),
    ])
    .unwrap();
    assert_eq!(
        structure(&metadata).field_names().collect::<Vec<_>>(),
        ["Size", "Type"]
    );
}

#[test]
fn optional_quantile_range_and_mode_use_their_existing_reducers() {
    let result = run(vec![
        array(&[1., 2., 2., 4., f64::NAN], &[5, 1]),
        Value::from("Statistics"),
        list(&["q1", "q3", "range", "mode"]),
    ])
    .unwrap();
    let fields = structure(&result);
    assert_eq!(numbers(&fields.fields["Q1"]), [1.5]);
    assert_eq!(numbers(&fields.fields["Q3"]), [3.0]);
    assert_eq!(numbers(&fields.fields["Range"]), [3.0]);
    assert_eq!(numbers(&fields.fields["Mode"]), [2.0]);
    let all = run(vec![
        array(&[1., 2., 2., 4., f64::NAN], &[5, 1]),
        Value::from("all"),
        Value::from("Statistics"),
        Value::from("mode"),
    ])
    .unwrap();
    assert_eq!(numbers(&structure(&all).fields["Mode"]), [2.]);
    let slices = run(vec![
        array(&[1., 1., 2., 2., 3., 3., 2., 2.], &[2, 2, 2]),
        array(&[1., 3.], &[1, 2]),
        Value::from("Statistics"),
        Value::from("mode"),
    ])
    .unwrap();
    assert_eq!(numbers(&structure(&slices).fields["Mode"]), [1., 2.]);
}

#[test]
fn counts_compose_exact_typed_slices_missingness_and_existing_reduction_geometry() {
    let data = array(&[0., -0., f64::NAN, f64::INFINITY, 0., 2.], &[3, 2]);
    for (axis, distinct, nonzero, shape) in [
        (Value::Num(1.), vec![1., 3.], vec![0., 2.], vec![1, 2]),
        (
            Value::Num(2.),
            vec![2., 1., 1.],
            vec![1., 0., 1.],
            vec![3, 1],
        ),
        (Value::from("all"), vec![3.], vec![2.], vec![1, 1]),
    ] {
        let unique = block_on(counting::unique(None, &data, &axis)).unwrap();
        let count = block_on(counting::nonzero(None, &data, &axis)).unwrap();
        assert_eq!(numbers(unique.value()), distinct);
        assert_eq!(numbers(count.value()), nonzero);
        assert_eq!(
            crate::builtins::common::shape::value_dimensions_borrowed(unique.value())
                .unwrap()
                .as_slice(),
            shape
        );
        assert_eq!(
            crate::builtins::common::shape::value_dimensions_borrowed(count.value())
                .unwrap()
                .as_slice(),
            shape
        );
    }
    let data = array(&[1., 1., 2., f64::NAN, 3., 3., 3., 3.], &[2, 2, 2]);
    let axes = array(&[3., 1.], &[1, 2]);
    let unique = block_on(counting::unique(None, &data, &axes)).unwrap();
    assert_eq!(numbers(unique.value()), [2., 2.]);
    assert_eq!(
        crate::builtins::common::shape::value_dimensions_borrowed(unique.value())
            .unwrap()
            .as_slice(),
        [1, 2, 1]
    );
    assert_eq!(
        numbers(
            block_on(counting::nonzero(None, &data, &axes))
                .unwrap()
                .value()
        ),
        [4., 3.]
    );
    let exact = Value::Tensor(
        Tensor::new_integer(
            IntegerStorage::U64(vec![
                9_007_199_254_740_992,
                9_007_199_254_740_993,
                9_007_199_254_740_992,
                0,
            ]),
            vec![2, 2],
        )
        .unwrap(),
    );
    assert_eq!(
        numbers(
            block_on(counting::unique(None, &exact, &Value::from("all")))
                .unwrap()
                .value()
        ),
        [3.]
    );
    let empty = array(&[], &[0, 3]);
    assert_eq!(
        numbers(
            block_on(counting::unique(None, &empty, &Value::Num(1.)))
                .unwrap()
                .value()
        ),
        [0., 0., 0.]
    );
    assert_eq!(
        numbers(
            block_on(counting::unique(
                None,
                &Value::Num(f64::NAN),
                &Value::Num(1.)
            ))
            .unwrap()
            .value()
        ),
        [0.]
    );
}

#[test]
fn documented_counts_publish_structure_fields_and_display_and_strings_keep_missing_contract() {
    let unique = run(vec![
        input(),
        Value::from("Statistics"),
        list(&["numunique", "nnz"]),
    ])
    .unwrap();
    let unique = structure(&unique);
    assert_eq!(
        unique.field_names().collect::<Vec<_>>(),
        ["Size", "Type", "NumUnique", "NNZ"]
    );
    assert_eq!(numbers(&unique.fields["NumUnique"]), [2., 3.]);
    assert_eq!(numbers(&unique.fields["NNZ"]), [2., 3.]);
    let all = run(vec![
        input(),
        Value::from("Statistics"),
        Value::from("allstats"),
    ])
    .unwrap();
    assert_eq!(
        structure(&all).field_names().collect::<Vec<_>>(),
        [
            "Size",
            "Type",
            "NumMissing",
            "Min",
            "Median",
            "Max",
            "Q1",
            "Q3",
            "Mean",
            "Std",
            "Var",
            "Mode",
            "Range",
            "Sum",
            "NumUnique",
            "NNZ"
        ]
    );
    for selector in ["numunique", "nnz", "allstats"] {
        crate::console::reset_thread_buffer();
        let _outputs = crate::output_count::push_output_count(Some(0)).unwrap();
        let result = run(vec![
            input(),
            Value::from("Statistics"),
            Value::from(selector),
        ])
        .unwrap();
        assert!(matches!(result.value(), Value::OutputList(values) if values.is_empty()));
        let text = crate::console::take_thread_buffer()
            .into_iter()
            .map(|entry| entry.text.to_string())
            .collect::<String>();
        if selector == "allstats" {
            for name in [
                "NumMissing",
                "Min",
                "Median",
                "Max",
                "Q1",
                "Q3",
                "Mean",
                "Std",
                "Var",
                "Mode",
                "Range",
                "Sum",
                "NumUnique",
                "NNZ",
            ] {
                assert!(text.contains(name), "{name}");
            }
        } else {
            assert!(text.contains(if selector == "nnz" {
                "NNZ"
            } else {
                "NumUnique"
            }));
        }
    }
    let text = Value::StringArray(
        StringArray::from_elements_unbounded(
            vec![
                "Ada".into(),
                runmat_value::StringElement::Missing,
                "".into(),
                "Ada".into(),
            ],
            vec![4, 1],
        )
        .unwrap(),
    );
    let result = run(vec![text.clone()]).unwrap();
    assert_eq!(
        structure(&result).field_names().collect::<Vec<_>>(),
        ["Size", "Type", "NumMissing"]
    );
    assert_eq!(numbers(&structure(&result).fields["NumMissing"]), [1.]);
    assert_eq!(
        numbers(
            block_on(counting::unique(None, &text, &Value::Num(1.)))
                .unwrap()
                .value()
        ),
        [2.]
    );
    crate::console::reset_thread_buffer();
    let _outputs = crate::output_count::push_output_count(Some(0)).unwrap();
    for source in [text, mixed_table()] {
        run(vec![
            source,
            Value::from("Statistics"),
            Value::from("numunique"),
        ])
        .unwrap();
    }
    let logical =
        Value::LogicalArray(runmat_value::LogicalArray::new(vec![1, 0, 1, 1], vec![2, 2]).unwrap());
    let counts = block_on(counting::logical(None, &logical, &Value::Num(1.))).unwrap();
    assert_eq!(numbers(counts[0].1.value()), [1., 2.]);
    assert_eq!(numbers(counts[1].1.value()), [1., 0.]);
    let source =
        crate::builtins::table::table_from_columns(vec!["Flag".into()], vec![logical.clone()])
            .unwrap();
    for source in [Value::Bool(true), logical, source] {
        run(vec![source.clone()]).unwrap();
        run(vec![source, Value::from("Statistics"), Value::from("nnz")]).unwrap();
    }
    let source = duration_timetable(&[0., 2., 4.]);
    run(vec![
        source,
        Value::from("Statistics"),
        Value::from("numunique"),
    ])
    .unwrap();
    let text = crate::console::take_thread_buffer()
        .into_iter()
        .map(|entry| entry.text.to_string())
        .collect::<String>();
    assert!(text.contains("True"));
    assert!(text.contains("False"));
}

#[test]
fn integer_defaults_preserve_exact_extrema_without_importing_r2026b_std() {
    let input = Value::Tensor(
        Tensor::new_integer(
            IntegerStorage::U64(vec![9_007_199_254_740_993, 9_007_199_254_740_995]),
            vec![2, 1],
        )
        .unwrap(),
    );
    let result = run(vec![input]).unwrap();
    let fields = structure(&result);
    assert!(!fields.fields.contains_key("Std"));
    assert_eq!(
        fields.fields["Type"],
        Value::CharArray(CharArray::new_row("uint64"))
    );
    assert!(
        matches!(
            fields.fields["Min"],
            Value::Int(IntValue::U64(9_007_199_254_740_993))
        ) || matches!(&fields.fields["Min"], Value::Tensor(tensor) if tensor.numeric_value_at(0).unwrap().into_int_value() == Some(IntValue::U64(9_007_199_254_740_993)))
    );
    let single = Value::Tensor(Tensor::from_f32(vec![1., 3.], vec![2, 1]).unwrap());
    let result = run(vec![single]).unwrap();
    for name in ["Min", "Median", "Max", "Mean", "Std"] {
        let Value::Tensor(value) = &structure(&result).fields[name] else {
            panic!("single field {name} must retain native single storage")
        };
        assert_eq!(value.numeric_dtype(), NumericDType::F32);
    }
}

#[test]
fn no_output_records_summary_through_the_console_and_returns_no_values() {
    crate::console::reset_thread_buffer();
    let _outputs = crate::output_count::push_output_count(Some(0)).unwrap();
    let result = run(vec![input()]).unwrap();
    assert!(matches!(result.value(), Value::OutputList(values) if values.is_empty()));
    let text = crate::console::take_thread_buffer()
        .into_iter()
        .map(|entry| entry.text.to_string())
        .collect::<String>();
    assert!(text.contains("3x2 double"));
    for field in ["NumMissing", "Min", "Median", "Max", "Mean", "Std"] {
        assert!(text.contains(field));
    }
}

struct Finite(crate::context::host_effect::ManagedHostEffectLedger);
impl crate::context::RuntimeParallelService for Finite {
    fn supports(&self, _: crate::context::ParallelCapability) -> bool {
        false
    }
    fn placement_resources(&self) -> crate::context::RuntimeParallelResources {
        let snapshot = self.0.snapshot();
        crate::context::RuntimeParallelResources {
            memory_available_bytes: Some(snapshot.free_bytes()),
            epoch: snapshot.epoch,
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
fn invalid_forms_and_unbounded_workspace_frontier_fail_without_partial_results() {
    for args in [
        vec![],
        vec![input(), Value::Num(0.)],
        vec![input(), array(&[1., 1.], &[1, 2])],
        vec![input(), Value::from("Statistics"), Value::from("nonsense")],
    ] {
        assert_eq!(
            run(args).unwrap_err().identifier(),
            Some("RunMat:summary:InvalidArgument")
        );
    }
    assert_eq!(
        run(vec![Value::Struct(StructValue::new())])
            .unwrap_err()
            .identifier(),
        Some("RunMat:summary:UnsupportedForm")
    );
    for args in [
        vec![input(), Value::from("Statistics"), list(&["none", "min"])],
        vec![Value::Cell(
            runmat_value::CellArray::new(vec![Value::Num(1.0)], 1, 1).unwrap(),
        )],
    ] {
        assert_eq!(
            run(args).unwrap_err().identifier(),
            Some("RunMat:summary:InvalidArgument")
        );
    }
    {
        let _outputs = crate::output_count::push_output_count(Some(2)).unwrap();
        assert_eq!(
            run(vec![input()]).unwrap_err().identifier(),
            Some("RunMat:summary:InvalidArgument")
        );
    }
    let ledger = crate::context::host_effect::ManagedHostEffectLedger::new(1024 * 1024);
    let runtime = RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ))
    .with_service_ports(
        crate::context::RuntimeServicePorts::default()
            .with_parallel(std::rc::Rc::new(Finite(ledger.clone()))),
    );
    let category = category_array(&["red", ""], &[2, 1], &["red"], false);
    let Value::Object(object) = &category else {
        unreachable!()
    };
    let view = crate::builtins::table::categorical_label_view(object).unwrap();
    assert!(block_on(view.checked_dictionary(Some(&runtime))).is_err());
    let before = ledger.snapshot().free_bytes();
    let mask = block_on(view.observation_mask(Some(&runtime), None))
        .expect("the observation mask has a managed output owner");
    let Value::LogicalArray(result) = mask.value() else {
        panic!("categorical observation mask must be logical");
    };
    assert_eq!(result.shape.as_slice(), &[2, 1]);
    assert_eq!(result.data.as_slice(), &[0, 1]);
    let bytes =
        crate::context::host_allocation::HostAllocationPlan::retained_logical_tensor_bytes(&[2, 1])
            .unwrap();
    assert_eq!(before - ledger.snapshot().free_bytes(), bytes);
    drop(mask);
    assert_eq!(ledger.snapshot().free_bytes(), before);
    let ordinal = category_array(&["red", "green"], &[2, 1], &["red", "green"], true);
    let arguments = crate::builtins::common::test_support::builtin_arguments(vec![]);
    let failure = block_on(crate::builtins::math::reduction::median::median_builtin(
        Some(runtime.clone()),
        ordinal,
        arguments,
    ))
    .unwrap_err();
    assert_eq!(
        failure.identifier(),
        Some("RunMat:Placement:InsufficientResourceEvidence")
    );
    let arguments =
        crate::builtins::common::test_support::builtin_arguments(vec![array(&[1., 2.], &[1, 2])]);
    let future = {
        let _scope = runtime.enter();
        crate::builtins::math::reduction::median::median_with_nan_policy(
            input(),
            arguments,
            Some(runmat_builtins::ReductionNaN::Omit),
        )
    };
    let failure = block_on(future).unwrap_err();
    assert_eq!(
        failure.identifier(),
        Some("RunMat:Placement:InsufficientResourceEvidence"),
        "compatibility median wrapper must retain its original finite context across first poll"
    );
    for value in [
        input(),
        mixed_table(),
        duration_timetable(&[0., 2., 4.]),
        block_on(call(None, "seconds", &[array(&[0., 2., 4.], &[3, 1])]))
            .unwrap()
            .value()
            .clone(),
        list(&["one", "two"]),
        Value::Bool(true),
        category,
    ] {
        let args = crate::builtins::common::test_support::builtin_arguments(vec![value]);
        assert!(block_on(evaluate(Some(&runtime), args)).is_err());
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }
}

fn with_properties(value: Value, updates: Vec<(&str, Value)>) -> Value {
    let Value::Object(object) = &value else {
        panic!("table fixture")
    };
    let mut properties = crate::builtins::table::table_summary_properties(None, object).unwrap();
    for (name, value) in updates {
        let _ = crate::builtins::common::test_support::replace_struct_field_unbounded(
            &mut properties,
            name,
            value,
        );
    }
    // Use the actual language property-assignment owner, including alias sync.
    let subscript = Value::Struct(StructValue::from_fields_unbounded([
        ("type".into(), Value::from(".")),
        ("subs".into(), Value::from("Properties")),
    ]));
    block_on(call(
        None,
        "subsasgn",
        &[value, subscript, Value::Struct(properties)],
    ))
    .unwrap()
    .value()
    .clone()
}
fn mixed_table() -> Value {
    let table = crate::builtins::table::table_from_columns(
        vec!["BP".into(), "Temp".into(), "Patient".into()],
        vec![
            array(&[120., 130., f64::NAN, 80., 90., 100.], &[3, 2]),
            Value::Tensor(Tensor::from_f32(vec![36., 37., 38.], vec![3, 1]).unwrap()),
            Value::StringArray(
                StringArray::from_elements_unbounded(
                    vec![
                        "Ada".into(),
                        runmat_value::StringElement::Missing,
                        "".into(),
                    ],
                    vec![3, 1],
                )
                .unwrap(),
            ),
        ],
    )
    .unwrap();
    with_properties(
        table,
        vec![
            ("Description", Value::from("Visit measurements")),
            (
                "VariableDescriptions",
                list(&["Systolic and diastolic", "Body temperature", "Patient name"]),
            ),
            ("VariableUnits", list(&["mm Hg", "degC", ""])),
            ("VariableContinuity", array(&[], &[0, 0])),
            (
                "UserData",
                Value::CharArray(CharArray::new_row("unit-test-marker")),
            ),
            (
                "RowNames",
                Value::StringArray(
                    StringArray::new(vec!["r1".into(), "r2".into(), "r3".into()], vec![3, 1])
                        .unwrap(),
                ),
            ),
        ],
    )
}
fn variable<'a>(value: &'a RootedValue, name: &str) -> &'a StructValue {
    let Value::Struct(value) = &structure(value).fields[name] else {
        panic!("nested variable summary")
    };
    value
}

fn category_array(labels: &[&str], shape: &[usize], dictionary: &[&str], ordinal: bool) -> Value {
    let labels = Value::StringArray(
        StringArray::new(
            labels.iter().map(|label| (*label).into()).collect(),
            shape.to_vec(),
        )
        .unwrap(),
    );
    block_on(call(
        None,
        "categorical",
        &[
            labels,
            list(dictionary),
            Value::from("Ordinal"),
            Value::Bool(ordinal),
        ],
    ))
    .unwrap()
    .value()
    .clone()
}
fn category_payload(value: &RootedValue) -> &runmat_value::CellArray {
    let Value::Cell(rows) = value.value() else {
        panic!("private category presentation rows")
    };
    assert_eq!(rows.cols, 2);
    rows
}

#[test]
fn categorical_counts_preserve_dictionary_and_dimensional_groups() {
    let dictionary = ["green", "red", "blue", "unused", "Size", "with space"];
    let source = category_array(
        &["red", "green", "blue", "blue", "red", ""],
        &[3, 2],
        &dictionary,
        false,
    );
    for (axis, expected, missing, shape) in [
        (
            1.,
            vec![
                vec![1., 0.],
                vec![1., 1.],
                vec![1., 1.],
                vec![0., 0.],
                vec![0., 0.],
                vec![0., 0.],
            ],
            vec![0., 1.],
            vec![1, 2],
        ),
        (
            2.,
            vec![
                vec![0., 1., 0.],
                vec![1., 1., 0.],
                vec![1., 0., 1.],
                vec![0., 0., 0.],
                vec![0., 0., 0.],
                vec![0., 0., 0.],
            ],
            vec![0., 0., 1.],
            vec![3, 1],
        ),
    ] {
        let counts = block_on(categorical::counts(None, &source, &Value::Num(axis), true)).unwrap();
        let rows = category_payload(&counts[0].1);
        assert_eq!(rows.rows, dictionary.len());
        for (index, row) in rows.data().chunks_exact(2).enumerate() {
            assert_eq!(row[0], Value::String(dictionary[index].into()));
            assert_eq!(numbers(&row[1]), expected[index]);
            assert_eq!(
                crate::builtins::common::shape::value_dimensions_borrowed(&row[1])
                    .unwrap()
                    .as_slice(),
                shape
            );
        }
        let result = run(vec![
            source.clone(),
            Value::Num(axis),
            Value::from("Statistics"),
            Value::from("nummissing"),
        ])
        .unwrap();
        assert_eq!(
            structure(&result).field_names().collect::<Vec<_>>(),
            ["Size", "Type", "NumMissing"]
        );
        assert_eq!(numbers(&structure(&result).fields["NumMissing"]), missing);
    }
    let source = category_array(
        &["red", "green", "red", "", "blue", "blue", "", "red"],
        &[2, 2, 2],
        &dictionary,
        false,
    );
    let counts = block_on(categorical::counts(None, &source, &Value::Num(1.), true)).unwrap();
    let rows = category_payload(&counts[0].1);
    assert_eq!(numbers(&rows.data()[1]), [1., 0., 0., 0.]);
    assert_eq!(numbers(&rows.data()[3]), [1., 1., 0., 1.]);
    assert_eq!(numbers(&rows.data()[5]), [0., 0., 2., 0.]);
    assert_eq!(
        crate::builtins::common::shape::value_dimensions_borrowed(&rows.data()[1])
            .unwrap()
            .as_slice(),
        [1, 2, 2]
    );
    let source = category_array(&[], &[0, 2], &dictionary, false);
    let counts = block_on(categorical::counts(None, &source, &Value::Num(1.), true)).unwrap();
    assert!(category_payload(&counts[0].1)
        .data()
        .chunks_exact(2)
        .all(|row| numbers(&row[1]) == [0., 0.]));
    let missing = run(vec![
        source,
        Value::from("Statistics"),
        Value::from("nummissing"),
    ])
    .unwrap();
    assert_eq!(numbers(&structure(&missing).fields["NumMissing"]), [0., 0.]);
    let all_undefined = category_array(&["", "", ""], &[3, 1], &dictionary, false);
    let counts = block_on(categorical::counts(
        None,
        &all_undefined,
        &Value::Num(1.),
        true,
    ))
    .unwrap();
    assert!(category_payload(&counts[0].1)
        .data()
        .chunks_exact(2)
        .all(|row| numbers(&row[1]) == [0.]));
    let missing = run(vec![
        all_undefined,
        Value::from("Statistics"),
        Value::from("nummissing"),
    ])
    .unwrap();
    assert_eq!(numbers(&structure(&missing).fields["NumMissing"]), [3.]);
    let empty_dictionary = category_array(&[], &[0, 1], &[], false);
    let counts = block_on(categorical::counts(
        None,
        &empty_dictionary,
        &Value::Num(1.),
        true,
    ))
    .unwrap();
    assert_eq!(category_payload(&counts[0].1).rows, 0);
    let source = category_array(&["red", ""], &[2, 1], &dictionary, false);
    let counts = block_on(categorical::counts(None, &source, &Value::Num(4.), true)).unwrap();
    assert_eq!(numbers(&category_payload(&counts[0].1).data()[3]), [1., 0.]);
}

#[test]
fn categorical_counts_publish_categories_and_counts_fields() {
    let dictionary = ["green", "red", "blue", "Size", "with space"];
    let source = category_array(
        &["red", "green", "blue", "blue", "red", ""],
        &[3, 2],
        &dictionary,
        false,
    );
    let published = run(vec![source.clone()]).unwrap();
    let published = structure(&published);
    assert_eq!(
        published.field_names().collect::<Vec<_>>(),
        ["Size", "Type", "Categories", "Counts", "NumMissing"]
    );
    let Value::Cell(categories) = &published.fields["Categories"] else {
        panic!("Categories is a cell array")
    };
    assert_eq!(categories.shape.as_slice(), &[5, 1]);
    // Columns [red green blue] and [blue red <undefined>] counted along dim 1.
    let Value::Tensor(counts) = &published.fields["Counts"] else {
        panic!("Counts is numeric")
    };
    assert_eq!(counts.shape(), &[5, 2]);
    assert_eq!(
        counts.materialize_f64(),
        [1., 1., 1., 0., 0., 0., 1., 1., 0., 0.]
    );
    for axis in [Value::from("all"), array(&[1., 2.], &[1, 2])] {
        assert_eq!(
            run(vec![
                source.clone(),
                axis,
                Value::from("Statistics"),
                Value::from("nummissing")
            ])
            .unwrap_err()
            .identifier(),
            Some("RunMat:summary:InvalidArgument")
        );
    }
    let table = crate::builtins::table::table_from_columns(
        vec!["Kind".into(), "Reading".into()],
        vec![source.clone(), array(&[10., 20., 30.], &[3, 1])],
    )
    .unwrap();
    for (rest, missing_expected) in [
        (vec![], true),
        (
            vec![Value::from("Statistics"), Value::from("counts")],
            false,
        ),
    ] {
        crate::console::reset_thread_buffer();
        let _outputs = crate::output_count::push_output_count(Some(0)).unwrap();
        let mut args = vec![source.clone()];
        args.extend(rest);
        run(args).unwrap();
        let lines = crate::console::take_thread_buffer()
            .into_iter()
            .map(|entry| entry.text.to_string())
            .collect::<String>();
        let mut previous = 0;
        for label in dictionary {
            let position = lines.find(&format!("\"{label}\"")).unwrap();
            assert!(position >= previous);
            previous = position;
        }
        assert_eq!(lines.contains("NumMissing"), missing_expected);
        run(vec![
            table.clone(),
            Value::from("DataVariables"),
            list(&["Kind"]),
            Value::from("Detail"),
            Value::from("high"),
        ])
        .unwrap();
        let lines = crate::console::take_thread_buffer()
            .into_iter()
            .map(|entry| entry.text.to_string())
            .collect::<String>();
        assert!(lines.contains("Kind"));
        assert!(lines.contains("with space"));
    }
    let selected = run(vec![
        table.clone(),
        Value::from("Statistics"),
        Value::from("nummissing"),
    ])
    .unwrap();
    assert_eq!(
        numbers(&variable(&selected, "Kind").fields["Size"]),
        [3., 2.]
    );
    assert_eq!(
        numbers(&variable(&selected, "Kind").fields["NumMissing"]),
        [0., 1.]
    );
    for (detail, show_categories) in [("low", false), ("high", true)] {
        crate::console::reset_thread_buffer();
        let _outputs = crate::output_count::push_output_count(Some(0)).unwrap();
        run(vec![
            table.clone(),
            Value::from("DataVariables"),
            list(&["Kind"]),
            Value::from("Statistics"),
            Value::from("counts"),
            Value::from("Detail"),
            Value::from(detail),
        ])
        .unwrap();
        let lines = crate::console::take_thread_buffer()
            .into_iter()
            .map(|entry| entry.text.to_string())
            .collect::<String>();
        assert_eq!(lines.contains("\"with space\""), show_categories);
        assert!(!lines.contains("NumMissing"));
    }
    let ordinal = category_array(
        &["red", "green", "blue", "blue", "red", ""],
        &[3, 2],
        &dictionary,
        true,
    );
    assert!(structure(&run(vec![ordinal.clone()]).unwrap())
        .fields
        .contains_key("Counts"));
    {
        crate::console::reset_thread_buffer();
        let _outputs = crate::output_count::push_output_count(Some(0)).unwrap();
        run(vec![ordinal.clone()]).unwrap();
        let text = crate::console::take_thread_buffer()
            .into_iter()
            .map(|entry| entry.text.to_string())
            .collect::<String>();
        assert!(text.contains("Median"));
        assert!(text.contains("Min"));
        assert!(text.contains("Max"));
    }
    let result = run(vec![
        ordinal,
        Value::from("Statistics"),
        list(&["min", "median", "max"]),
    ])
    .unwrap();
    for (field, expected) in [
        ("Min", ["green", "red"]),
        ("Median", ["red", "blue"]),
        ("Max", ["blue", "blue"]),
    ] {
        let Value::Object(value) = &structure(&result).fields[field] else {
            panic!("real ordinal categorical extrema")
        };
        let view = crate::builtins::table::categorical_label_view(value).unwrap();
        assert!(view.is_ordinal());
        assert_eq!(view.observation_label_at(0).unwrap(), Some(expected[0]));
        assert_eq!(view.observation_label_at(1).unwrap(), Some(expected[1]));
    }
}

fn duration_timetable(seconds: &[f64]) -> Value {
    let rows = seconds.len();
    let times = block_on(call(None, "seconds", &[array(seconds, &[rows, 1])])).unwrap();
    let labels =
        Value::StringArray(StringArray::new(vec!["sample".into(); rows], vec![rows, 1]).unwrap());
    let table = block_on(call(
        None,
        "timetable",
        &[
            times.value().clone(),
            array(
                &(0..rows)
                    .map(|index| 10.0 * index as f64)
                    .collect::<Vec<_>>(),
                &[rows, 1],
            ),
            labels,
            Value::from("VariableNames"),
            list(&["Reading", "Label"]),
        ],
    ))
    .unwrap();
    with_properties(
        table.value().clone(),
        vec![("DimensionNames", list(&["Elapsed", "Variables"]))],
    )
}
fn duration_seconds(value: &Value) -> Vec<f64> {
    let Value::Object(object) = value else {
        panic!("duration result")
    };
    assert!(object.is_class(runmat_types::standard::DURATION));
    numbers(
        object
            .property(runmat_builtins::DURATION_DAYS_PROPERTY)
            .unwrap(),
    )
    .into_iter()
    .map(|days| days * 86_400.0)
    .collect()
}

#[test]
fn timetable_summary_keeps_real_duration_axis_before_selected_numeric_and_string_variables() {
    let table = duration_timetable(&[0., 2., 4.]);
    let result = run(vec![table.clone()]).unwrap();
    assert_eq!(
        structure(&result).field_names().collect::<Vec<_>>(),
        ["Elapsed", "Reading", "Label"]
    );
    let axis = variable(&result, "Elapsed");
    assert_eq!(
        axis.field_names().collect::<Vec<_>>(),
        [
            "Size",
            "Type",
            "SampleRate",
            "StartTime",
            "NumMissing",
            "Min",
            "Median",
            "Max",
            "Mean",
            "Std",
            "TimeStep"
        ]
    );
    assert_eq!(numbers(&axis.fields["Size"]), [3., 1.]);
    assert_eq!(
        axis.fields["Type"],
        Value::CharArray(CharArray::new_row("duration"))
    );
    assert_eq!(numbers(&axis.fields["SampleRate"]), [0.5]);
    assert_eq!(numbers(&axis.fields["NumMissing"]), [0.]);
    for (name, expected) in [
        ("StartTime", 0.),
        ("Min", 0.),
        ("Median", 2.),
        ("Max", 4.),
        ("Mean", 2.),
        ("Std", 2.),
        ("TimeStep", 2.),
    ] {
        assert!(
            (duration_seconds(&axis.fields[name])[0] - expected).abs() < 1e-12,
            "{name}"
        );
    }
    // Replacements retain the actual temporal presentation metadata.
    let Value::Object(source) = &table else {
        unreachable!()
    };
    let source_times = crate::builtins::table::table_summary_properties(None, source).unwrap();
    let Value::Object(source_times) = &source_times.fields["RowTimes"] else {
        unreachable!()
    };
    for name in ["StartTime", "Mean", "Std", "TimeStep"] {
        let Value::Object(value) = &axis.fields[name] else {
            unreachable!()
        };
        for (property, original) in source_times.properties().iter() {
            if property != runmat_builtins::DURATION_DAYS_PROPERTY {
                assert_eq!(value.property(property), Some(original));
            }
        }
    }
    // Standalone elapsed times and timetable observations use one typed result
    // projection. Neither needs a calendar cadence or a reconstructed Format.
    let standalone = run(vec![Value::Object(source_times.clone())]).unwrap();
    assert_eq!(
        structure(&standalone).field_names().collect::<Vec<_>>(),
        [
            "Size",
            "Type",
            "NumMissing",
            "Min",
            "Median",
            "Max",
            "Mean",
            "Std"
        ]
    );
    assert_eq!(
        numbers(&structure(&standalone).fields["NumMissing"]),
        numbers(&axis.fields["NumMissing"])
    );
    for name in ["Min", "Median", "Max", "Mean", "Std"] {
        assert_eq!(
            duration_seconds(&structure(&standalone).fields[name]),
            duration_seconds(&axis.fields[name]),
            "{name}"
        );
    }
    let elapsed = block_on(call(
        None,
        "seconds",
        &[array(&[1., 3., f64::NAN, 2., 4., 6.], &[3, 2])],
    ))
    .unwrap();
    let columns = run(vec![elapsed.value().clone()]).unwrap();
    assert_eq!(numbers(&structure(&columns).fields["Size"]), [3., 2.]);
    assert_eq!(numbers(&structure(&columns).fields["NumMissing"]), [1., 0.]);
    for name in ["Mean", "Median"] {
        for (actual, expected) in duration_seconds(&structure(&columns).fields[name])
            .into_iter()
            .zip([2., 4.])
        {
            assert!((actual - expected).abs() < 1e-12);
        }
    }
    let joint = run(vec![
        elapsed.value().clone(),
        Value::from("all"),
        Value::from("Statistics"),
        list(&["mean", "median", "sum"]),
    ])
    .unwrap();
    assert!((duration_seconds(&structure(&joint).fields["Mean"])[0] - 3.2).abs() < 1e-12);
    assert!((duration_seconds(&structure(&joint).fields["Median"])[0] - 3.).abs() < 1e-12);
    assert!((duration_seconds(&structure(&joint).fields["Sum"])[0] - 16.).abs() < 1e-12);
    // A duration variance is inapplicable and omitted.
    let omitted = run(vec![
        elapsed.value().clone(),
        Value::from("Statistics"),
        Value::from("var"),
    ])
    .unwrap();
    assert!(!structure(&omitted).fields.contains_key("Var"));
    assert_eq!(numbers(&variable(&result, "Reading").fields["Mean"]), [10.]);
    assert_eq!(
        numbers(&variable(&result, "Label").fields["NumMissing"]),
        [0.]
    );
    for (selector, expected) in [
        (list(&["Label"]), vec!["Elapsed", "Label"]),
        (Value::Bool(false), vec!["Elapsed"]),
    ] {
        let selected = run(vec![table.clone(), Value::from("DataVariables"), selector]).unwrap();
        assert_eq!(
            structure(&selected).field_names().collect::<Vec<_>>(),
            expected
        );
    }
    let selected = run(vec![
        table.clone(),
        Value::from("Statistics"),
        Value::from("mean"),
    ])
    .unwrap();
    assert_eq!(
        variable(&selected, "Elapsed")
            .field_names()
            .collect::<Vec<_>>(),
        [
            "Size",
            "Type",
            "SampleRate",
            "StartTime",
            "Mean",
            "TimeStep"
        ]
    );
    crate::console::reset_thread_buffer();
    let _outputs = crate::output_count::push_output_count(Some(0)).unwrap();
    run(vec![table, Value::from("Detail"), Value::from("high")]).unwrap();
    let text = crate::console::take_thread_buffer()
        .into_iter()
        .map(|entry| entry.text.to_string())
        .collect::<String>();
    for name in [
        "Elapsed",
        "duration",
        "SampleRate",
        "StartTime",
        "TimeStep",
        "Reading",
        "Label",
    ] {
        assert!(text.contains(name), "{name}");
    }
}

#[test]
fn timetable_empty_metadata_and_unqualified_cadence_have_explicit_boundaries() {
    let shifted = run(vec![
        duration_timetable(&[86_400., 172_800., 259_200.]),
        Value::from("Statistics"),
        Value::from("none"),
    ])
    .unwrap();
    assert_eq!(
        duration_seconds(&variable(&shifted, "Elapsed").fields["StartTime"]),
        [86_400.]
    );
    assert_eq!(
        duration_seconds(&variable(&shifted, "Elapsed").fields["TimeStep"]),
        [86_400.]
    );
    let empty = duration_timetable(&[]);
    let empty_duration = block_on(call(None, "seconds", &[array(&[], &[0, 1])])).unwrap();
    for statistic in ["none", "nummissing"] {
        let result = run(vec![
            empty_duration.value().clone(),
            Value::from("Statistics"),
            Value::from(statistic),
        ])
        .unwrap();
        assert_eq!(numbers(&structure(&result).fields["Size"]), [0., 1.]);
        if statistic == "nummissing" {
            assert_eq!(numbers(&structure(&result).fields["NumMissing"]), [0.]);
        }
    }
    assert_eq!(
        run(vec![empty_duration.value().clone()])
            .unwrap_err()
            .identifier(),
        Some("RunMat:summary:UnsupportedForm")
    );
    for statistic in ["none", "nummissing"] {
        let result = run(vec![
            empty.clone(),
            Value::from("Statistics"),
            Value::from(statistic),
        ])
        .unwrap();
        let axis = variable(&result, "Elapsed");
        assert_eq!(numbers(&axis.fields["Size"]), [0., 1.]);
        for name in ["SampleRate", "StartTime", "TimeStep"] {
            assert!(
                matches!(axis.fields[name], Value::Num(value) if value.is_nan()),
                "{name}"
            );
        }
        if statistic == "nummissing" {
            assert_eq!(numbers(&axis.fields["NumMissing"]), [0.]);
        }
    }
    for table in [
        empty,
        duration_timetable(&[0.]),
        duration_timetable(&[0., 2., 5.]),
        duration_timetable(&[0., 0., 0.]),
    ] {
        assert_eq!(
            run(vec![table]).unwrap_err().identifier(),
            Some("RunMat:summary:UnsupportedForm")
        );
    }
    let omitted = run(vec![
        duration_timetable(&[0., 2., 4.]),
        Value::from("Statistics"),
        Value::from("var"),
    ])
    .unwrap();
    assert!(!variable(&omitted, "Elapsed").fields.contains_key("Var"));
    let dates = Value::StringArray(
        StringArray::new(
            vec![
                "2024-01-01".into(),
                "2024-02-01".into(),
                "2024-03-01".into(),
            ],
            vec![3, 1],
        )
        .unwrap(),
    );
    let dates = block_on(call(None, "datetime", &[dates])).unwrap();
    let calendar = block_on(call(
        None,
        "timetable",
        &[dates.value().clone(), array(&[37., 39., 42.], &[3, 1])],
    ))
    .unwrap();
    assert_eq!(
        run(vec![calendar.value().clone()])
            .unwrap_err()
            .identifier(),
        Some("RunMat:summary:UnsupportedForm")
    );
}

#[test]
fn table_summary_preserves_ordered_metadata_and_reuses_numeric_and_string_reductions() {
    crate::console::reset_thread_buffer();
    let table = mixed_table();
    let result = run(vec![table.clone()]).unwrap();
    assert_eq!(
        structure(&result).field_names().collect::<Vec<_>>(),
        ["BP", "Temp", "Patient"]
    );
    let bp = variable(&result, "BP");
    assert_eq!(
        bp.field_names().take(5).collect::<Vec<_>>(),
        ["Size", "Type", "Description", "Units", "Continuity"]
    );
    assert_eq!(numbers(&bp.fields["Size"]), [3., 2.]);
    assert_eq!(
        bp.fields["Description"],
        Value::CharArray(CharArray::new_row("Systolic and diastolic"))
    );
    assert_eq!(
        bp.fields["Units"],
        Value::CharArray(CharArray::new_row("mm Hg"))
    );
    assert!(matches!(&bp.fields["Continuity"], Value::Tensor(value) if value.shape() == [0,0]));
    assert_eq!(numbers(&bp.fields["Mean"]), [125., 90.]);
    assert_eq!(numbers(&bp.fields["NumMissing"]), [1., 0.]);
    let Value::Tensor(single) = &variable(&result, "Temp").fields["Mean"] else {
        panic!("single mean")
    };
    assert_eq!(single.numeric_dtype(), NumericDType::F32);
    let patient = variable(&result, "Patient");
    assert_eq!(numbers(&patient.fields["NumMissing"]), [1.]);
    assert!(!patient.fields.contains_key("Mean"));
    assert_eq!(crate::console::take_thread_buffer().into_iter().count(), 0);
    let selected = run(vec![
        table.clone(),
        Value::from("DataVariables"),
        list(&["Patient", "BP"]),
    ])
    .unwrap();
    assert_eq!(
        structure(&selected).field_names().collect::<Vec<_>>(),
        ["Patient", "BP"]
    );
    assert_eq!(
        variable(&selected, "BP").fields["Units"],
        bp.fields["Units"]
    );
    let predicate = run(vec![
        table.clone(),
        Value::from("DataVariables"),
        Value::FunctionHandle("isnumeric".into()),
    ])
    .unwrap();
    assert_eq!(
        structure(&predicate).field_names().collect::<Vec<_>>(),
        ["BP", "Temp"]
    );
    let mask = run(vec![
        table.clone(),
        Value::from("DataVariables"),
        Value::LogicalArray(runmat_value::LogicalArray::new(vec![0, 1], vec![1, 2]).unwrap()),
    ])
    .unwrap();
    assert_eq!(structure(&mask).field_names().collect::<Vec<_>>(), ["Temp"]);
    assert_eq!(
        variable(&mask, "Temp").fields["Units"],
        Value::CharArray(CharArray::new_row("degC"))
    );
    let explicit = run(vec![
        table.clone(),
        Value::from("Statistics"),
        Value::from("mean"),
    ])
    .unwrap();
    assert_eq!(
        variable(&explicit, "Patient").fields.len(),
        5,
        "known inapplicable numeric statistics do not become fake string results"
    );
    let none = run(vec![
        table,
        Value::from("DataVariables"),
        Value::Bool(false),
    ])
    .unwrap();
    assert!(structure(&none).fields.is_empty());
    let one_row = crate::builtins::table::table_from_columns(
        vec!["Readings".into()],
        vec![array(&[2., 4., 8.], &[1, 3])],
    )
    .unwrap();
    let one_row = run(vec![one_row]).unwrap();
    assert_eq!(
        numbers(&variable(&one_row, "Readings").fields["Mean"]),
        [2., 4., 8.],
        "reduce rows, not the first nonsingleton data-column dimension"
    );
}

#[test]
fn table_detail_changes_only_console_presentation_and_keeps_metadata_only_results_equal() {
    let table = mixed_table();
    let low = run(vec![
        table.clone(),
        Value::from("Statistics"),
        Value::from("none"),
        Value::from("Detail"),
        Value::from("low"),
    ])
    .unwrap();
    let high = run(vec![
        table.clone(),
        Value::from("Detail"),
        Value::from("high"),
        Value::from("Statistics"),
        Value::from("none"),
    ])
    .unwrap();
    assert_eq!(low.value(), high.value());
    for (detail, marker) in [("low", false), ("high", true)] {
        crate::console::reset_thread_buffer();
        let _outputs = crate::output_count::push_output_count(Some(0)).unwrap();
        let result = run(vec![
            table.clone(),
            Value::from("Detail"),
            Value::from(detail),
            Value::from("Statistics"),
            Value::from("none"),
        ])
        .unwrap();
        assert!(matches!(result.value(), Value::OutputList(value) if value.is_empty()));
        let text = crate::console::take_thread_buffer()
            .into_iter()
            .map(|entry| entry.text.to_string())
            .collect::<String>();
        for expected in [
            "3x3 table",
            "Visit measurements",
            "BP",
            "mm Hg",
            "Systolic and diastolic",
            "Patient",
        ] {
            assert!(text.contains(expected), "{expected}");
        }
        assert_eq!(text.contains("unit-test-marker"), marker);
        assert!(!text.contains("NumMissing"));
    }
}

#[test]
fn table_unready_axes_metadata_and_statistics_fail_before_display_without_swallowing_errors() {
    let table = mixed_table();
    for rest in [
        vec![Value::Num(2.)],
        vec![Value::from("Detail"), Value::from("bad")],
        vec![Value::from("DataVariables"), Value::from("unknown")],
    ] {
        let mut args = vec![table.clone()];
        args.extend(rest);
        assert!(run(args).is_err());
    }
    let continuity = with_properties(
        table.clone(),
        vec![(
            "VariableContinuity",
            list(&["continuous", "continuous", "unset"]),
        )],
    );
    assert_eq!(
        run(vec![continuity]).unwrap_err().identifier(),
        Some("RunMat:summary:UnsupportedForm")
    );
    let registered = block_on(call(
        None,
        "addprop",
        &[table, Value::from("Instrument"), Value::from("table")],
    ))
    .unwrap();
    let custom = with_properties(
        registered.value().clone(),
        vec![(
            "CustomProperties",
            Value::Struct(StructValue::from_fields_unbounded([(
                "Instrument".into(),
                Value::from("sensor"),
            )])),
        )],
    );
    assert_eq!(
        run(vec![custom]).unwrap_err().identifier(),
        Some("RunMat:summary:UnsupportedForm")
    );
    let times = block_on(call(None, "seconds", &[array(&[0., 2., 5.], &[3, 1])])).unwrap();
    let timetable = block_on(call(
        None,
        "timetable",
        &[times.value().clone(), array(&[10., 20., 30.], &[3, 1])],
    ))
    .unwrap();
    assert_eq!(
        run(vec![timetable.value().clone()])
            .unwrap_err()
            .identifier(),
        Some("RunMat:summary:UnsupportedForm")
    );
    let boolean =
        crate::builtins::table::table_from_columns(vec!["Flag".into()], vec![Value::Bool(true)])
            .unwrap();
    let metadata = run(vec![
        boolean.clone(),
        Value::from("Statistics"),
        Value::from("none"),
    ])
    .unwrap();
    assert_eq!(
        variable(&metadata, "Flag").fields["Type"],
        Value::CharArray(CharArray::new_row("logical"))
    );
    // Mean does not apply to logical data; the summary keeps only metadata.
    let omitted = run(vec![
        boolean,
        Value::from("Statistics"),
        Value::from("mean"),
    ])
    .unwrap();
    assert_eq!(
        variable(&omitted, "Flag").field_names().collect::<Vec<_>>(),
        ["Size", "Type", "Description", "Units", "Continuity"]
    );
}
