use super::*;
use futures::executor::block_on;
use runmat_value::{IntValue, IntegerStorage, NumericDType, Tensor};

fn run(x: &Value, size: &Value, options: &[Value]) -> BuiltinResult<Value> {
    block_on(numeric::evaluate(
        None,
        x,
        size,
        controls::Options::parse(crate::call::FunctionArgumentView::from_slice(options))?,
    ))
}
#[test]
fn patterns_repeat_without_endpoint_or_side_ambiguity() {
    let x = Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap());
    for (pattern, expected) in [
        ("constant", vec![1., 2., 3., 0., 0., 0., 0., 0.]),
        ("edge", vec![1., 2., 3., 3., 3., 3., 3., 3.]),
        ("circular", vec![1., 2., 3., 1., 2., 3., 1., 2.]),
        ("flip", vec![1., 2., 3., 3., 2., 1., 1., 2.]),
        ("reflect", vec![1., 2., 3., 2., 1., 2., 3., 2.]),
    ] {
        let Value::Tensor(output) = run(
            &x,
            &Value::Num(8.0),
            &[Value::from("Pattern"), Value::from(pattern)],
        )
        .unwrap() else {
            panic!("tensor")
        };
        assert_eq!(output.shape(), &[1, 8]);
        assert_eq!(output.materialize_f64(), expected);
    }
    for (side, expected) in [
        ("leading", vec![0., 0., 0., 0., 0., 1., 2., 3.]),
        ("both", vec![0., 0., 1., 2., 3., 0., 0., 0.]),
    ] {
        let Value::Tensor(output) = run(
            &x,
            &Value::Num(8.0),
            &[Value::from("Side"), Value::from(side)],
        )
        .unwrap() else {
            panic!("tensor")
        };
        assert_eq!(output.materialize_f64(), expected);
    }
    let Value::Tensor(output) = run(
        &x,
        &Value::Num(8.0),
        &[
            Value::from("Side"),
            Value::from("both"),
            Value::from("Pattern"),
            Value::from("flip"),
        ],
    )
    .unwrap() else {
        panic!("tensor")
    };
    assert_eq!(output.materialize_f64(), [2., 1., 1., 2., 3., 3., 2., 1.]);
}
#[test]
fn size_vectors_dimensions_and_smaller_targets_preserve_existing_elements() {
    let x = Value::Tensor(Tensor::from_f32(vec![1., 2., 3., 4.], vec![2, 2]).unwrap());
    let size = Value::Tensor(Tensor::new(vec![3., 4.], vec![1, 2]).unwrap());
    let Value::Tensor(output) = run(&x, &size, &[]).unwrap() else {
        panic!("tensor")
    };
    assert_eq!(output.shape(), &[3, 4]);
    assert_eq!(output.numeric_dtype(), NumericDType::F32);
    assert_eq!(
        output.materialize_f64(),
        [1., 2., 0., 3., 4., 0., 0., 0., 0., 0., 0., 0.]
    );
    let options = [
        Value::from("Dimension"),
        Value::Tensor(Tensor::new(vec![3., 1.], vec![1, 2]).unwrap()),
    ];
    let Value::Tensor(output) = run(
        &x,
        &Value::Tensor(Tensor::new(vec![2., 3.], vec![1, 2]).unwrap()),
        &options,
    )
    .unwrap() else {
        panic!("tensor")
    };
    assert_eq!(output.shape(), &[3, 2, 2]);
    assert_eq!(&output.materialize_f64()[..6], &[1., 2., 0., 3., 4., 0.]);
    assert_eq!(run(&x, &Value::Num(1.), &[]).unwrap(), x);
    let Value::Tensor(page) = run(
        &x,
        &Value::Num(2.),
        &[Value::from("Dimension"), Value::Num(3.)],
    )
    .unwrap() else {
        panic!("tensor")
    };
    assert_eq!(page.shape(), &[2, 2, 2]);
    assert_eq!(page.materialize_f64(), [1., 2., 3., 4., 0., 0., 0., 0.]);

    let scalar = Value::Tensor(
        Tensor::new(vec![5.], runmat_value::SharedShape::new_unmanaged(vec![1])).unwrap(),
    );
    let Value::Tensor(column) = run(&scalar, &Value::Num(3.), &[]).unwrap() else {
        panic!("legacy single slot")
    };
    assert_eq!(column.shape(), &[3, 1]);
    assert_eq!(column.materialize_f64(), [5., 0., 0.]);
    let far_axis = IntValue::U64(usize::MAX as u64);
    assert_eq!(
        run(
            &x,
            &Value::Num(1.),
            &[Value::from("Dimension"), Value::Int(far_axis.clone())]
        )
        .unwrap(),
        x
    );
    let axes = Value::Tensor(
        Tensor::new_integer(
            IntegerStorage::U64(vec![3, 1, usize::MAX as u64]),
            vec![1, 3],
        )
        .unwrap(),
    );
    let m = Value::Tensor(Tensor::new(vec![2., 3., 1.], vec![3, 1]).unwrap());
    let Value::Tensor(extended) = run(&x, &m, &[Value::from("Dimension"), axes]).unwrap() else {
        panic!("mixed growing and unchanged axes")
    };
    assert_eq!(extended.shape(), &[3, 2, 2]);
    assert_eq!(&extended.materialize_f64()[..6], &[1., 2., 0., 3., 4., 0.]);

    let ledger = ManagedHostEffectLedger::new(65_536);
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
    let args = [
        Value::from("Dimension"),
        Value::Int(IntValue::U64(100_000_000)),
    ];
    let options =
        controls::Options::parse(crate::call::FunctionArgumentView::from_slice(&args)).unwrap();
    let error = block_on(numeric::evaluate(
        Some(&runtime),
        &x,
        &Value::Num(2.),
        options,
    ))
    .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:paddata:AllocationFailed"));
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}
#[test]
fn padding_retains_native_integers_logical_and_missing_float_payloads() {
    for storage in [
        IntegerStorage::I8(vec![1, 2]),
        IntegerStorage::I16(vec![1, 2]),
        IntegerStorage::I32(vec![1, 2]),
        IntegerStorage::I64(vec![1, 2]),
        IntegerStorage::U8(vec![1, 2]),
        IntegerStorage::U16(vec![1, 2]),
        IntegerStorage::U32(vec![1, 2]),
        IntegerStorage::U64(vec![1, 2]),
    ] {
        let input = Tensor::new_integer(storage, vec![1, 2]).unwrap();
        let dtype = input.numeric_dtype();
        let Value::Tensor(output) =
            run(&Value::Tensor(input), &Value::Int(IntValue::U32(3)), &[]).unwrap()
        else {
            panic!("native integer")
        };
        assert_eq!(output.numeric_dtype(), dtype);
        assert_eq!(output.materialize_f64(), [1., 2., 0.]);
    }
    let base = (1u64 << 53) + 1;
    let x = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![base, u64::MAX]), vec![2, 1]).unwrap(),
    );
    let Value::Tensor(output) = run(
        &x,
        &Value::Num(4.),
        &[
            Value::from("FillValue"),
            Value::Int(IntValue::U64(u64::MAX - 1)),
        ],
    )
    .unwrap() else {
        panic!("tensor")
    };
    assert_eq!(
        output.integer_storage(),
        Some(&IntegerStorage::U64(vec![
            base,
            u64::MAX,
            u64::MAX - 1,
            u64::MAX - 1
        ]))
    );
    let Value::LogicalArray(logical) = run(&Value::Bool(true), &Value::Num(3.), &[]).unwrap()
    else {
        panic!("logical")
    };
    assert_eq!(&logical.shape[..], &[3, 1]);
    assert_eq!(&logical.data[..], &[1, 0, 0]);
    let x = Value::Tensor(Tensor::from_f32(vec![f32::NAN, 2.], vec![2, 1]).unwrap());
    let Value::Tensor(output) = run(&x, &Value::Num(3.), &[]).unwrap() else {
        panic!("single")
    };
    assert_eq!(output.numeric_dtype(), NumericDType::F32);
    assert!(output.materialize_f64()[0].is_nan());
    let empty = Value::Tensor(Tensor::new(vec![], vec![0, 1]).unwrap());
    let Value::Tensor(output) = run(&empty, &Value::Num(2.), &[]).unwrap() else {
        panic!("empty padding")
    };
    assert_eq!(output.shape(), &[2, 1]);
    assert_eq!(output.materialize_f64(), [0., 0.]);
    assert!(run(
        &empty,
        &Value::Num(2.),
        &[Value::from("Pattern"), Value::from("edge")]
    )
    .is_err());
}
#[test]
fn invalid_controls_fail_before_publication() {
    for (size, options) in [
        (Value::Num(-1.), vec![]),
        (Value::Num(1.5), vec![]),
        (Value::Num(f64::INFINITY), vec![]),
        (
            Value::Num(3.),
            vec![Value::from("Dimension"), Value::Num(0.)],
        ),
        (
            Value::Num(3.),
            vec![Value::from("Side"), Value::from("wrong")],
        ),
        (
            Value::Num(3.),
            vec![
                Value::from("FillValue"),
                Value::Num(0.),
                Value::from("Pattern"),
                Value::from("constant"),
            ],
        ),
        (
            Value::Tensor(Tensor::new(vec![3., 4.], vec![1, 2]).unwrap()),
            vec![
                Value::from("Dimension"),
                Value::Tensor(Tensor::new(vec![1., 1.], vec![1, 2]).unwrap()),
            ],
        ),
        (
            Value::Tensor(Tensor::new(vec![2., 3.], vec![1, 1, 2]).unwrap()),
            vec![],
        ),
        (
            Value::Tensor(Tensor::new(vec![2., 3.], vec![2, 1]).unwrap()),
            vec![
                Value::from("Dimension"),
                Value::Tensor(Tensor::new(vec![1., 2.], vec![1, 1, 2]).unwrap()),
            ],
        ),
    ] {
        assert!(run(&Value::Num(1.), &size, &options).is_err());
    }
}

#[test]
fn floating_complex_padding_retains_both_components_and_promotes_complex_fill() {
    let input = Value::ComplexTensor(
        runmat_value::ComplexTensor::from_f32(vec![(1., 2.), (3., -4.)], vec![1, 2]).unwrap(),
    );
    let Value::ComplexTensor(output) = run(
        &input,
        &Value::Num(5.),
        &[Value::from("Pattern"), Value::from("flip")],
    )
    .unwrap() else {
        panic!("complex single")
    };
    assert_eq!(output.numeric_dtype(), NumericDType::F32);
    assert_eq!(
        output.materialize_f64(),
        [(1., 2.), (3., -4.), (3., -4.), (1., 2.), (1., 2.)]
    );
    let input = Value::Tensor(Tensor::from_f32(vec![1., 2.], vec![1, 2]).unwrap());
    let Value::ComplexTensor(output) = run(
        &input,
        &Value::Num(3.),
        &[Value::from("FillValue"), Value::Complex(3., 4.)],
    )
    .unwrap() else {
        panic!("promoted complex single")
    };
    assert_eq!(output.numeric_dtype(), NumericDType::F32);
    assert_eq!(output.materialize_f64(), [(1., 0.), (2., 0.), (3., 4.)]);
    assert!(run(
        &Value::Int(IntValue::U64(1)),
        &Value::Num(3.),
        &[Value::from("FillValue"), Value::Complex(3., 4.)]
    )
    .is_err());
}

fn run_container(
    x: &Value,
    size: &Value,
    options: &[Value],
) -> BuiltinResult<crate::execution::RootedValue> {
    block_on(evaluate(
        None,
        x,
        size,
        controls::Options::parse(crate::call::FunctionArgumentView::from_slice(options))?,
    ))
}
#[test]
fn character_padding_keeps_raw_code_units_and_page_layout() {
    use runmat_value::{CharArray, Utf16CodeUnit};
    let units = |values: &[u16]| {
        values
            .iter()
            .copied()
            .map(Utf16CodeUnit::from_raw)
            .collect::<Vec<_>>()
    };
    let x = Value::CharArray(CharArray::from_code_units(units(&[0x41, 0xD800]), 1, 2).unwrap());
    let result = run_container(&x, &Value::Num(4.), &[]).unwrap();
    let Value::CharArray(output) = result.value() else {
        panic!("character")
    };
    assert_eq!(
        output
            .data()
            .iter()
            .map(|unit| unit.raw())
            .collect::<Vec<_>>(),
        [0x41, 0xD800, 0, 0]
    );
    let x = Value::CharArray(CharArray::from_code_units(units(&[65, 66, 67, 68]), 2, 2).unwrap());
    let size = Value::Tensor(Tensor::new(vec![3., 4.], vec![1, 2]).unwrap());
    let result = run_container(
        &x,
        &size,
        &[
            Value::from("FillValue"),
            Value::CharArray(CharArray::new_row("_")),
        ],
    )
    .unwrap();
    let Value::CharArray(output) = result.value() else {
        panic!("matrix character")
    };
    assert_eq!(output.shape(), &[3, 4]);
    assert_eq!(
        output
            .data()
            .iter()
            .map(|unit| unit.raw())
            .collect::<Vec<_>>(),
        [65, 66, 95, 95, 67, 68, 95, 95, 95, 95, 95, 95]
    );
    let x = Value::CharArray(
        CharArray::from_code_units_with_shape(units(&[65, 66, 67, 68]), vec![1, 2, 2]).unwrap(),
    );
    let result = run_container(
        &x,
        &Value::Num(3.),
        &[
            Value::from("Dimension"),
            Value::Num(3.),
            Value::from("Pattern"),
            Value::from("circular"),
        ],
    )
    .unwrap();
    let Value::CharArray(output) = result.value() else {
        panic!("character pages")
    };
    assert_eq!(output.shape(), &[1, 2, 3]);
    assert_eq!(
        output
            .data()
            .iter()
            .map(|unit| unit.raw())
            .collect::<Vec<_>>(),
        [65, 66, 67, 68, 65, 66]
    );
    let x = Value::CharArray(
        CharArray::from_code_units(vec![Utf16CodeUnit::from_raw(65)], 1, 1).unwrap(),
    );
    let result = run_container(
        &x,
        &Value::Num(2.),
        &[
            Value::from("FillValue"),
            Value::Int(IntValue::U64(u64::MAX)),
        ],
    )
    .unwrap();
    let Value::CharArray(output) = result.value() else {
        panic!("numeric character fill")
    };
    assert_eq!(
        output
            .data()
            .iter()
            .map(|unit| unit.raw())
            .collect::<Vec<_>>(),
        [65, u16::MAX]
    );
}
#[test]
fn string_padding_counts_elements_and_keeps_missing_distinct_from_empty() {
    use runmat_value::{StringArray, StringElement};
    let x = Value::StringArray(
        StringArray::from_elements_unbounded(
            vec![
                "a".into(),
                "".into(),
                StringElement::Missing,
                "<missing>".into(),
            ],
            vec![2, 2],
        )
        .unwrap(),
    );
    let result = run_container(&x, &Value::Num(3.), &[]).unwrap();
    let Value::StringArray(output) = result.value() else {
        panic!("strings")
    };
    assert_eq!(output.shape(), &[3, 2]);
    assert_eq!(
        output.data(),
        &[
            "a".into(),
            "".into(),
            StringElement::Missing,
            StringElement::Missing,
            "<missing>".into(),
            StringElement::Missing
        ]
    );
    let result = run_container(&Value::from("abc"), &Value::Num(3.), &[]).unwrap();
    let Value::StringArray(output) = result.value() else {
        panic!("string scalar")
    };
    assert_eq!(output.shape(), &[3, 1]);
    assert_eq!(
        output.data(),
        &["abc".into(), StringElement::Missing, StringElement::Missing]
    );
    let x = Value::StringArray(
        StringArray::new(vec!["red".into(), "blue".into()], vec![1, 2]).unwrap(),
    );
    let result = run_container(
        &x,
        &Value::Num(5.),
        &[Value::from("Pattern"), Value::from("circular")],
    )
    .unwrap();
    let Value::StringArray(output) = result.value() else {
        panic!("repeated strings")
    };
    assert_eq!(
        output.data(),
        &[
            StringElement::text("red"),
            "blue".into(),
            "red".into(),
            "blue".into(),
            "red".into()
        ]
    );
    let Value::StringArray(source) = &x else {
        unreachable!()
    };
    assert_eq!(
        output.data()[2].shared_storage_identity(),
        source.data()[0].shared_storage_identity()
    );
}
#[test]
fn cell_padding_moves_whole_values_and_retains_multidimensional_pages() {
    use runmat_value::CellArray;
    let inner = Value::Tensor(
        Tensor::new_integer(
            IntegerStorage::U64(vec![u64::MAX, u64::MAX - 1]),
            vec![1, 2],
        )
        .unwrap(),
    );
    let x = Value::Cell(
        CellArray::new(
            vec![
                Value::Num(1.),
                inner.clone(),
                Value::from("three"),
                Value::Bool(true),
            ],
            2,
            2,
        )
        .unwrap(),
    );
    let result = run_container(&x, &Value::Num(3.), &[]).unwrap();
    let Value::Cell(output) = result.value() else {
        panic!("cell")
    };
    assert_eq!(output.shape(), &[3, 2]);
    assert_eq!(output.data()[1], inner);
    for index in [4, 5] {
        let Value::Tensor(empty) = &output.data()[index] else {
            panic!("empty numeric cell")
        };
        assert_eq!(empty.shape(), &[0, 0]);
        assert_eq!(empty.len(), 0);
    }
    let nested = Value::Cell(CellArray::new(vec![Value::Num(7.), Value::Num(8.)], 2, 1).unwrap());
    let fill = Value::Cell(CellArray::new(vec![nested.clone()], 1, 1).unwrap());
    let result = run_container(&x, &Value::Num(3.), &[Value::from("FillValue"), fill]).unwrap();
    let Value::Cell(output) = result.value() else {
        panic!("custom cell")
    };
    assert_eq!(output.data()[4], nested);
    let x = Value::Cell(
        CellArray::new_with_shape(
            vec![
                Value::Num(1.),
                Value::Num(2.),
                Value::Num(3.),
                Value::Num(4.),
            ],
            vec![1, 2, 2],
        )
        .unwrap(),
    );
    let result = run_container(
        &x,
        &Value::Num(3.),
        &[
            Value::from("Dimension"),
            Value::Num(3.),
            Value::from("Pattern"),
            Value::from("edge"),
        ],
    )
    .unwrap();
    let Value::Cell(output) = result.value() else {
        panic!("cell pages")
    };
    assert_eq!(output.shape(), &[1, 2, 3]);
    assert_eq!(
        output.data(),
        &[
            Value::Num(1.),
            Value::Num(2.),
            Value::Num(3.),
            Value::Num(4.),
            Value::Num(3.),
            Value::Num(4.)
        ]
    );
}

fn structure_fixture(fields: Vec<(&str, Value)>) -> runmat_value::StructValue {
    let mut result = runmat_value::UnboundedStructValueBuilder::with_capacity(fields.len());
    for (name, value) in fields {
        result.insert(name.to_owned(), value);
    }
    result.finish()
}
fn temporal_fixture(class: &str, fields: &[(&str, &[f64])], shape: &[usize]) -> Value {
    let mut builder =
        runmat_value::UnboundedObjectBuilder::with_property_capacity(class, fields.len() + 1);
    for &(name, values) in fields {
        builder.insert(
            name.to_owned(),
            Value::Tensor(Tensor::new(values.to_vec(), shape.to_vec()).unwrap()),
        );
    }
    builder.insert("Format".into(), Value::from("retained format"));
    Value::Object(builder.finish())
}
fn categorical_fixture(codes: &[f64], names: &[&str], ordinal: bool) -> Value {
    let mut builder =
        runmat_value::UnboundedObjectBuilder::with_property_capacity("categorical", 4);
    builder.insert(
        "Codes".into(),
        Value::Tensor(Tensor::new(codes.to_vec(), vec![1, codes.len()]).unwrap()),
    );
    builder.insert(
        "Categories".into(),
        Value::StringArray(
            runmat_value::StringArray::new(
                names.iter().map(|&name| name.into()).collect(),
                vec![1, names.len()],
            )
            .unwrap(),
        ),
    );
    builder.insert("Ordinal".into(), Value::Bool(ordinal));
    builder.insert("Protected".into(), Value::Bool(ordinal));
    Value::Object(builder.finish())
}
fn table_padding_fixture() -> Value {
    crate::builtins::table::table_from_columns(
        vec!["Count".into(), "Kind".into(), "Text".into()],
        vec![
            Value::Tensor(
                Tensor::new_integer(
                    IntegerStorage::U64(vec![u64::MAX, u64::MAX - 1]),
                    vec![1, 2],
                )
                .unwrap(),
            ),
            categorical_fixture(&[1.], &["A", "B"], false),
            Value::StringArray(
                runmat_value::StringArray::new(vec!["original".into()], vec![1, 1]).unwrap(),
            ),
        ],
    )
    .unwrap()
}
fn named_table_padding_fixture(names: &[&str], cell_names: bool) -> Value {
    let column = Value::Tensor(
        Tensor::new_integer(
            IntegerStorage::U64(
                (0..names.len())
                    .map(|index| u64::MAX - index as u64)
                    .collect(),
            ),
            vec![names.len(), 1],
        )
        .unwrap(),
    );
    let args = [
        column,
        Value::from("VariableNames"),
        Value::StringArray(
            runmat_value::StringArray::new(vec!["Count".to_string()], vec![1, 1]).unwrap(),
        ),
        Value::from("RowNames"),
        Value::StringArray(
            runmat_value::StringArray::new(
                names
                    .iter()
                    .map(|name| name.to_string())
                    .collect::<Vec<_>>(),
                vec![names.len(), 1],
            )
            .unwrap(),
        ),
    ];
    let args = crate::call::BuiltinArguments::from_borrowed(&args, None).unwrap();
    let table = block_on(crate::builtins::table::builtins::table_builtin(None, args)).unwrap();
    if !cell_names {
        return table;
    }
    let Value::Object(object) = table else {
        unreachable!()
    };
    let Some(Value::Struct(props)) = object.property("Properties") else {
        unreachable!()
    };
    let mut props = runmat_value::UnboundedStructValueBuilder::from_structure(props.clone());
    props.insert(
        "RowNames",
        Value::Cell(
            runmat_value::CellArray::new(
                names
                    .iter()
                    .map(|name| Value::CharArray(runmat_value::CharArray::new_row(name)))
                    .collect(),
                names.len(),
                1,
            )
            .unwrap(),
        ),
    );
    let props = Value::Struct(props.finish());
    let mut builder = runmat_value::UnboundedObjectBuilder::with_property_capacity(
        object.class_name().clone(),
        object.property_count(),
    );
    for (name, value) in object.properties().iter() {
        builder.insert(
            name.to_owned(),
            if name == "Properties" || name == "__table_properties" {
                props.clone()
            } else {
                value.clone()
            },
        );
    }
    Value::Object(builder.finish())
}
#[test]
fn trailing_named_table_padding_uses_default_names_independently_of_data_pattern() {
    for managed in [false, true] {
        for cell_names in [false, true] {
            for pattern in ["constant", "edge", "circular", "flip", "reflect"] {
                let source =
                    named_table_padding_fixture(&["Thomas", "Gordon", "Percy"], cell_names);
                let ledger = ManagedHostEffectLedger::new(1024 * 1024);
                let runtime =
                    RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                        .with_service_ports(
                            RuntimeServicePorts::default()
                                .with_parallel(Rc::new(Finite(ledger.clone()))),
                        );
                let options = [
                    Value::from("Dimension"),
                    Value::Num(1.),
                    Value::from("Pattern"),
                    Value::from(pattern),
                    Value::from("Side"),
                    Value::from("trailing"),
                ];
                let result = block_on(evaluate(
                    if managed { Some(&runtime) } else { None },
                    &source,
                    &Value::Num(6.),
                    controls::Options::parse(crate::call::FunctionArgumentView::from_slice(
                        &options,
                    ))
                    .unwrap(),
                ))
                .unwrap();
                let Value::Object(output) = result.value() else {
                    panic!("table")
                };
                let Some(Value::Struct(props)) = output.property("Properties") else {
                    panic!("properties")
                };
                let (names, names_shape) = crate::builtins::table::text_list_strings(
                    props.fields.get("RowNames").expect("row names"),
                );
                assert_eq!(
                    names,
                    &["Thomas", "Gordon", "Percy", "Row4", "Row5", "Row6"]
                );
                assert_eq!(names_shape, [6, 1]);
                assert_eq!(
                    output.property("Properties"),
                    output.property("__table_properties")
                );
                let variables = crate::builtins::table::table_variables_ref(output)
                    .unwrap()
                    .unwrap();
                let Some(Value::Tensor(count)) = variables.fields.get("Count") else {
                    panic!("native column")
                };
                for index in 0..3 {
                    assert_eq!(
                        count.numeric_value_at(index).unwrap().into_int_value(),
                        Some(IntValue::U64(u64::MAX - index as u64))
                    );
                }
                if managed {
                    let Some(Value::Cell(stored)) = props.fields.get("RowNames") else {
                        panic!("row-name cell")
                    };
                    assert!(stored.shape.is_admitted());
                    assert!(stored.data_owner().is_exact());
                }
                drop(result);
                drop(source);
                assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
            }
        }
    }
    let source = named_table_padding_fixture(&["Thomas", "Gordon", "Percy"], false);
    let fill = Value::Cell(
        runmat_value::CellArray::new(vec![Value::Int(IntValue::U64(99))], 1, 1).unwrap(),
    );
    let result =
        run_container(&source, &Value::Num(6.), &[Value::from("FillValue"), fill]).unwrap();
    let Value::Object(output) = result.value() else {
        panic!("table")
    };
    let Some(Value::Struct(props)) = output.property("Properties") else {
        panic!("properties")
    };
    let (names, _) =
        crate::builtins::table::text_list_strings(props.fields.get("RowNames").expect("row names"));
    assert_eq!(
        names,
        &["Thomas", "Gordon", "Percy", "Row4", "Row5", "Row6"]
    );
    let variables = crate::builtins::table::table_variables_ref(output)
        .unwrap()
        .unwrap();
    let Some(Value::Tensor(count)) = variables.fields.get("Count") else {
        panic!("native column")
    };
    for index in 3..6 {
        assert_eq!(
            count.numeric_value_at(index).unwrap().into_int_value(),
            Some(IntValue::U64(99))
        );
    }
    for side in ["trailing", "leading", "both"] {
        let unchanged = run_container(
            &source,
            &Value::Num(2.),
            &[Value::from("Side"), Value::from(side)],
        )
        .unwrap();
        assert_eq!(unchanged.value(), &source);
    }
    let row_names = |value: &Value| -> Vec<String> {
        let Value::Object(table) = value else {
            panic!("named table")
        };
        let Some(Value::Struct(props)) = table.property("Properties") else {
            panic!("properties")
        };
        let (names, _) = crate::builtins::table::text_list_strings(
            props.fields.get("RowNames").expect("row names"),
        );
        names
    };
    let named = named_table_padding_fixture(&["Thomas", "Gordon", "Percy"], false);
    for (side, expected) in [
        (
            "leading",
            ["Row1", "Row2", "Row3", "Thomas", "Gordon", "Percy"],
        ),
        (
            "both",
            ["Row1", "Thomas", "Gordon", "Percy", "Row5", "Row6"],
        ),
    ] {
        let padded = run_container(
            &named,
            &Value::Num(6.),
            &[Value::from("Side"), Value::from(side)],
        )
        .unwrap();
        assert_eq!(row_names(padded.value()), expected, "{side}");
    }
    let collided = run_container(
        &named_table_padding_fixture(&["Row4", "Gordon", "Percy"], false),
        &Value::Num(5.),
        &[],
    )
    .unwrap();
    assert_eq!(
        row_names(collided.value()),
        ["Row4", "Gordon", "Percy", "Row4_1", "Row5"]
    );
    let plus = named_table_padding_fixture(&["Row+4", "Row04", "Percy"], true);
    let result = run_container(&plus, &Value::Num(4.), &[]).unwrap();
    let Value::Object(table) = result.value() else {
        panic!("named table")
    };
    let Some(Value::Struct(props)) = table.property("Properties") else {
        panic!("properties")
    };
    let (names, _) =
        crate::builtins::table::text_list_strings(props.fields.get("RowNames").expect("row names"));
    assert_eq!(names, &["Row+4", "Row04", "Percy", "Row4"]);
}
#[test]
fn managed_named_row_extension_refunds_rejected_prefixes() {
    use crate::execution::{CpuCooperationPolicy, ExecutionServiceError, RuntimeExecutionService};
    use std::num::NonZeroU64;
    fn cancelled() -> crate::context::RuntimeServiceFuture<Result<(), ExecutionServiceError>> {
        Box::pin(async { Err(ExecutionServiceError::Cancelled) })
    }
    for cancel in [false, true] {
        let ledger = ManagedHostEffectLedger::new(if cancel { 1024 * 1024 } else { 1 });
        let execution = if cancel {
            RuntimeExecutionService::new().with_cpu_task_turn(
                CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
                cancelled,
            )
        } else {
            RuntimeExecutionService::new()
        };
        let runtime = RuntimeContext::new(Rc::new(execution)).with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
        let source = Value::StringArray(
            runmat_value::StringArray::new(
                vec!["Thomas".into(), "Gordon".into(), "Percy".into()],
                vec![3, 1],
            )
            .unwrap(),
        );
        let owner =
            crate::context::host_allocation::CapturedHostAllocation::capture(&runtime).unwrap();
        let error = block_on(crate::builtins::table::extend_default_row_names(
            Some(&runtime),
            &source,
            3,
            6,
            0,
            Some(&owner),
        ))
        .unwrap_err();
        if cancel {
            assert!(crate::runtime_error::error_has_control_cancellation_origin(
                &error
            ));
        }
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
        assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
        let Value::StringArray(source) = source else {
            panic!("original row-name axis");
        };
        assert_eq!(source.data(), &["Thomas", "Gordon", "Percy"]);
        assert!(source.data().iter().all(|name| !name.has_retained_claim()));
    }
}
#[test]
fn trailing_named_empty_width_padding_updates_the_shared_row_axis() {
    for managed in [false, true] {
        let Value::Object(source) =
            named_table_padding_fixture(&["Thomas", "Gordon", "Percy"], false)
        else {
            unreachable!()
        };
        let source = crate::builtins::table::table_from_columns_like(
            None,
            &source,
            vec![],
            vec![],
            Some(vec!["Thomas".into(), "Gordon".into(), "Percy".into()]),
            None,
        )
        .unwrap();
        let ledger = ManagedHostEffectLedger::new(1024 * 1024);
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(
                    RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
                );
        let result = block_on(evaluate(
            if managed { Some(&runtime) } else { None },
            &source,
            &Value::Num(6.),
            controls::Options::parse(crate::call::FunctionArgumentView::from_slice(&[])).unwrap(),
        ))
        .unwrap();
        let Value::Object(output) = result.value() else {
            panic!("table")
        };
        assert_eq!(crate::builtins::table::table_width(output).unwrap(), 0);
        assert_eq!(crate::builtins::table::table_height(output).unwrap(), 6);
        crate::builtins::table::validate_tabular_geometry(output).unwrap();
        let Some(Value::Struct(props)) = output.property("Properties") else {
            panic!("properties")
        };
        let (names, _) = crate::builtins::table::text_list_strings(
            props.fields.get("RowNames").expect("row names"),
        );
        assert_eq!(
            names,
            &["Thomas", "Gordon", "Percy", "Row4", "Row5", "Row6"]
        );
        assert_eq!(
            output.property("Properties"),
            output.property("__table_properties")
        );
        drop(result);
        drop(source);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }
}
fn timetable_padding_fixture(times: &[f64], shape: &[usize]) -> Value {
    let table = crate::builtins::table::table_from_columns(
        vec!["Data".into()],
        vec![Value::Tensor(
            Tensor::new(
                (1..=shape[0]).map(|n| n as f64).collect(),
                vec![shape[0], 1],
            )
            .unwrap(),
        )],
    )
    .unwrap();
    let Value::Object(table) = table else {
        unreachable!()
    };
    let Some(Value::Struct(props)) = table.property("Properties") else {
        unreachable!()
    };
    let mut properties = runmat_value::UnboundedStructValueBuilder::from_structure(props.clone());
    properties.insert(
        "RowTimes",
        temporal_fixture(
            "duration",
            &[(runmat_builtins::DURATION_DAYS_PROPERTY, times)],
            shape,
        ),
    );
    properties.insert(
        "DimensionNames",
        Value::StringArray(
            runmat_value::StringArray::new(vec!["Time".into(), "Variables".into()], vec![1, 2])
                .unwrap(),
        ),
    );
    let properties = Value::Struct(properties.finish());
    let mut builder = runmat_value::UnboundedObjectBuilder::with_property_capacity("timetable", 3);
    builder.insert(
        "__table_variables".into(),
        Value::Struct(
            crate::builtins::table::table_variables_ref(&table)
                .unwrap()
                .unwrap()
                .clone(),
        ),
    );
    builder.insert("__table_properties".into(), properties.clone());
    builder.insert("Properties".into(), properties);
    Value::Object(builder.finish())
}
#[test]
fn regular_duration_timetable_padding_extends_times_independently_of_data_pattern() {
    for managed in [false, true] {
        for (pattern, side, target, leading) in [
            ("constant", "trailing", 6, 0),
            ("edge", "trailing", 6, 0),
            ("circular", "trailing", 6, 0),
            ("flip", "trailing", 6, 0),
            ("reflect", "trailing", 6, 0),
            ("edge", "leading", 6, 3),
            ("constant", "both", 6, 1),
            ("circular", "both", 7, 2),
        ] {
            let source = timetable_padding_fixture(&[0., 1. / 12., 1. / 6.], &[3, 1]);
            let ledger = ManagedHostEffectLedger::new(1024 * 1024);
            let runtime =
                RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                    .with_service_ports(
                        RuntimeServicePorts::default()
                            .with_parallel(Rc::new(Finite(ledger.clone()))),
                    );
            let options = [
                Value::from("Pattern"),
                Value::from(pattern),
                Value::from("Side"),
                Value::from(side),
            ];
            let result = block_on(evaluate(
                if managed { Some(&runtime) } else { None },
                &source,
                &Value::Num(target as f64),
                controls::Options::parse(crate::call::FunctionArgumentView::from_slice(&options))
                    .unwrap(),
            ))
            .unwrap();
            let Value::Object(output) = result.value() else {
                panic!("timetable")
            };
            let Some(Value::Struct(props)) = output.property("Properties") else {
                panic!("properties")
            };
            let Some(Value::Object(times)) = props.fields.get("RowTimes") else {
                panic!("duration times")
            };
            let Some(Value::Tensor(days)) = times.property(runmat_builtins::DURATION_DAYS_PROPERTY)
            else {
                panic!("days")
            };
            assert_eq!(days.shape(), &[target, 1]);
            assert_eq!(
                days.materialize_f64(),
                (0..target)
                    .map(|n| (1. / 12.) * (n as f64 - leading as f64))
                    .collect::<Vec<_>>()
            );
            let columns = crate::builtins::table::table_variables_ref(output)
                .unwrap()
                .unwrap();
            let Some(Value::Tensor(data)) = columns.fields.get("Data") else {
                panic!("padded data")
            };
            assert_eq!(&data.materialize_f64()[leading..leading + 3], &[1., 2., 3.]);
            assert_eq!(
                times.property("Format"),
                Some(&Value::from("retained format"))
            );
            assert_eq!(
                output.property("Properties"),
                output.property("__table_properties")
            );
            drop(result);
            drop(source);
            assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
        }
    }
    // Reach the same managed row writer through the public constructor.
    // Both named cadence forms keep the first positional value as data.
    for (option, step, days) in [
        (
            "TimeStep",
            crate::builtins::duration::duration_object_from_days_tensor(
                None,
                Tensor::new(vec![0.125], vec![1, 1]).unwrap(),
                "hh:mm:ss",
            )
            .unwrap(),
            0.125,
        ),
        ("SampleRate", Value::Num(1.), 1. / 86_400.),
    ] {
        let ledger = ManagedHostEffectLedger::new(1024 * 1024);
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(
                    RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
                );
        let source = {
            let args = [
                Value::Tensor(Tensor::new(vec![5., 7., 11.], vec![3, 1]).unwrap()),
                Value::from(option),
                step,
                Value::from("VariableNames"),
                Value::from("Data"),
            ];
            let args = crate::call::BuiltinArguments::from_borrowed(&args, Some(&runtime)).unwrap();
            block_on(crate::builtins::table::builtins::timetable_builtin(
                Some(runtime.clone()),
                args,
            ))
            .unwrap()
        };
        let options = [Value::from("Side"), Value::from("both")];
        let result = block_on(evaluate(
            Some(&runtime),
            &source,
            &Value::Num(6.),
            controls::Options::parse(crate::call::FunctionArgumentView::from_slice(&options))
                .unwrap(),
        ))
        .unwrap();
        let Value::Object(output) = result.value() else {
            panic!("timetable")
        };
        let times_value = crate::builtins::table::timetable_row_times(output)
            .unwrap()
            .unwrap();
        let times =
            crate::builtins::duration::duration_tensor_from_duration_value(&times_value).unwrap();
        assert_eq!(
            times.materialize_f64(),
            [-days, 0., days, 2. * days, 3. * days, 4. * days]
        );
        let columns = crate::builtins::table::table_variables_ref(output)
            .unwrap()
            .unwrap();
        let Some(Value::Tensor(data)) = columns.fields.get("Data") else {
            panic!("padded data")
        };
        assert_eq!(data.materialize_f64(), [0., 5., 7., 11., 0., 0.]);
        drop(times);
        drop(times_value);
        drop(result);
        drop(source);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }
    {
        let ledger = ManagedHostEffectLedger::new(8 * 1024);
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(
                    RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
                );
        let input = [
            Value::Tensor(Tensor::new(vec![1.; 8192], vec![8192, 1]).unwrap()),
            Value::from("SampleRate"),
            Value::Num(1.),
        ];
        let args = crate::call::BuiltinArguments::from_borrowed(&input, Some(&runtime)).unwrap();
        let error = block_on(crate::builtins::table::builtins::timetable_builtin(
            Some(runtime),
            args,
        ))
        .expect_err("the named cadence must not create an unmetered row axis");
        assert_eq!(
            error.identifier(),
            Some("RunMat:timetable:AllocationFailed")
        );
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }
    let stride_limit = (1_u64 << 53) as f64;
    for (times, shape) in [
        (vec![], vec![0, 1]),
        (vec![0.], vec![1, 1]),
        (vec![0., 1., 3.], vec![3, 1]),
        (vec![0., 2., 1.], vec![3, 1]),
        (vec![0., 1., f64::NAN], vec![3, 1]),
        (vec![0., f64::MAX, f64::INFINITY], vec![3, 1]),
        (vec![0., 1., 2., 3.], vec![2, 2]),
        (
            vec![stride_limit - 1., stride_limit, stride_limit],
            vec![3, 1],
        ),
    ] {
        assert!(run_container(
            &timetable_padding_fixture(&times, &shape),
            &Value::Num(6.),
            &[]
        )
        .is_err());
    }
    for (times, side) in [
        ([-stride_limit, -stride_limit + 1.], "leading"),
        ([stride_limit - 1., stride_limit], "trailing"),
    ] {
        let source = timetable_padding_fixture(&times, &[2, 1]);
        let ledger = ManagedHostEffectLedger::new(1024 * 1024);
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(
                    RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
                );
        let options = [Value::from("Side"), Value::from(side)];
        let error = block_on(evaluate(
            Some(&runtime),
            &source,
            &Value::Num(3.),
            controls::Options::parse(crate::call::FunctionArgumentView::from_slice(&options))
                .unwrap(),
        ))
        .unwrap_err();
        assert!(error.message().contains("strictly increasing"));
        drop(source);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }
}
#[test]
fn table_padding_uses_observation_axis_and_retains_canonical_metadata() {
    let source = table_padding_fixture();
    let Value::Object(original) = &source else {
        unreachable!()
    };
    let fill = Value::Cell(
        runmat_value::CellArray::new(
            vec![
                Value::Int(IntValue::U64(u64::MAX - 2)),
                Value::from("C"),
                Value::from("filled"),
            ],
            1,
            3,
        )
        .unwrap(),
    );
    let result = run_container(
        &source,
        &Value::Num(4.),
        &[
            Value::from("Side"),
            Value::from("both"),
            Value::from("FillValue"),
            fill,
        ],
    )
    .unwrap();
    let Value::Object(output) = result.value() else {
        panic!("table")
    };
    assert_eq!(crate::builtins::table::table_height(output).unwrap(), 4);
    assert_eq!(
        output.property("Properties"),
        original.property("Properties")
    );
    assert_eq!(
        output.property("Properties"),
        output.property("__table_properties")
    );
    let variables = crate::builtins::table::table_variables_ref(output)
        .unwrap()
        .unwrap();
    let Value::Tensor(count) = variables.fields.get("Count").unwrap() else {
        panic!("native count")
    };
    assert_eq!(count.shape(), &[4, 2]);
    for (index, expected) in [
        u64::MAX - 2,
        u64::MAX,
        u64::MAX - 2,
        u64::MAX - 2,
        u64::MAX - 2,
        u64::MAX - 1,
        u64::MAX - 2,
        u64::MAX - 2,
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(
            count.numeric_value_at(index).unwrap().into_int_value(),
            Some(IntValue::U64(expected))
        );
    }
    let Value::Object(kind) = variables.fields.get("Kind").unwrap() else {
        panic!("categorical")
    };
    let Some(Value::Tensor(codes)) = kind.property("Codes") else {
        panic!("codes")
    };
    assert_eq!(codes.materialize_f64(), [3., 1., 3., 3.]);
    let Value::StringArray(text) = variables.fields.get("Text").unwrap() else {
        panic!("text")
    };
    assert_eq!(text.data(), &["filled", "original", "filled", "filled"]);
    for pattern in ["constant", "edge", "circular", "flip", "reflect"] {
        let result = run_container(
            &source,
            &Value::Num(3.),
            &[Value::from("Pattern"), Value::from(pattern)],
        )
        .unwrap();
        let Value::Object(output) = result.value() else {
            panic!("table")
        };
        assert_eq!(crate::builtins::table::table_height(output).unwrap(), 3);
    }
}
#[test]
fn managed_table_padding_releases_new_columns_and_generation() {
    let source = table_padding_fixture();
    let ledger = ManagedHostEffectLedger::new(1024 * 1024);
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
    let result = block_on(evaluate(
        Some(&runtime),
        &source,
        &Value::Num(3.),
        controls::Options::parse(crate::call::FunctionArgumentView::from_slice(&[])).unwrap(),
    ))
    .unwrap();
    let Value::Object(output) = result.value() else {
        panic!("table")
    };
    assert_eq!(crate::builtins::table::table_height(output).unwrap(), 3);
    assert_eq!(
        output.property("Properties"),
        output.property("__table_properties")
    );
    assert!(ledger.snapshot().live_reserved_bytes > 0);
    drop(result);
    drop(source);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}
#[test]
fn managed_empty_width_padding_updates_only_canonical_geometry_and_time_axis() {
    for timetable in [false, true] {
        let source = if timetable {
            timetable_padding_fixture(&[0., 1., 2.], &[3, 1])
        } else {
            table_padding_fixture()
        };
        let Value::Object(base) = source else {
            unreachable!()
        };
        let rows = if timetable { vec![0, 1, 2] } else { vec![0] };
        let source = crate::builtins::table::table_from_columns_like(
            None,
            &base,
            vec![],
            vec![],
            None,
            Some(&rows),
        )
        .unwrap();
        // Ordinary temporal selection retains the original class/key owners.
        // Retire this base now rather than keep a shadowed owner through the
        // managed phase and its final reclamation assertion.
        drop(base);
        let source = if timetable {
            // Consume the intermediate table. Borrowing it here would leave
            // a shadowed Value retaining its original RowTimes until loop end.
            let Value::Object(object) = source else {
                unreachable!()
            };
            let mut legacy = runmat_value::UnboundedObjectBuilder::with_property_capacity(
                object.class_name().clone(),
                object.property_count() - 1,
            );
            for (name, value) in object
                .properties()
                .iter()
                .filter(|(name, _)| *name != "__table_empty_height")
            {
                legacy.insert(name.to_owned(), value.clone());
            }
            Value::Object(legacy.finish())
        } else {
            source
        };
        // Keep one explicit time-axis alias to witness its exact metadata
        // promotion independently of the padded output's allocation owners.
        let axis_alias = if timetable {
            let Value::Object(object) = &source else {
                unreachable!()
            };
            let Some(Value::Struct(props)) = object.property("Properties") else {
                unreachable!()
            };
            let Some(Value::Object(axis)) = props.fields.get("RowTimes") else {
                unreachable!()
            };
            Some(axis.clone())
        } else {
            None
        };
        let axis_metadata = axis_alias
            .as_ref()
            .map(|axis| {
                let quote = axis.unclaimed_metadata_quote().unwrap();
                crate::context::host_allocation::HostAllocationPlan::retained_exact_output_bytes(
                    u64::try_from(quote.requested_bytes).unwrap(),
                    quote.retained_claims,
                )
                .unwrap()
            })
            .unwrap_or(0);
        let ledger = ManagedHostEffectLedger::new(1024 * 1024);
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(
                    RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
                );
        let result = block_on(evaluate(
            Some(&runtime),
            &source,
            &Value::Num(5.),
            controls::Options::parse(crate::call::FunctionArgumentView::from_slice(&[])).unwrap(),
        ))
        .unwrap();
        let Value::Object(output) = result.value() else {
            panic!("empty-width output")
        };
        assert_eq!(crate::builtins::table::table_height(output).unwrap(), 5);
        assert_eq!(crate::builtins::table::table_width(output).unwrap(), 0);
        assert_eq!(
            output.property("__table_empty_height"),
            Some(&Value::Int(IntValue::U64(5)))
        );
        assert!(output
            .properties()
            .entries()
            .iter()
            .find(|entry| entry.key().as_str() == "__table_empty_height")
            .unwrap()
            .key()
            .has_retained_claim());
        let array = block_on(
            crate::builtins::table::builtins::conversions::extractors::table2array_builtin(
                Some(runtime.clone()),
                Value::Object(output.clone()),
            ),
        )
        .unwrap();
        let Value::Tensor(array) = array else {
            panic!("empty-width array conversion")
        };
        assert_eq!(array.shape(), &[5, 0]);
        let cells = block_on(
            crate::builtins::table::builtins::conversions::extractors::table2cell_builtin(
                Some(runtime.clone()),
                Value::Object(output.clone()),
            ),
        )
        .unwrap();
        let Value::Cell(cells) = cells else {
            panic!("empty-width cell conversion")
        };
        assert!(cells.shape.is_admitted());
        assert_eq!(&*cells.shape, &[5, 0]);
        drop(array);
        drop(cells);
        assert!(ledger.snapshot().live_reserved_bytes > 0);
        drop(result);
        drop(source);
        assert_eq!(ledger.snapshot().live_reserved_bytes, axis_metadata);
        if let Some(axis) = &axis_alias {
            assert!(axis_metadata > 0);
            assert_eq!(axis.unclaimed_metadata_quote().unwrap().requested_bytes, 0);
        }
        drop(axis_alias);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }
}
#[test]
fn observation_replacement_validates_explicit_axes_without_extrapolating() {
    let source = table_padding_fixture();
    let two = run_container(&source, &Value::Num(2.), &[]).unwrap();
    let three = run_container(&source, &Value::Num(3.), &[]).unwrap();
    let Value::Object(two) = two.value() else {
        panic!("table")
    };
    let Value::Object(three) = three.value() else {
        panic!("table")
    };
    let columns = || {
        crate::execution::RootedValue::in_optional_context(
            Value::Struct(
                crate::builtins::table::table_variables_ref(three)
                    .unwrap()
                    .unwrap()
                    .clone(),
            ),
            None,
        )
        .unwrap()
    };
    let names = crate::execution::RootedValue::in_optional_context(
        Value::StringArray(
            runmat_value::StringArray::new(
                vec!["one".into(), "two".into(), "three".into()],
                vec![3, 1],
            )
            .unwrap(),
        ),
        None,
    )
    .unwrap();
    let result = crate::builtins::table::table_replace_observations_owned(
        None,
        two,
        columns(),
        3,
        Some(names),
        None,
    )
    .unwrap();
    let Value::Object(output) = result.value() else {
        panic!("table")
    };
    assert_eq!(crate::builtins::table::table_height(output).unwrap(), 3);
    assert_eq!(
        output.property("Properties"),
        output.property("__table_properties")
    );
    assert_eq!(crate::builtins::table::table_height(two).unwrap(), 2);
    drop(result);
    assert!(crate::builtins::table::table_replace_observations_owned(
        None,
        two,
        columns(),
        4,
        None,
        None
    )
    .is_err());

    let Some(Value::Struct(props)) = two.property("Properties") else {
        panic!("properties")
    };
    let mut properties = runmat_value::UnboundedStructValueBuilder::from_structure(props.clone());
    properties.insert(
        "RowTimes",
        temporal_fixture(
            "duration",
            &[(runmat_builtins::DURATION_DAYS_PROPERTY, &[0., 2.])],
            &[2, 1],
        ),
    );
    let properties = Value::Struct(properties.finish());
    let mut builder = runmat_value::UnboundedObjectBuilder::with_property_capacity("timetable", 3);
    builder.insert(
        "__table_variables".into(),
        Value::Struct(
            crate::builtins::table::table_variables_ref(two)
                .unwrap()
                .unwrap()
                .clone(),
        ),
    );
    builder.insert("__table_properties".into(), properties.clone());
    builder.insert("Properties".into(), properties);
    let timetable = builder.finish();
    assert!(crate::builtins::table::table_replace_observations_owned(
        None,
        &timetable,
        columns(),
        3,
        None,
        None
    )
    .is_err());
    let times = temporal_fixture(
        "duration",
        &[(runmat_builtins::DURATION_DAYS_PROPERTY, &[0., 2., 4.])],
        &[3, 1],
    );
    let times = crate::execution::RootedValue::in_optional_context(times, None).unwrap();
    let result = crate::builtins::table::table_replace_observations_owned(
        None,
        &timetable,
        columns(),
        3,
        None,
        Some(times),
    )
    .unwrap();
    let Value::Object(output) = result.value() else {
        panic!("timetable")
    };
    assert_eq!(crate::builtins::table::table_height(output).unwrap(), 3);
    assert_eq!(
        output.property("Properties"),
        output.property("__table_properties")
    );
    drop(result);
    assert!(run_container(&Value::Object(timetable.clone()), &Value::Num(3.), &[]).is_ok());
    let bad_times = temporal_fixture(
        "duration",
        &[(
            runmat_builtins::DURATION_DAYS_PROPERTY,
            &[0., 1., 2., 3., 4., 5.],
        )],
        &[3, 2],
    );
    let bad_times = crate::execution::RootedValue::in_optional_context(bad_times, None).unwrap();
    assert!(crate::builtins::table::table_replace_observations_owned(
        None,
        &timetable,
        columns(),
        3,
        None,
        Some(bad_times)
    )
    .is_err());
    // Legacy temporal scalar components remain valid without constructing a
    // temporary Tensor during managed axis validation.
    let mut scalar = runmat_value::UnboundedObjectBuilder::with_property_capacity("duration", 1);
    scalar.insert(
        runmat_builtins::DURATION_DAYS_PROPERTY.into(),
        Value::Num(0.),
    );
    let scalar =
        crate::execution::RootedValue::in_optional_context(Value::Object(scalar.finish()), None)
            .unwrap();
    let Value::Object(original) = &source else {
        unreachable!()
    };
    let single_columns = crate::execution::RootedValue::in_optional_context(
        Value::Struct(
            crate::builtins::table::table_variables_ref(original)
                .unwrap()
                .unwrap()
                .clone(),
        ),
        None,
    )
    .unwrap();
    let ledger = ManagedHostEffectLedger::new(1024 * 1024);
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
    // Managed replacement promotes the source's immutable metadata owners
    // in place. Quote them before admission so the surviving source alias's
    // exact retained reservation is distinguishable from output backing.
    let metadata = timetable.unclaimed_metadata_quote().unwrap();
    let retained_metadata =
        crate::context::host_allocation::HostAllocationPlan::retained_exact_output_bytes(
            u64::try_from(metadata.requested_bytes).unwrap(),
            metadata.retained_claims,
        )
        .unwrap();
    assert!(retained_metadata > 0);
    let single = crate::builtins::table::table_replace_observations_owned(
        Some(&runtime),
        &timetable,
        single_columns,
        1,
        None,
        Some(scalar),
    )
    .unwrap();
    let Value::Object(output) = single.value() else {
        panic!("scalar timetable")
    };
    assert_eq!(crate::builtins::table::table_height(output).unwrap(), 1);
    drop(single);
    assert_eq!(ledger.snapshot().live_reserved_bytes, retained_metadata);
    assert_eq!(
        timetable
            .unclaimed_metadata_quote()
            .unwrap()
            .requested_bytes,
        0
    );
    // The earlier ordinary results have already been dropped. This source
    // is now the last alias retaining the promoted class and property keys.
    drop(timetable);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}
#[test]
fn categorical_padding_preserves_dictionary_undefined_values_and_metadata() {
    for ordinal in [false, true] {
        let source = categorical_fixture(&[1., f64::NAN, 2.], &["low", "high"], ordinal);
        for pattern in [
            None,
            Some("edge"),
            Some("circular"),
            Some("flip"),
            Some("reflect"),
        ] {
            let options = pattern
                .map(|pattern| vec![Value::from("Pattern"), Value::from(pattern)])
                .unwrap_or_default();
            let result = run_container(&source, &Value::Num(6.), &options).unwrap();
            let Value::Object(output) = result.value() else {
                panic!("categorical")
            };
            let Value::Object(original) = &source else {
                unreachable!()
            };
            for property in ["Categories", "Ordinal", "Protected"] {
                assert_eq!(output.property(property), original.property(property));
            }
            let Some(Value::Tensor(values)) = output.property("Codes") else {
                panic!("codes")
            };
            let values = values.materialize_f64();
            assert_eq!(values[0], 1.);
            assert!(values[1].is_nan());
            assert_eq!(values[2], 2.);
            let expected: [f64; 3] = match pattern {
                None => [f64::NAN; 3],
                Some("edge") => [2.; 3],
                Some("circular") => [1., f64::NAN, 2.],
                Some("flip") => [2., f64::NAN, 1.],
                _ => [f64::NAN, 1., f64::NAN],
            };
            for (&value, &expected) in values[3..].iter().zip(&expected) {
                assert!(value == expected || value.is_nan() && expected.is_nan());
            }
        }
        for fill in [
            Value::from("high"),
            Value::CharArray(runmat_value::CharArray::new_row("high")),
            categorical_fixture(&[2.], &["low", "high"], ordinal),
        ] {
            let result =
                run_container(&source, &Value::Num(4.), &[Value::from("FillValue"), fill]).unwrap();
            let Value::Object(output) = result.value() else {
                panic!("categorical")
            };
            let Some(Value::Tensor(values)) = output.property("Codes") else {
                panic!("codes")
            };
            assert_eq!(values.materialize_f64()[3], 2.);
        }
        for fill in [
            Value::from(""),
            Value::String(runmat_value::StringElement::Missing),
        ] {
            let result =
                run_container(&source, &Value::Num(4.), &[Value::from("FillValue"), fill]).unwrap();
            let Value::Object(output) = result.value() else {
                panic!("categorical")
            };
            let Some(Value::Tensor(values)) = output.property("Codes") else {
                panic!("codes")
            };
            assert!(values.materialize_f64()[3].is_nan());
        }
        let new_category = run_container(
            &source,
            &Value::Num(4.),
            &[Value::from("FillValue"), Value::from("new")],
        );
        if ordinal {
            assert!(new_category.is_err());
        } else {
            let result = new_category.unwrap();
            let Value::Object(output) = result.value() else {
                panic!("categorical")
            };
            let Some(Value::Tensor(values)) = output.property("Codes") else {
                panic!("codes")
            };
            assert_eq!(values.materialize_f64()[3], 3.);
            let Some(Value::StringArray(names)) = output.property("Categories") else {
                panic!("dictionary")
            };
            assert_eq!(names.data(), &["low", "high", "new"]);
        }
    }
}
#[test]
fn managed_categorical_padding_releases_new_code_and_object_backing() {
    for new_category in [false, true] {
        let source = categorical_fixture(&[1., 2.], &["low", "high"], !new_category);
        let ledger = ManagedHostEffectLedger::new(1024 * 1024);
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(
                    RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
                );
        let options = if new_category {
            vec![Value::from("FillValue"), Value::from("new")]
        } else {
            vec![]
        };
        let result = block_on(evaluate(
            Some(&runtime),
            &source,
            &Value::Num(4.),
            controls::Options::parse(crate::call::FunctionArgumentView::from_slice(&options))
                .unwrap(),
        ))
        .unwrap();
        let Value::Object(output) = result.value() else {
            panic!("categorical")
        };
        let Some(Value::Tensor(values)) = output.property("Codes") else {
            panic!("codes")
        };
        assert_eq!(values.shape(), &[1, 4]);
        assert!(values.materialize_f64()[2..]
            .iter()
            .all(|value| if new_category {
                *value == 3.
            } else {
                value.is_nan()
            }));
        if new_category {
            let Some(Value::StringArray(names)) = output.property("Categories") else {
                panic!("dictionary")
            };
            assert!(names.data().iter().all(|value| value.has_retained_claim()));
            assert_eq!(names.data(), &["low", "high", "new"]);
        }
        assert!(ledger.snapshot().live_reserved_bytes > 0);
        drop(result);
        drop(source);
        drop(options);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }
}
#[test]
fn managed_categorical_dictionary_extension_refunds_rejected_prefixes() {
    use crate::execution::{CpuCooperationPolicy, ExecutionServiceError, RuntimeExecutionService};
    use std::num::NonZeroU64;
    fn cancelled() -> crate::context::RuntimeServiceFuture<Result<(), ExecutionServiceError>> {
        Box::pin(async { Err(ExecutionServiceError::Cancelled) })
    }
    for cancel in [false, true] {
        let ledger = ManagedHostEffectLedger::new(if cancel { 1024 * 1024 } else { 1 });
        let execution = if cancel {
            RuntimeExecutionService::new().with_cpu_task_turn(
                CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
                cancelled,
            )
        } else {
            RuntimeExecutionService::new()
        };
        let runtime = RuntimeContext::new(Rc::new(execution)).with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
        let source =
            runmat_value::StringArray::new(vec!["one".into(), "two".into()], vec![1, 2]).unwrap();
        let label = Value::CharArray(runmat_value::CharArray::new_row("three"));
        let error = block_on(crate::builtins::table::append_categorical_category(
            Some(&runtime),
            &source,
            &label,
        ))
        .unwrap_err();
        if cancel {
            assert!(crate::runtime_error::error_has_control_cancellation_origin(
                &error
            ));
        }
        drop(source);
        drop(label);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }
}
#[test]
fn temporal_padding_preserves_components_metadata_and_class_specific_defaults() {
    for (class, fields, missing) in [
        (
            "datetime",
            vec![(runmat_builtins::DATETIME_SERIAL_PROPERTY, &[10., 20.][..])],
            true,
        ),
        (
            "duration",
            vec![(runmat_builtins::DURATION_DAYS_PROPERTY, &[1., 2.][..])],
            false,
        ),
        (
            "calendarDuration",
            vec![
                (runmat_builtins::CALENDAR_MONTHS_PROPERTY, &[1., 2.][..]),
                (runmat_builtins::CALENDAR_DAYS_PROPERTY, &[3., 4.][..]),
            ],
            false,
        ),
    ] {
        let source = temporal_fixture(class, &fields, &[1, 2]);
        for pattern in [
            None,
            Some("circular"),
            Some("flip"),
            Some("reflect"),
            Some("edge"),
        ] {
            let options = pattern
                .map(|pattern| vec![Value::from("Pattern"), Value::from(pattern)])
                .unwrap_or_default();
            let result = run_container(&source, &Value::Num(5.), &options).unwrap();
            let Value::Object(output) = result.value() else {
                panic!("temporal object")
            };
            assert_eq!(output.class_name().display_name(), class);
            assert_eq!(
                output.property("Format"),
                Some(&Value::from("retained format"))
            );
            for &(name, original) in &fields {
                let Some(Value::Tensor(values)) = output.property(name) else {
                    panic!("component")
                };
                assert_eq!(values.shape(), &[1, 5]);
                let values = values.materialize_f64();
                assert_eq!(&values[..2], original);
                if let Some(pattern) = pattern {
                    let indices = match pattern {
                        "circular" | "reflect" => [0, 1, 0],
                        "flip" => [1, 0, 0],
                        _ => [1, 1, 1],
                    };
                    assert_eq!(&values[2..], &indices.map(|index| original[index]));
                } else {
                    assert!(values[2..].iter().all(|value| if missing {
                        value.is_nan()
                    } else {
                        *value == 0.
                    }));
                }
            }
        }
        let fill_fields = fields
            .iter()
            .map(|&(name, _)| (name, &[99.][..]))
            .collect::<Vec<_>>();
        let fill = temporal_fixture(class, &fill_fields, &[1, 1]);
        let result =
            run_container(&source, &Value::Num(3.), &[Value::from("FillValue"), fill]).unwrap();
        let Value::Object(output) = result.value() else {
            panic!("filled temporal")
        };
        for &(name, _) in &fields {
            let Some(Value::Tensor(values)) = output.property(name) else {
                panic!("component")
            };
            assert_eq!(values.materialize_f64()[2], 99.);
        }
        assert!(run_container(
            &source,
            &Value::Num(3.),
            &[Value::from("FillValue"), source.clone()]
        )
        .is_err());
    }
}
#[test]
fn managed_temporal_padding_owns_components_and_object_generation() {
    for (class, fields) in [
        (
            "datetime",
            vec![(runmat_builtins::DATETIME_SERIAL_PROPERTY, &[10., 20.][..])],
        ),
        (
            "duration",
            vec![(runmat_builtins::DURATION_DAYS_PROPERTY, &[1., 2.][..])],
        ),
        (
            "calendarDuration",
            vec![
                (runmat_builtins::CALENDAR_MONTHS_PROPERTY, &[1., 2.][..]),
                (runmat_builtins::CALENDAR_DAYS_PROPERTY, &[3., 4.][..]),
            ],
        ),
    ] {
        let source = temporal_fixture(class, &fields, &[1, 2]);
        let ledger = ManagedHostEffectLedger::new(1024 * 1024);
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(
                    RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
                );
        let result = block_on(evaluate(
            Some(&runtime),
            &source,
            &Value::Num(5.),
            controls::Options::parse(crate::call::FunctionArgumentView::from_slice(&[])).unwrap(),
        ))
        .unwrap();
        let Value::Object(output) = result.value() else {
            panic!("temporal object")
        };
        for &(name, _) in &fields {
            let Some(Value::Tensor(values)) = output.property(name) else {
                panic!("component")
            };
            assert_eq!(values.shape(), &[1, 5]);
        }
        assert!(ledger.snapshot().live_reserved_bytes > 0);
        drop(result);
        drop(source);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }
}
#[test]
fn structure_padding_uses_default_and_matching_custom_fields_without_resizing_contents() {
    let payload = Value::Tensor(
        Tensor::new_integer(
            IntegerStorage::U64(vec![u64::MAX, u64::MAX - 1]),
            vec![1, 2],
        )
        .unwrap(),
    );
    let source = Value::Struct(structure_fixture(vec![
        ("Count", Value::Int(IntValue::U64(u64::MAX))),
        ("Payload", payload.clone()),
    ]));
    let result = run_container(&source, &Value::Num(3.), &[]).unwrap();
    let Value::StructArray(output) = result.value() else {
        panic!("structure array")
    };
    assert_eq!(output.shape(), &[3, 1]);
    assert_eq!(
        output.field_names().collect::<Vec<_>>(),
        ["Count", "Payload"]
    );
    assert_eq!(output.field_values("Payload").unwrap()[0], payload);
    for field in ["Count", "Payload"] {
        for value in &output.field_values(field).unwrap()[1..] {
            let Value::Tensor(value) = value else {
                panic!("empty default")
            };
            assert_eq!(value.shape(), &[0, 0]);
            assert_eq!(value.len(), 0);
        }
    }
    let fill = Value::Struct(structure_fixture(vec![
        ("Payload", Value::from("padded")),
        ("Count", Value::Int(IntValue::U64(u64::MAX - 2))),
    ]));
    let result =
        run_container(&source, &Value::Num(2.), &[Value::from("FillValue"), fill]).unwrap();
    let Value::StructArray(output) = result.value() else {
        panic!("custom structure array")
    };
    assert_eq!(
        output.field_names().collect::<Vec<_>>(),
        ["Count", "Payload"]
    );
    assert_eq!(
        output.field_values("Count").unwrap(),
        &[
            Value::Int(IntValue::U64(u64::MAX)),
            Value::Int(IntValue::U64(u64::MAX - 2))
        ]
    );
    assert_eq!(
        output.field_values("Payload").unwrap()[1],
        Value::from("padded")
    );
    let bad = Value::Struct(structure_fixture(vec![
        ("Count", Value::Num(1.)),
        ("Other", Value::Num(2.)),
    ]));
    assert!(run_container(&source, &Value::Num(3.), &[Value::from("FillValue"), bad]).is_err());
}
#[test]
fn structure_padding_repeats_elements_and_normalizes_scalar_outputs() {
    let first = structure_fixture(vec![("Count", Value::Int(IntValue::U64(u64::MAX)))]);
    let second = structure_fixture(vec![("Count", Value::Int(IntValue::U64(u64::MAX - 1)))]);
    let source = Value::StructArray(
        runmat_value::StructArray::new(vec![first, second], vec![1, 2]).unwrap(),
    );
    for (pattern, expected) in [
        ("edge", [0, 1, 1, 1, 1]),
        ("circular", [0, 1, 0, 1, 0]),
        ("flip", [0, 1, 1, 0, 0]),
        ("reflect", [0, 1, 0, 1, 0]),
    ] {
        let result = run_container(
            &source,
            &Value::Num(5.),
            &[Value::from("Pattern"), Value::from(pattern)],
        )
        .unwrap();
        let Value::StructArray(output) = result.value() else {
            panic!("repeated structures")
        };
        for (index, &selected) in expected.iter().enumerate() {
            assert_eq!(
                output.field_values("Count").unwrap()[index],
                Value::Int(IntValue::U64(u64::MAX - selected))
            );
        }
    }
    let empty = Value::StructArray(
        runmat_value::StructArray::empty(vec!["Count".into()], vec![0, 1]).unwrap(),
    );
    let result = run_container(&empty, &Value::Num(1.), &[]).unwrap();
    let Value::Struct(output) = result.value() else {
        panic!("canonical scalar structure")
    };
    let Value::Tensor(empty) = output.fields.get("Count").unwrap() else {
        panic!("empty field")
    };
    assert_eq!(empty.shape(), &[0, 0]);
    let no_fields = Value::Struct(structure_fixture(vec![]));
    let result = run_container(&no_fields, &Value::Num(4.), &[]).unwrap();
    let Value::StructArray(output) = result.value() else {
        panic!("no-field structures")
    };
    assert_eq!(output.shape(), &[4, 1]);
    assert_eq!(output.field_names().len(), 0);
    let source = Value::StructArray(
        runmat_value::StructArray::new(
            (0..4)
                .map(|index| {
                    structure_fixture(vec![("Count", Value::Int(IntValue::U64(u64::MAX - index)))])
                })
                .collect(),
            vec![1, 2, 2],
        )
        .unwrap(),
    );
    let result = run_container(
        &source,
        &Value::Num(3.),
        &[
            Value::from("Dimension"),
            Value::Num(3.),
            Value::from("Pattern"),
            Value::from("circular"),
        ],
    )
    .unwrap();
    let Value::StructArray(output) = result.value() else {
        panic!("structure pages")
    };
    assert_eq!(output.shape(), &[1, 2, 3]);
    assert_eq!(
        output.field_values("Count").unwrap(),
        &[
            Value::Int(IntValue::U64(u64::MAX)),
            Value::Int(IntValue::U64(u64::MAX - 1)),
            Value::Int(IntValue::U64(u64::MAX - 2)),
            Value::Int(IntValue::U64(u64::MAX - 3)),
            Value::Int(IntValue::U64(u64::MAX)),
            Value::Int(IntValue::U64(u64::MAX - 1))
        ]
    );
}

use crate::context::{
    host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeParallelResources,
    RuntimeParallelService, RuntimeServicePorts,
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
#[test]
fn managed_padding_retains_only_exact_final_output_and_releases_alias_claims() {
    let ledger = ManagedHostEffectLedger::new(1024 * 1024);
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
    let input = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1]).unwrap(),
    );
    let output = block_on(numeric::evaluate(
        Some(&runtime),
        &input,
        &Value::Num(4.),
        controls::Options::parse(crate::call::FunctionArgumentView::from_slice(&[])).unwrap(),
    ))
    .unwrap();
    let bytes = crate::context::host_allocation::HostAllocationPlan::retained_tensor_bytes(
        NumericDType::U64,
        &[4, 1],
    )
    .unwrap();
    assert_eq!(ledger.snapshot().live_reserved_bytes, bytes);
    let alias = output.clone();
    drop(output);
    assert_eq!(ledger.snapshot().live_reserved_bytes, bytes);
    drop(alias);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn managed_complex_padding_keeps_single_nan_payload_and_signed_zero() {
    let nan = f32::from_bits(0x7fc00123);
    let input = Value::ComplexTensor(
        runmat_value::ComplexTensor::from_f32(vec![(nan, -0.0)], vec![1, 1]).unwrap(),
    );
    let ledger = ManagedHostEffectLedger::new(1024 * 1024);
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
    let options = [Value::from("Pattern"), Value::from("edge")];
    let result = block_on(numeric::evaluate(
        Some(&runtime),
        &input,
        &Value::Num(4.),
        controls::Options::parse(crate::call::FunctionArgumentView::from_slice(&options)).unwrap(),
    ))
    .unwrap();
    let Value::ComplexTensor(output) = &result else {
        panic!("complex")
    };
    for index in 0..4 {
        let (runmat_value::NumericScalar::F32(real), runmat_value::NumericScalar::F32(imaginary)) =
            output.numeric_value_at(index).unwrap()
        else {
            panic!("single components")
        };
        assert_eq!(real.to_bits(), nan.to_bits());
        assert_eq!(imaginary.to_bits(), (-0.0f32).to_bits());
    }
    let bytes = crate::context::host_allocation::HostAllocationPlan::retained_complex_tensor_bytes(
        NumericDType::F32,
        &[4, 1],
    )
    .unwrap();
    assert_eq!(ledger.snapshot().live_reserved_bytes, bytes);
    drop(result);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}
#[test]
fn managed_padding_rolls_back_capacity_and_typed_turn_cancellation() {
    use crate::execution::{CpuCooperationPolicy, ExecutionServiceError, RuntimeExecutionService};
    use std::num::NonZeroU64;
    fn cancelled() -> crate::context::RuntimeServiceFuture<Result<(), ExecutionServiceError>> {
        Box::pin(async { Err(ExecutionServiceError::Cancelled) })
    }
    for cancel in [false, true] {
        let ledger = ManagedHostEffectLedger::new(if cancel { 1024 * 1024 } else { 1 });
        let execution = if cancel {
            RuntimeExecutionService::new().with_cpu_task_turn(
                CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
                cancelled,
            )
        } else {
            RuntimeExecutionService::new()
        };
        let runtime = RuntimeContext::new(Rc::new(execution)).with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
        let error = block_on(numeric::evaluate(
            Some(&runtime),
            &Value::Num(1.),
            &Value::Num(4.),
            controls::Options::parse(crate::call::FunctionArgumentView::from_slice(&[])).unwrap(),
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
fn managed_structure_padding_uses_exact_columns_and_releases_all_new_backing() {
    let input = Value::Struct(structure_fixture(vec![
        ("Count", Value::Int(IntValue::U64(u64::MAX))),
        ("Payload", Value::from("original")),
    ]));
    let ledger = ManagedHostEffectLedger::new(1024 * 1024);
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
    let result = block_on(evaluate(
        Some(&runtime),
        &input,
        &Value::Num(3.),
        controls::Options::parse(crate::call::FunctionArgumentView::from_slice(&[])).unwrap(),
    ))
    .unwrap();
    let Value::StructArray(output) = result.value() else {
        panic!("structure array")
    };
    assert!(output.shape_owner().is_admitted());
    for (_, column) in output.column_owners() {
        assert!(column.is_exact());
        assert_eq!(column.len(), 3);
    }
    assert_eq!(
        output.field_values("Count").unwrap()[0],
        Value::Int(IntValue::U64(u64::MAX))
    );
    assert!(ledger.snapshot().live_reserved_bytes > 0);
    drop(result);
    drop(input);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn managed_text_and_cell_padding_retain_exact_backing_and_source_text_owners() {
    use runmat_value::{CellArray, CharArray, StringArray};
    for input in [
        Value::CharArray(CharArray::new_row("ab")),
        Value::StringArray(
            StringArray::new(vec!["alpha".into(), "beta".into()], vec![1, 2]).unwrap(),
        ),
        Value::Cell(
            CellArray::new(
                vec![Value::Int(IntValue::U64(u64::MAX)), Value::Num(2.)],
                1,
                2,
            )
            .unwrap(),
        ),
    ] {
        let ledger = ManagedHostEffectLedger::new(1024 * 1024);
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(
                    RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
                );
        let options = [Value::from("Pattern"), Value::from("flip")];
        let result = block_on(evaluate(
            Some(&runtime),
            &input,
            &Value::Num(5.),
            controls::Options::parse(crate::call::FunctionArgumentView::from_slice(&options))
                .unwrap(),
        ))
        .unwrap();
        match result.value() {
            Value::CharArray(value) => {
                assert!(value.data_owner().is_exact());
                assert!(value.shape.is_admitted());
            }
            Value::StringArray(value) => {
                assert!(value.data_owner().is_exact());
                assert!(value.shape.is_admitted());
                assert!(value
                    .data()
                    .iter()
                    .all(|text| text.capacity() == 0 || text.has_retained_claim()));
            }
            Value::Cell(value) => {
                assert!(value.data_owner().is_exact());
                assert!(value.shape.is_admitted());
                assert_eq!(value.data()[0], Value::Int(IntValue::U64(u64::MAX)));
            }
            _ => panic!("container output"),
        };
        assert!(ledger.snapshot().live_reserved_bytes > 0);
        let alias = result.value().clone();
        drop(result);
        assert!(ledger.snapshot().live_reserved_bytes > 0);
        drop(alias);
        drop(input);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }
}
#[test]
fn managed_container_capacity_and_turn_cancellation_refund_unpublished_backing() {
    use crate::execution::{CpuCooperationPolicy, ExecutionServiceError, RuntimeExecutionService};
    use std::num::NonZeroU64;
    fn cancelled() -> crate::context::RuntimeServiceFuture<Result<(), ExecutionServiceError>> {
        Box::pin(async { Err(ExecutionServiceError::Cancelled) })
    }
    for cancel in [false, true] {
        for input in [
            Value::CharArray(runmat_value::CharArray::new_row("ab")),
            Value::StringArray(
                runmat_value::StringArray::new(vec!["a".into(), "b".into()], vec![1, 2]).unwrap(),
            ),
            Value::Cell(
                runmat_value::CellArray::new(vec![Value::Num(1.), Value::Num(2.)], 1, 2).unwrap(),
            ),
            Value::Struct(structure_fixture(vec![(
                "Count",
                Value::Int(IntValue::U64(u64::MAX)),
            )])),
            categorical_fixture(&[1., 2.], &["low", "high"], false),
            table_padding_fixture(),
            timetable_padding_fixture(&[0., 1., 2.], &[3, 1]),
            temporal_fixture(
                "datetime",
                &[(runmat_builtins::DATETIME_SERIAL_PROPERTY, &[10., 20.])],
                &[1, 2],
            ),
            temporal_fixture(
                "duration",
                &[(runmat_builtins::DURATION_DAYS_PROPERTY, &[1., 2.])],
                &[1, 2],
            ),
            temporal_fixture(
                "calendarDuration",
                &[
                    (runmat_builtins::CALENDAR_MONTHS_PROPERTY, &[1., 2.]),
                    (runmat_builtins::CALENDAR_DAYS_PROPERTY, &[3., 4.]),
                ],
                &[1, 2],
            ),
        ] {
            let ledger = ManagedHostEffectLedger::new(if cancel { 1024 * 1024 } else { 1 });
            let execution = if cancel {
                RuntimeExecutionService::new().with_cpu_task_turn(
                    CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
                    cancelled,
                )
            } else {
                RuntimeExecutionService::new()
            };
            let runtime = RuntimeContext::new(Rc::new(execution)).with_service_ports(
                RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
            );
            let result = block_on(evaluate(
                Some(&runtime),
                &input,
                &Value::Num(5.),
                controls::Options::parse(crate::call::FunctionArgumentView::from_slice(&[]))
                    .unwrap(),
            ));
            let error = result.unwrap_err();
            if cancel {
                assert!(crate::runtime_error::error_has_control_cancellation_origin(
                    &error
                ));
            }
            drop(input);
            assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
        }
    }
}
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn managed_cell_and_structure_padding_keep_handles_live_across_collection_turns() {
    // Root-registry generations are global and retain their originating claim
    // while any entry is active. Exact final refund requires a private heap;
    // another suite thread may legitimately retain that same generation.
    // Keep the full liveness and refund assertions in the isolated process.
    if runmat_gc::test_support::run_isolated_gc_test(concat!(
        module_path!(),
        "::managed_cell_and_structure_padding_keep_handles_live_across_collection_turns"
    )) {
        return;
    }
    use crate::execution::{CpuCooperationPolicy, ExecutionServiceError, RuntimeExecutionService};
    use std::num::NonZeroU64;
    fn collect() -> crate::context::RuntimeServiceFuture<Result<(), ExecutionServiceError>> {
        Box::pin(async {
            runmat_gc::gc_collect_major().unwrap();
            Ok(())
        })
    }
    for structure in [false, true] {
        runmat_gc::gc_test_context(|| {
            let root = runmat_gc::gc_allocate_rooted(Value::Num(42.)).unwrap();
            let handle = root.handle();
            let member = Value::HandleObject(runmat_value::HandleRef {
                class_name: "PaddingHandle".into(),
                target: handle,
                valid: true,
            });
            let input = if structure {
                Value::Struct(structure_fixture(vec![("Handle", member)]))
            } else {
                Value::Cell(runmat_value::CellArray::new(vec![member], 1, 1).unwrap())
            };
            let ledger = ManagedHostEffectLedger::new(1024 * 1024);
            let runtime =
                RuntimeContext::new(Rc::new(RuntimeExecutionService::new().with_cpu_task_turn(
                    CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
                    collect,
                )))
                .with_service_ports(
                    RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
                );
            root.unroot().unwrap();
            let result = block_on(evaluate(
                Some(&runtime),
                &input,
                &Value::Num(4.),
                controls::Options::parse(crate::call::FunctionArgumentView::from_slice(&[
                    Value::from("Pattern"),
                    Value::from("edge"),
                ]))
                .unwrap(),
            ))
            .unwrap();
            drop(input);
            runmat_gc::gc_collect_major().unwrap();
            assert!(runmat_gc::gc_with_value(&handle, |_| ()).is_ok());
            let values = match result.value() {
                Value::Cell(value) => value.data(),
                Value::StructArray(value) => value.field_values("Handle").unwrap(),
                _ => panic!("aggregate output"),
            };
            for value in values {
                let Value::HandleObject(value) = value else {
                    panic!("same handle")
                };
                assert_eq!(value.target, handle);
            }
            drop(result);
            runmat_gc::gc_collect_major().unwrap();
            assert!(runmat_gc::gc_with_value(&handle, |_| ()).is_err());
            assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
        });
    }
}

fn gpu_round_trip(provider: &dyn runmat_accelerate_api::AccelProvider, value: &Value) -> Value {
    let Value::GpuTensor(handle) = value else {
        panic!("expected a resident result, got {value:?}")
    };
    assert!(runmat_accelerate_api::same_provider_instance(
        runmat_accelerate_api::provider_for_handle(handle).expect("result owner"),
        provider
    ));
    block_on(crate::builtins::common::gpu_helpers::gather_value_async(
        value,
    ))
    .unwrap()
}

#[test]
fn gpu_inputs_pad_on_their_device_for_every_pattern_and_side() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let host = Tensor::new(vec![1., 2., 3., 4., 5., 6.], vec![2, 3]).unwrap();
        let handle =
            crate::builtins::common::gpu_helpers::upload_tensor_protecting(provider, &host, &[])
                .unwrap();
        for pattern in ["constant", "edge", "circular", "flip", "reflect"] {
            for side in ["trailing", "leading", "both"] {
                for fill in [None, Some(Value::Num(-2.5))] {
                    if fill.is_some() && pattern != "constant" {
                        continue;
                    }
                    let mut options = vec![Value::from("Side"), Value::from(side)];
                    match &fill {
                        Some(fill) => options.extend([Value::from("FillValue"), fill.clone()]),
                        None => options.extend([Value::from("Pattern"), Value::from(pattern)]),
                    }
                    let target = Value::Tensor(Tensor::new(vec![4., 6.], vec![1, 2]).unwrap());
                    let expected = run_container(&Value::Tensor(host.clone()), &target, &options)
                        .unwrap()
                        .value()
                        .clone();
                    let resident =
                        run_container(&Value::GpuTensor(handle.clone()), &target, &options)
                            .unwrap()
                            .value()
                            .clone();
                    assert_eq!(
                        gpu_round_trip(provider, &resident),
                        expected,
                        "{pattern} {side} {fill:?}"
                    );
                }
            }
        }
    });
}

#[test]
fn gpu_logical_and_empty_inputs_keep_class_and_residency() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let handle = provider
            .upload_logical(&runmat_accelerate_api::HostLogicalTensorView {
                data: &[1, 0, 1],
                shape: &[1, 3],
            })
            .unwrap();
        let options = [Value::from("FillValue"), Value::Bool(true)];
        let result = run_container(&Value::GpuTensor(handle), &Value::Num(5.), &options)
            .unwrap()
            .value()
            .clone();
        let Value::GpuTensor(resident) = &result else {
            panic!("logical result stays resident")
        };
        assert!(runmat_accelerate_api::handle_is_logical(resident));
        assert_eq!(
            gpu_round_trip(provider, &result),
            Value::LogicalArray(
                runmat_value::LogicalArray::new(vec![1, 0, 1, 1, 1], vec![1, 5]).unwrap()
            )
        );
        let empty = crate::builtins::common::gpu_helpers::upload_tensor_protecting(
            provider,
            &Tensor::new(vec![], vec![0, 1]).unwrap(),
            &[],
        )
        .unwrap();
        let options = [Value::from("FillValue"), Value::Num(7.)];
        let result = run_container(&Value::GpuTensor(empty), &Value::Num(3.), &options)
            .unwrap()
            .value()
            .clone();
        assert_eq!(
            gpu_round_trip(provider, &result),
            Value::Tensor(Tensor::new(vec![7., 7., 7.], vec![3, 1]).unwrap())
        );
    });
}
