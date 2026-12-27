use super::super::entrypoints::{anymissing_builtin, missing_builtin};
use super::*;
use runmat_value::ComplexTensor;

async fn ismissing_builtin(value: Value) -> BuiltinResult<Value> {
    super::super::entrypoints::default_mask(None, value).await
}

fn categorical_missing_fixture(codes: Vec<f32>, shape: Vec<usize>) -> Value {
    let mut object = runmat_value::UnboundedObjectBuilder::with_property_capacity(
        runmat_types::standard::CATEGORICAL,
        2,
    );
    object.insert(
        "Codes".into(),
        Value::Tensor(Tensor::from_f32(codes, shape).unwrap()),
    );
    object.insert(
        "Categories".into(),
        Value::StringArray(
            StringArray::new(vec!["red".into(), "blue".into()], vec![1, 2]).unwrap(),
        ),
    );
    Value::Object(object.finish())
}

fn standard_class_missing_fixtures() -> Vec<(Value, Vec<usize>, Vec<u8>)> {
    let mut legacy = runmat_value::UnboundedObjectBuilder::with_property_capacity(
        runmat_types::standard::CALENDAR_DURATION,
        2,
    );
    legacy.insert(
        runmat_builtins::CALENDAR_MONTHS_PROPERTY.into(),
        Value::Num(0.),
    );
    legacy.insert(
        runmat_builtins::CALENDAR_DAYS_PROPERTY.into(),
        Value::Num(f64::NAN),
    );
    vec![
        (
            Value::SparseTensor(
                runmat_value::SparseTensor::new_f32(
                    3,
                    3,
                    vec![0, 2, 2, 3],
                    vec![0, 2, 1],
                    vec![f32::NAN, f32::INFINITY, f32::NAN],
                )
                .unwrap(),
            ),
            vec![3, 3],
            vec![1, 0, 0, 0, 0, 0, 0, 1, 0],
        ),
        (
            Value::SparseTensor(
                runmat_value::SparseTensor::new_complex(
                    2,
                    1,
                    vec![0, 2],
                    vec![0, 1],
                    vec![(0., f64::NAN), (f64::INFINITY, 0.)],
                )
                .unwrap(),
            ),
            vec![2, 1],
            vec![1, 0],
        ),
        (
            Value::SparseTensor(
                runmat_value::SparseTensor::new_integer(
                    2,
                    1,
                    vec![0, 1],
                    vec![1],
                    IntegerStorage::U64(vec![u64::MAX]),
                )
                .unwrap(),
            ),
            vec![2, 1],
            vec![0, 0],
        ),
        (
            Value::SparseTensor(
                runmat_value::SparseTensor::new_logical(2, 1, vec![0, 1], vec![1]).unwrap(),
            ),
            vec![2, 1],
            vec![0, 0],
        ),
        (
            Value::SparseTensor(runmat_value::SparseTensor::zeros(0, 2)),
            vec![0, 2],
            vec![],
        ),
        (
            tensor(vec![1., f64::NAN, f64::INFINITY, 0.], vec![2, 2]),
            vec![2, 2],
            vec![0, 1, 0, 0],
        ),
        (
            Value::Tensor(
                Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX, 0]), vec![1, 2]).unwrap(),
            ),
            vec![1, 2],
            vec![0, 0],
        ),
        (
            Value::ComplexTensor(
                ComplexTensor::new(vec![(1., 0.), (0., f64::NAN)], vec![2, 1]).unwrap(),
            ),
            vec![2, 1],
            vec![0, 1],
        ),
        (
            Value::LogicalArray(LogicalArray::new(vec![1, 0], vec![1, 2]).unwrap()),
            vec![1, 2],
            vec![0, 0],
        ),
        (
            Value::StringArray(
                StringArray::from_elements_unbounded(
                    vec![runmat_value::StringElement::Missing, "<missing>".into()],
                    vec![1, 2],
                )
                .unwrap(),
            ),
            vec![1, 2],
            vec![1, 0],
        ),
        (Value::Object(legacy.finish()), vec![1, 1], vec![1]),
        (
            categorical_missing_fixture(vec![2., f32::NAN, 1., f32::NAN], vec![2, 1, 2]),
            vec![2, 1, 2],
            vec![0, 1, 0, 1],
        ),
        (
            categorical_missing_fixture(vec![], vec![0, 2]),
            vec![0, 2],
            vec![],
        ),
        (
            crate::builtins::datetime::calendar_duration_object_from_tensors(
                None,
                Tensor::from_f32(vec![0., f32::NAN, 1., 0.], vec![2, 2]).unwrap(),
                Tensor::new(vec![f64::NAN, 0., 2., f64::INFINITY], vec![2, 2]).unwrap(),
            )
            .unwrap(),
            vec![2, 2],
            vec![1, 1, 0, 0],
        ),
        (
            Value::CharArray(
                CharArray::from_unicode_scalars_with_shape(
                    vec!['a', ' ', '\0', ' '],
                    vec![2, 1, 2],
                )
                .unwrap(),
            ),
            vec![2, 1, 2],
            vec![0; 4],
        ),
        (
            Value::CharArray(
                CharArray::from_unicode_scalars_with_shape(vec![], vec![0, 3]).unwrap(),
            ),
            vec![0, 3],
            vec![],
        ),
        (
            crate::builtins::datetime::calendar_duration_object_from_tensors(
                None,
                Tensor::new(vec![], vec![0, 2]).unwrap(),
                Tensor::new(vec![], vec![0, 2]).unwrap(),
            )
            .unwrap(),
            vec![0, 2],
            vec![],
        ),
    ]
}

fn public_container_fixtures() -> Vec<(Value, Vec<usize>, Vec<u8>)> {
    let mut structure = runmat_value::UnboundedStructValueBuilder::new();
    structure.insert("payload", Value::Num(f64::NAN));
    let structure = structure.finish();
    let char_cells = |row_major: &[&str], shape: Vec<usize>| {
        let elements = row_major
            .iter()
            .map(|text| Value::CharArray(CharArray::new_row(text)))
            .collect();
        Value::Cell(CellArray::new_with_shape(elements, shape).unwrap())
    };
    vec![
        (Value::Struct(structure.clone()), vec![1, 1], vec![0]),
        (
            Value::StructArray(
                StructArray::new(vec![structure.clone(), structure], vec![1, 1, 2]).unwrap(),
            ),
            vec![1, 1, 2],
            vec![0, 0],
        ),
        (
            char_cells(&["one", "", "two", "", "three", " "], vec![2, 3]),
            vec![2, 3],
            vec![0, 1, 1, 0, 0, 0],
        ),
        (
            char_cells(
                &[
                    "one", "", "two", "", "three", " ", "four", "", "", "five", " ", "six",
                ],
                vec![2, 3, 2],
            ),
            vec![2, 3, 2],
            vec![0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0],
        ),
        (
            Value::Cell(
                CellArray::new_with_shape(
                    vec![
                        Value::CharArray(CharArray::new_row("")),
                        Value::CharArray(CharArray::new_row(" ")),
                        Value::CharArray(CharArray::new_row("red")),
                    ],
                    vec![1, 1, 3],
                )
                .unwrap(),
            ),
            vec![1, 1, 3],
            vec![1, 0, 0],
        ),
        (
            Value::Cell(
                CellArray::new(
                    vec![
                        Value::Num(f64::NAN),
                        Value::String(runmat_value::StringElement::Missing),
                    ],
                    2,
                    1,
                )
                .unwrap(),
            ),
            vec![2, 1],
            vec![0, 0],
        ),
        (
            Value::Cell(CellArray::new_with_shape(vec![], vec![0, 2, 3]).unwrap()),
            vec![0, 2, 3],
            vec![],
        ),
    ]
}

#[test]
fn public_containers_do_not_reuse_recursive_cleanup_masks() {
    for (value, shape, expected) in public_container_fixtures() {
        let result = block_on(ismissing_builtin(value.clone())).unwrap();
        let Value::LogicalArray(mask) = result else {
            panic!("public mask")
        };
        assert_eq!(mask.shape.as_slice(), shape);
        assert_eq!(mask.data.as_slice(), expected);
        if matches!(value, Value::Struct(_)) {
            let Value::Struct(recursive) = ismissing_value(&value).unwrap() else {
                panic!("recursive structure")
            };
            assert_eq!(recursive.fields.get("payload"), Some(&Value::Bool(true)));
        }
    }
    let nonchar = Value::Cell(CellArray::new(vec![Value::Num(f64::NAN)], 1, 1).unwrap());
    assert!(
        cleanup_has_missing(&nonchar).unwrap(),
        "cleanup recursion remains selected"
    );
    let chars = Value::Cell(
        CellArray::new(
            vec![
                Value::CharArray(CharArray::new_row("")),
                Value::CharArray(CharArray::new_row(" ")),
                Value::CharArray(CharArray::new_row("red")),
            ],
            1,
            3,
        )
        .unwrap(),
    );
    assert!(any_missing(&chars).unwrap(), "observe the empty char cell");
    let fill = FillOptions::parse(crate::call::FunctionArgumentView::from_slice(&[
        Value::from("constant"),
        Value::CharArray(CharArray::new_row("filled")),
    ]))
    .unwrap();
    let (_, filled) = fill_missing_value(None, chars.clone(), &fill).unwrap();
    assert_eq!(filled.data.as_slice(), [1, 1, 0]);
    let remove = RemoveOptions::parse(crate::call::FunctionArgumentView::from_slice(&[])).unwrap();
    let (remaining, removed) = remove_missing_value(None, chars, remove).unwrap();
    assert_eq!(removed.data.as_slice(), [1, 1, 0]);
    assert!(matches!(remaining, Value::Cell(cell)
        if cell.data() == [Value::CharArray(CharArray::new_row("red"))]));
    let mixed = Value::Cell(
        CellArray::new(
            vec![Value::CharArray(CharArray::new_row("")), Value::Num(1.)],
            1,
            2,
        )
        .unwrap(),
    );
    assert!(
        block_on(ismissing_builtin(mixed)).is_err(),
        "mixed-cell oracle remains explicit"
    );
}

#[test]
fn standard_class_missing_masks_preserve_shape_and_shared_classification() {
    for (input, shape, expected) in standard_class_missing_fixtures() {
        let result = block_on(ismissing_builtin(input.clone())).unwrap();
        let mask = match result {
            Value::SparseTensor(sparse) if matches!(&input, Value::SparseTensor(_)) => {
                sparse.to_dense_logical().unwrap()
            }
            Value::LogicalArray(mask) if !matches!(&input, Value::SparseTensor(_)) => mask,
            _ => panic!("mask storage mismatch"),
        };
        assert_eq!(mask.shape.as_slice(), shape);
        assert_eq!(mask.data.as_slice(), expected);
        // anymissing observes the same class-specific missing data.
        assert_eq!(any_missing(&input).unwrap(), expected.contains(&1));
        if let Value::Object(original) = &input {
            if !expected.contains(&1) {
                continue;
            }
            // Fill/remove have no typed transform for these objects. A missing
            // observation must not turn the whole array into a scalar or empty.
            for args in [
                vec![Value::from("constant"), Value::Num(42.0)],
                vec![Value::from("previous")],
            ] {
                let filled = block_on(super::super::entrypoints::fillmissing_builtin(
                    None,
                    input.clone(),
                    test_support::builtin_arguments(args),
                ))
                .expect("preserve existing typed cleanup behavior");
                assert!(matches!(filled, Value::Object(output)
                    if output.shares_generation_with(original)));
            }
            let retained = block_on(rmmissing_builtin(None, input.clone(), Vec::new())).unwrap();
            assert!(matches!(retained, Value::Object(output)
                if output.shares_generation_with(original)));
        }
    }
    let months = Tensor::new(vec![0., 1.], vec![1, 2]).unwrap();
    let days = Tensor::new(vec![0., 1.], vec![2, 1]).unwrap();
    let build = crate::builtins::datetime::calendar_duration_object_from_tensors;
    assert!(build(None, months.clone(), days.clone()).is_err());
    // Exercise the reader independently of the constructor's shape check.
    let mut malformed = build(None, months.clone(), months).unwrap();
    let Value::Object(object) = &mut malformed else {
        panic!("expected calendarDuration")
    };
    assert!(object
        .replace_property_unbounded(
            runmat_builtins::CALENDAR_DAYS_PROPERTY.to_owned(),
            Value::Tensor(days)
        )
        .is_some());
    assert!(ismissing_value(&malformed).is_err());
}

#[test]
fn managed_standard_class_masks_retain_only_exact_output_and_refund_rejection() {
    use crate::context::{
        host_allocation::HostAllocationPlan, host_effect::ManagedHostEffectLedger,
        ParallelCapability, RuntimeContext, RuntimeParallelResources, RuntimeParallelService,
        RuntimeServicePorts,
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
    let ledger = ManagedHostEffectLedger::new(1_048_576);
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
    for (input, shape, expected) in standard_class_missing_fixtures()
        .into_iter()
        .chain(public_container_fixtures())
    {
        let result = block_on(super::super::entrypoints::default_mask(
            Some(runtime.clone()),
            input,
        ))
        .unwrap();
        let (mask, bytes) = match &result {
            Value::SparseTensor(sparse) => {
                let class = runmat_value::ExactHostSparseClass::Logical;
                let raw =
                    runmat_value::ExactHostSparseTensorAllocation::requested_bytes_for_dimensions(
                        class,
                        sparse.rows,
                        sparse.cols,
                        sparse.nnz(),
                    )
                    .unwrap();
                (
                    sparse.to_dense_logical().unwrap(),
                    HostAllocationPlan::retained_exact_output_bytes(
                        raw as u64,
                        class.retained_claim_count(),
                    )
                    .unwrap(),
                )
            }
            Value::LogicalArray(mask) => (
                mask.clone(),
                HostAllocationPlan::retained_logical_tensor_bytes(&shape).unwrap(),
            ),
            _ => panic!("logical mask"),
        };
        assert_eq!(mask.shape.as_slice(), shape);
        assert_eq!(mask.data.as_slice(), expected);
        drop(mask);
        assert_eq!(ledger.snapshot().live_reserved_bytes, bytes);
        let alias = result.clone();
        drop(result);
        assert_eq!(ledger.snapshot().live_reserved_bytes, bytes);
        drop(alias);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }
    // A malformed code fails after initializing a prefix, retiring all backing.
    assert!(block_on(super::super::entrypoints::default_mask(
        Some(runtime.clone()),
        categorical_missing_fixture(vec![1., 9.], vec![1, 2]),
    ))
    .is_err());
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    let mut malformed =
        runmat_value::SparseTensor::new(2, 1, vec![0, 1], vec![0], vec![f64::NAN]).unwrap();
    malformed.row_indices = vec![2].into();
    assert!(block_on(super::super::entrypoints::default_mask(
        Some(runtime.clone()),
        Value::SparseTensor(malformed),
    ))
    .is_err());
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    // A mixed-cell rejection must retire its partially initialized mask.
    assert!(block_on(super::super::entrypoints::default_mask(
        Some(runtime.clone()),
        Value::Cell(
            CellArray::new(
                vec![Value::CharArray(CharArray::new_row("")), Value::Num(1.)],
                1,
                2
            )
            .unwrap()
        ),
    ))
    .is_err());
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    test_support::with_test_provider(|provider| {
        let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
        let source =
            Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX, 0]), vec![1, 2]).unwrap();
        let handle = gpu_helpers::upload_tensor(provider, &source).unwrap();
        let result = block_on(super::super::entrypoints::default_mask(
            Some(runtime.clone()),
            Value::GpuTensor(handle.clone()),
        ))
        .unwrap();
        assert!(
            matches!(&result, Value::LogicalArray(mask) if mask.shape.as_slice() == [1, 2] && mask.data.as_slice() == [0, 0])
        );
        let bytes = HostAllocationPlan::retained_logical_tensor_bytes(&[1, 2]).unwrap();
        assert_eq!(ledger.snapshot().live_reserved_bytes, bytes);
        drop(result);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
        handle.release().unwrap();
    });
    assert!(block_on(super::super::entrypoints::default_mask(
        Some(runtime),
        Value::output_list(vec![Value::Num(f64::NAN)]),
    ))
    .is_err());
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn typed_missing_and_literal_marker_remain_distinct_through_missing_operations() {
    use runmat_value::StringElement;
    let values = vec![
        StringElement::Missing,
        StringElement::text("<missing>"),
        StringElement::text("<MISSING>"),
        StringElement::text(""),
        StringElement::text("present"),
    ];
    let input = StringArray::from_elements_unbounded(values.clone(), vec![5, 1]).unwrap();
    let Value::LogicalArray(mask) = ismissing_value(&Value::StringArray(input.clone())).unwrap()
    else {
        panic!("expected missing mask");
    };
    assert_eq!(mask.data, vec![1, 0, 0, 0, 0]);
    for value in &values {
        assert_eq!(
            ismissing_value(&Value::String(value.clone())).unwrap(),
            Value::Bool(value.is_missing())
        );
    }
    let indicators = super::super::standardize::indicator_set(&Value::from("present")).unwrap();
    let Value::StringArray(output) = super::super::standardize::standardize_missing_value(
        None,
        Value::StringArray(input),
        &indicators,
    )
    .unwrap() else {
        panic!("expected standardized strings");
    };
    assert!(output.data()[0].is_missing());
    assert_eq!(&output.data()[1..4], &values[1..4]);
    assert!(output.data()[4].is_missing());
}

#[test]
fn ismissing_preserves_typed_struct_array_shape_and_schema() {
    let element = |value| {
        let mut structure = runmat_value::UnboundedStructValueBuilder::new();
        structure.insert("payload", value);
        structure.finish()
    };
    let array = StructArray::new(
        vec![
            element(Value::StringArray(
                StringArray::from_elements_unbounded(vec![MISSING_TEXT.into()], vec![1, 1])
                    .unwrap(),
            )),
            element(Value::String("present".into())),
        ],
        vec![2, 1],
    )
    .unwrap();
    let Value::StructArray(output) =
        ismissing_value(&Value::StructArray(array)).expect("ismissing structure array")
    else {
        panic!("expected typed structure array");
    };
    assert_eq!(output.shape(), &[2, 1]);
    assert_eq!(output.field_names().collect::<Vec<_>>(), ["payload"]);
    let values = output.field_values("payload").unwrap();
    assert!(matches!(
        &values[0],
        Value::LogicalArray(mask) if mask.shape == [1, 1] && mask.data == vec![1]
    ));
    assert_eq!(values[1], Value::Bool(false));
}

#[test]
fn missing_constructs_scalar_and_arrays() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let scalar = block_on(missing_builtin(
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .unwrap();
    assert!(matches!(&scalar,Value::Object(obj) if obj.is_class(runmat_types::standard::MISSING)));
    assert!(any_missing(&scalar).unwrap());
    assert_eq!(ismissing_value(&scalar).unwrap(), Value::Bool(true));
    let shaped = block_on(missing_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(2.0),
            Value::Num(3.0),
        ]),
    ))
    .unwrap();
    assert!(
        matches!(shaped, Value::StringArray(sa) if sa.shape == vec![2, 3] && sa.data().len() == 6)
    );
}

#[test]
fn missing_rejects_dangling_like_control() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let error = block_on(missing_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(2.0),
            Value::from("like"),
        ]),
    ))
    .expect_err("a like keyword needs a prototype");
    assert_eq!(error.identifier(), Some("RunMat:missing:InvalidArgument"));
}

#[test]
fn missing_runmat_shape_extension_reads_every_integer_class_exactly() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let cases = [
        IntValue::I8(2),
        IntValue::I16(2),
        IntValue::I32(2),
        IntValue::I64(2),
        IntValue::U8(2),
        IntValue::U16(2),
        IntValue::U32(2),
        IntValue::U64(2),
    ];
    for size in cases {
        let result = block_on(missing_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![Value::Int(size)]),
        ))
        .expect("RunMat shaped missing");
        assert!(
            matches!(result, Value::StringArray(array) if array.shape == vec![2, 2] && array.data().len() == 4)
        );
    }
}

#[test]
fn missing_shaped_extension_gates_before_provider_access() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let allocation = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            vec![1, 1],
            runmat_accelerate_api::NumericElementType::F64,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .unwrap();
    assert!(gpu_helpers::exact_provider_for_handle(&allocation.handle).is_none());
    let value = Value::GpuTensor(allocation.handle.clone());
    let error = block_on(missing_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![value]),
    ))
    .expect_err("MATLAB-compatible mode must reject shaped missing");
    assert_eq!(
        error.identifier(),
        Some("RunMat:compatibility:MissingShapedArrayExtension")
    );
    assert_eq!(allocation.probe.retirements(), 0);
    allocation.handle.release().unwrap();
    assert_eq!(allocation.probe.retirements(), 1);
}

#[test]
fn missing_preserves_typed_integer_size_vectors_exactly() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let large = 9_007_199_254_740_993_u64;
    let dims = Tensor::new_integer(IntegerStorage::U64(vec![large, 0]), vec![1, 2]).unwrap();

    let result = block_on(missing_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Tensor(dims)]),
    ))
    .unwrap();

    match result {
        Value::StringArray(array) => {
            assert_eq!(array.shape, vec![large as usize, 0]);
            assert!(array.data().is_empty());
        }
        other => panic!("expected string array, got {other:?}"),
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn missing_parses_typed_integer_scalar_tensors_exactly() {
    let scalar = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![1, 1]).unwrap(),
    );

    assert_eq!(
        scalar_usize(&scalar, "missing size").unwrap(),
        9_007_199_254_740_993
    );
}

#[test]
#[cfg(target_pointer_width = "32")]
fn missing_rejects_typed_integer_scalar_tensors_outside_platform_range() {
    let scalar = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![1, 1]).unwrap(),
    );

    let err = scalar_usize(&scalar, "missing size").expect_err("dimension must fit usize");
    assert!(err.message.contains("platform integer"), "{}", err.message);
}

#[test]
fn missing_numeric_scalar_reads_typed_integer_storage_exactly() {
    let tensor = Tensor::new_integer(IntegerStorage::U16(vec![2026]), vec![1, 1])
        .expect("typed numeric scalar");

    assert_eq!(
        numeric_scalar(&Value::Tensor(tensor), "fillmissing constant").unwrap(),
        2026.0
    );
}

#[test]
fn missing_rejects_negative_typed_integer_sizes() {
    let scalar = Tensor::new_integer(IntegerStorage::I8(vec![-1]), vec![1, 1]).unwrap();
    assert!(scalar_usize(&Value::Tensor(scalar), "missing size").is_err());

    let dims = Tensor::new_integer(IntegerStorage::I64(vec![2, -1]), vec![1, 2]).unwrap();
    assert!(tensor_shape_as_size(&dims).is_err());
}

#[test]
fn missing_rejects_unrepresentable_double_sizes_before_casting() {
    let err = scalar_usize(
        &Value::Num(first_unrepresentable_usize_double()),
        "missing size",
    )
    .unwrap_err();
    assert!(err.message.contains("integer too large"), "{}", err.message);

    let dims = Tensor::new(vec![first_unrepresentable_usize_double(), 0.0], vec![1, 2]).unwrap();
    let err = tensor_shape_as_size(&dims).unwrap_err();
    assert!(err.message.contains("platform limits"), "{}", err.message);
}

#[test]
fn ismissing_detects_numeric_and_string_values() {
    let result = block_on(super::super::entrypoints::ismissing_builtin(
        None,
        tensor(vec![1., f64::NAN, -99.], vec![1, 3]),
        test_support::builtin_arguments(vec![Value::Num(-99.)]),
    ))
    .unwrap();
    assert!(matches!(result,Value::LogicalArray(mask) if mask.data==vec![0,0,1]));
    let result = block_on(ismissing_builtin(tensor(
        vec![1.0, f64::NAN, 3.0],
        vec![1, 3],
    )))
    .unwrap();
    assert!(matches!(result, Value::LogicalArray(mask) if mask.data == vec![0, 1, 0]));

    let strings =
        StringArray::from_elements_unbounded(vec!["a".into(), MISSING_TEXT.into()], vec![1, 2])
            .unwrap();
    let result = block_on(ismissing_builtin(Value::StringArray(strings))).unwrap();
    assert!(matches!(result, Value::LogicalArray(mask) if mask.data == vec![0, 1]));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn ismissing_preserves_rank_zero_and_rank_one_numeric_shapes() {
    let cases = [
        Value::Tensor(Tensor::new(vec![f64::NAN], Vec::new()).unwrap()),
        Value::Tensor(Tensor::new(vec![1.0, f64::NAN], vec![2]).unwrap()),
        Value::ComplexTensor(ComplexTensor::new(vec![(f64::NAN, 0.0)], Vec::new()).unwrap()),
    ];
    for (input, expected_shape, expected_mask) in [
        (cases[0].clone(), Vec::new(), vec![1]),
        (cases[1].clone(), vec![2], vec![0, 1]),
        (cases[2].clone(), Vec::new(), vec![1]),
    ] {
        let result = block_on(ismissing_builtin(input)).expect("ismissing numeric shape");
        assert!(matches!(
            result,
            Value::LogicalArray(mask)
                if mask.shape == expected_shape && mask.data == expected_mask
        ));
    }
}

#[test]
fn ismissing_typed_integer_tensor_ignores_f64_mirror() {
    let input = Tensor::new_integer(IntegerStorage::I16(vec![1, 2, 3]), vec![1, 3])
        .expect("integer tensor");

    let result = block_on(ismissing_builtin(Value::Tensor(input))).unwrap();

    assert!(matches!(
        result,
        Value::LogicalArray(mask) if mask.data == vec![0, 0, 0] && mask.shape == vec![1, 3]
    ));
}

#[test]
fn ismissing_returns_same_shaped_false_for_all_integer_classes() {
    let storages = [
        IntegerStorage::I8(vec![i8::MIN, i8::MAX]),
        IntegerStorage::I16(vec![i16::MIN, i16::MAX]),
        IntegerStorage::I32(vec![i32::MIN, i32::MAX]),
        IntegerStorage::I64(vec![i64::MIN, i64::MAX]),
        IntegerStorage::U8(vec![u8::MIN, u8::MAX]),
        IntegerStorage::U16(vec![u16::MIN, u16::MAX]),
        IntegerStorage::U32(vec![u32::MIN, u32::MAX]),
        IntegerStorage::U64(vec![u64::MIN, u64::MAX]),
    ];
    for storage in storages {
        let input = Tensor::new_integer(storage, vec![2, 1]).expect("integer tensor");
        let result = block_on(ismissing_builtin(Value::Tensor(input))).expect("ismissing");
        assert!(matches!(
            result,
            Value::LogicalArray(mask)
                if mask.shape == vec![2, 1] && mask.data == vec![0, 0]
        ));
    }
}

#[test]
fn ismissing_resident_integer_uses_shape_metadata_and_returns_host_mask() {
    test_support::with_test_provider(|provider| {
        let input = Tensor::new_integer(IntegerStorage::U64(vec![0, u64::MAX]), vec![1, 2])
            .expect("integer tensor");
        let handle = gpu_helpers::upload_tensor(provider, &input).expect("upload integer");
        let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
        let result = block_on(ismissing_builtin(Value::GpuTensor(handle.clone())))
            .expect("resident ismissing extension");
        assert!(matches!(
            result,
            Value::LogicalArray(mask)
                if mask.shape == vec![1, 2] && mask.data == vec![0, 0]
        ));
        assert!(gpu_helpers::exact_provider_for_handle(&handle).is_some());
        handle.release().unwrap();
    });
}

#[test]
fn ismissing_integer_owner_rejects_logical_reinterpretation() {
    test_support::with_test_provider(|provider| {
        let input =
            Tensor::new_integer(IntegerStorage::I8(vec![1]), vec![1, 1]).expect("integer tensor");
        let handle = gpu_helpers::upload_tensor(provider, &input).expect("upload integer");
        let before = handle.wire_descriptor();
        assert!(handle
            .with_view(handle.view().clone().with_logical(true))
            .is_err());
        assert_eq!(handle.wire_descriptor(), before);
        let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
        let result = block_on(ismissing_builtin(Value::GpuTensor(handle.clone())))
            .expect("rejected view must leave original integer input valid");
        assert!(
            matches!(result, Value::LogicalArray(mask) if mask.shape == vec![1, 1] && mask.data == vec![0])
        );
        let preserved = test_support::gather(Value::GpuTensor(handle.clone())).unwrap();
        assert_eq!(
            preserved.integer_storage(),
            Some(&IntegerStorage::I8(vec![1]))
        );
        handle.release().unwrap();
    });
}

#[test]
fn ismissing_matlab_mode_only_gates_explicit_resident_input() {
    test_support::with_test_provider(|provider| {
        let input =
            Tensor::new_integer(IntegerStorage::U16(vec![1]), vec![1, 1]).expect("integer tensor");
        let handle = gpu_helpers::upload_tensor(provider, &input).expect("upload integer");
        {
            let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
            let result = block_on(ismissing_builtin(Value::GpuTensor(handle.clone())))
                .expect("automatic residency is transparent");
            assert!(matches!(
                result,
                Value::LogicalArray(mask)
                    if mask.shape == vec![1, 1] && mask.data == vec![0]
            ));
        }
        let handle = handle
            .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
            .unwrap();
        {
            let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
            let error = block_on(ismissing_builtin(Value::GpuTensor(handle.clone())))
                .expect_err("explicit resident input is a compatibility-gated extension");
            assert_eq!(
                error.identifier(),
                ISMISSING_RESIDENT_INPUT_EXTENSION.error_identifier
            );
        }
        handle.release().unwrap();
    });
}

#[test]
fn anymissing_returns_false_for_every_integer_storage_class() {
    let storages = [
        IntegerStorage::I8(vec![i8::MIN, i8::MAX]),
        IntegerStorage::I16(vec![i16::MIN, i16::MAX]),
        IntegerStorage::I32(vec![i32::MIN, i32::MAX]),
        IntegerStorage::I64(vec![i64::MIN, i64::MAX]),
        IntegerStorage::U8(vec![u8::MIN, u8::MAX]),
        IntegerStorage::U16(vec![u16::MIN, u16::MAX]),
        IntegerStorage::U32(vec![u32::MIN, u32::MAX]),
        IntegerStorage::U64(vec![u64::MIN, u64::MAX]),
    ];
    for storage in storages {
        let input = Tensor::new_integer(storage, vec![1, 2]).unwrap();
        assert_eq!(
            block_on(anymissing_builtin(Value::Tensor(input))).unwrap(),
            Value::Bool(false)
        );
    }
}
