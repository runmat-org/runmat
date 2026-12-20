use super::*;
use futures::executor::block_on;
use runmat_value::{IntegerStorage, NumericStorage};

fn poisoned_int_tensor(storage: IntegerStorage, shape: Vec<usize>, _poison: f64) -> Value {
    let tensor = Tensor::new_integer(storage, shape).expect("integer tensor");
    Value::Tensor(tensor)
}

#[cfg(feature = "wgpu")]
fn all_population_integer_storages() -> Vec<IntegerStorage> {
    vec![
        IntegerStorage::I8(vec![1, 2]),
        IntegerStorage::I16(vec![1, 2]),
        IntegerStorage::I32(vec![1, 2]),
        IntegerStorage::I64(vec![1, 2]),
        IntegerStorage::U8(vec![1, 2]),
        IntegerStorage::U16(vec![1, 2]),
        IntegerStorage::U32(vec![1, 2]),
        IntegerStorage::U64(vec![1, 2]),
    ]
}

#[test]
fn boolean_options_read_every_integer_storage_variant_not_the_float_mirror() {
    for storage in [
        IntegerStorage::I8(vec![1]),
        IntegerStorage::I16(vec![1]),
        IntegerStorage::I32(vec![1]),
        IntegerStorage::I64(vec![1]),
        IntegerStorage::U8(vec![1]),
        IntegerStorage::U16(vec![1]),
        IntegerStorage::U32(vec![1]),
        IntegerStorage::U64(vec![1]),
    ] {
        assert!(parse_bool(
            "datasample",
            &poisoned_int_tensor(storage, vec![1, 1], f64::NAN),
            "Replace"
        )
        .unwrap());
    }
}

#[test]
fn bootstrap_callback_arity_is_adapted_before_scalar_gather() {
    let exact = u64::MAX;
    for value in [
        Value::Int(IntValue::U64(exact)),
        Value::output_list(vec![Value::Int(IntValue::U64(exact))]),
    ] {
        let row = block_on(bootstat_row(value)).expect("one exact callback value");
        let BootstatRow::Numeric(NumericStorage::U64(values)) = row else {
            panic!("callback output must preserve its native uint64 class");
        };
        assert_eq!(values, vec![exact]);
    }
    for values in [
        Vec::new(),
        vec![Value::Num(1.0), Value::Num(2.0)],
        vec![Value::output_list(vec![Value::Num(1.0)])],
    ] {
        let error = match block_on(bootstat_row(Value::output_list(values))) {
            Ok(_) => panic!("invalid callback arity must fail"),
            Err(error) => error,
        };
        assert!(error
            .message()
            .contains("bootfun must return exactly one output"));
    }
}

#[test]
fn sampling_tensor_axis_preserves_every_native_numeric_class() {
    let storages = [
        NumericStorage::F64(vec![1.0, 2.0, 3.0, 4.0]),
        NumericStorage::F32(vec![1.0, 2.0, 3.0, 4.0]),
        NumericStorage::I8(vec![1, 2, 3, 4]),
        NumericStorage::I16(vec![1, 2, 3, 4]),
        NumericStorage::I32(vec![1, 2, 3, 4]),
        NumericStorage::I64(vec![1, 2, 3, 4]),
        NumericStorage::U8(vec![1, 2, 3, 4]),
        NumericStorage::U16(vec![1, 2, 3, 4]),
        NumericStorage::U32(vec![1, 2, 3, 4]),
        NumericStorage::U64(vec![1, 2, 3, 4]),
    ];

    for storage in storages {
        let expected = storage.gather(&[1, 0, 3, 2]).unwrap();
        let tensor = Tensor::from_numeric_storage(storage, vec![2, 2]).unwrap();
        let sampled =
            sample_value_axis(Value::Tensor(tensor), 0, &[1, 0], "datasample").expect("sample");
        let Value::Tensor(sampled) = sampled else {
            panic!("expected sampled tensor");
        };
        assert_eq!(sampled.shape(), &[2, 2]);
        assert_eq!(sampled.into_numeric_storage(), Ok(expected));
    }
}

#[test]
fn datasample_samples_rows_and_returns_indices() {
    let _lock = random::test_guard();
    random::reset_rng();
    let data =
        Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0, 10.0, 20.0, 30.0], vec![3, 2]).unwrap());
    let _guard = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let out = block_on(datasample::datasample_builtin(
        crate::builtins::common::test_support::builtin_arguments(
            std::iter::once(data)
                .chain(vec![
                    Value::Num(2.0),
                    Value::from("Replace"),
                    Value::Bool(false),
                ])
                .collect(),
        ),
    ))
    .unwrap();
    match out {
        Value::OutputList(values) => {
            assert_eq!(values.len(), 2);
            match &values[0] {
                Value::Tensor(t) => {
                    assert_eq!(t.shape(), &[2, 2]);
                    assert_eq!(t.materialize_f64().len(), 4);
                }
                other => panic!("expected tensor sample, got {other:?}"),
            }
            match &values[1] {
                Value::Tensor(t) => {
                    assert_eq!(t.shape(), &[2, 1]);
                    assert!(t
                        .materialize_f64()
                        .iter()
                        .all(|idx| (1.0..=3.0).contains(idx)));
                }
                other => panic!("expected tensor indices, got {other:?}"),
            }
        }
        other => panic!("expected output list, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn datasample_normalizes_rank_zero_and_rank_one_singleton_populations() {
    let _lock = random::test_guard();
    random::reset_rng();
    for shape in [vec![], vec![1]] {
        let population = Value::Tensor(Tensor::new(vec![7.0], shape).unwrap());
        let sample = block_on(datasample::datasample_builtin(
            crate::builtins::common::test_support::builtin_arguments(
                std::iter::once(population)
                    .chain(vec![Value::Num(1.0)])
                    .collect(),
            ),
        ))
        .expect("sample singleton population");
        assert_eq!(shape_of_sampled_value(&sample).unwrap(), [1, 1]);
        assert_eq!(sample, Value::Num(7.0));
    }
}

#[test]
fn datasample_supports_char_weights() {
    let _lock = random::test_guard();
    random::reset_rng();
    let data = Value::CharArray(CharArray::new_row("ACGT"));
    let out = block_on(datasample::datasample_builtin(
        crate::builtins::common::test_support::builtin_arguments(
            std::iter::once(data)
                .chain(vec![
                    Value::Num(5.0),
                    Value::from("Weights"),
                    Value::Tensor(Tensor::new(vec![0.0, 0.0, 1.0, 0.0], vec![1, 4]).unwrap()),
                ])
                .collect(),
        ),
    ))
    .unwrap();
    match out {
        Value::CharArray(chars) => {
            assert_eq!(chars.rows, 1);
            assert_eq!(chars.cols, 5);
            assert_eq!(
                chars.data(),
                runmat_value::encode_utf16_code_units(&"G".repeat(5))
            );
        }
        other => panic!("expected char array, got {other:?}"),
    }
}

#[test]
fn datasample_supports_cell_arrays() {
    let _lock = random::test_guard();
    random::reset_rng();
    let data = Value::Cell(
        CellArray::new(
            vec![
                Value::from("a"),
                Value::from("b"),
                Value::from("c"),
                Value::from("d"),
            ],
            2,
            2,
        )
        .unwrap(),
    );
    let out = block_on(datasample::datasample_builtin(
        crate::builtins::common::test_support::builtin_arguments(
            std::iter::once(data)
                .chain(vec![
                    Value::Num(3.0),
                    Value::from("Weights"),
                    Value::Tensor(Tensor::new(vec![0.0, 1.0], vec![2, 1]).unwrap()),
                ])
                .collect(),
        ),
    ))
    .unwrap();
    match out {
        Value::Cell(cell) => {
            assert_eq!(cell.shape, vec![3, 2]);
            assert_eq!(
                cell.data(),
                vec![
                    Value::from("c"),
                    Value::from("d"),
                    Value::from("c"),
                    Value::from("d"),
                    Value::from("c"),
                    Value::from("d"),
                ]
            );
        }
        other => panic!("expected cell array, got {other:?}"),
    }
}

#[test]
fn datasample_extensions_are_independently_mode_gated() {
    let integer_data =
        || Value::Tensor(Tensor::new_integer(IntegerStorage::U8(vec![1, 2]), vec![2, 1]).unwrap());
    let data = || Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap());
    let integer_weights =
        || Value::Tensor(Tensor::new_integer(IntegerStorage::U8(vec![1, 1]), vec![2, 1]).unwrap());
    let logical_weights =
        || Value::LogicalArray(LogicalArray::new(vec![1, 1], vec![2, 1]).unwrap());
    let cases = [
        (
            integer_data(),
            vec![Value::Num(1.0)],
            DATASAMPLE_INTEGER_DATA_EXTENSION.error_identifier,
        ),
        (
            data(),
            vec![Value::Int(IntValue::U8(1))],
            DATASAMPLE_INTEGER_K_EXTENSION.error_identifier,
        ),
        (
            data(),
            vec![Value::Num(1.0), Value::Int(IntValue::U8(1))],
            DATASAMPLE_INTEGER_DIM_EXTENSION.error_identifier,
        ),
        (
            data(),
            vec![Value::Num(1.0), Value::from("Weights"), integer_weights()],
            DATASAMPLE_INTEGER_WEIGHTS_EXTENSION.error_identifier,
        ),
        (
            data(),
            vec![Value::Num(1.0), Value::from("Weights"), logical_weights()],
            DATASAMPLE_LOGICAL_WEIGHTS_EXTENSION.error_identifier,
        ),
        (
            data(),
            vec![Value::Num(1.0), Value::from("Replace"), Value::Num(0.0)],
            DATASAMPLE_NUMERIC_REPLACE_EXTENSION.error_identifier,
        ),
    ];
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    for (population, rest, identifier) in cases {
        let error = block_on(datasample::datasample_builtin(
            crate::builtins::common::test_support::builtin_arguments(
                std::iter::once(population).chain(rest).collect(),
            ),
        ))
        .expect_err("strict rejection");
        assert_eq!(error.identifier(), identifier);
    }
}

#[test]
fn datasample_preserves_every_integer_class_exactly() {
    let _lock = random::test_guard();
    random::set_seed(396).unwrap();
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let storages = [
        IntegerStorage::I8(vec![-8, 7]),
        IntegerStorage::I16(vec![-16, 15]),
        IntegerStorage::I32(vec![-32, 31]),
        IntegerStorage::I64(vec![-9_007_199_254_740_993, 7]),
        IntegerStorage::U8(vec![8, 7]),
        IntegerStorage::U16(vec![16, 15]),
        IntegerStorage::U32(vec![32, 31]),
        IntegerStorage::U64(vec![9_007_199_254_740_993, 7]),
    ];
    for storage in storages {
        let expected = storage.value_at(0).unwrap();
        let population = Value::Tensor(Tensor::new_integer(storage, vec![2, 1]).unwrap());
        let weights = Value::Tensor(Tensor::new(vec![1.0, 0.0], vec![2, 1]).unwrap());
        let Value::Tensor(output) = block_on(datasample::datasample_builtin(
            crate::builtins::common::test_support::builtin_arguments(
                std::iter::once(population)
                    .chain(vec![Value::Num(3.0), Value::from("Weights"), weights])
                    .collect(),
            ),
        ))
        .unwrap() else {
            panic!("expected integer tensor");
        };
        assert_eq!(
            output.integer_storage().unwrap().exact_values(),
            vec![expected; 3]
        );
    }
}

#[test]
fn datasample_capabilities_and_resident_gate_are_auditable() {
    assert_eq!(DATASAMPLE_INTEGER_CAPABILITIES.len(), 4);
    assert!(DATASAMPLE_INTEGER_CAPABILITIES
        .iter()
        .all(|capability| capability.inputs[0].classes.len() == 8));
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let handle = provider
            .upload(&runmat_accelerate_api::HostTensorView {
                data: &[1.0, 2.0],
                shape: &[2, 1],
            })
            .unwrap();
        let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = block_on(datasample::datasample_builtin(
            crate::builtins::common::test_support::builtin_arguments(
                std::iter::once(Value::GpuTensor(handle))
                    .chain(vec![Value::Num(1.0)])
                    .collect(),
            ),
        ))
        .expect_err("resident input gate must run before gather");
        assert_eq!(
            error.identifier(),
            DATASAMPLE_RESIDENT_INPUT_EXTENSION.error_identifier
        );
    });
}

#[test]
fn randsample_range_and_population_vector() {
    let _lock = random::test_guard();
    random::reset_rng();
    let range = block_on(randsample::randsample_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(5.0),
            Value::Num(3.0),
            Value::Bool(false),
        ]),
    ))
    .unwrap();
    match range {
        Value::Tensor(t) => {
            assert_eq!(t.shape(), &[3, 1]);
            assert!(t
                .materialize_f64()
                .iter()
                .all(|value| (1.0..=5.0).contains(value)));
        }
        other => panic!("expected tensor, got {other:?}"),
    }

    random::reset_rng();
    let population = Value::Tensor(Tensor::new(vec![10.0, 20.0, 30.0], vec![1, 3]).unwrap());
    let out = block_on(randsample::randsample_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            population,
            Value::Num(4.0),
            Value::Bool(true),
        ]),
    ))
    .unwrap();
    match out {
        Value::Tensor(t) => {
            assert_eq!(t.shape(), &[1, 4]);
            assert!(t
                .materialize_f64()
                .iter()
                .all(|value| [10.0, 20.0, 30.0].contains(value)));
        }
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn randsample_restores_exact_integer_population_to_its_owner() {
    let _guard = random::test_guard();
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    random::reset_rng();
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let base = 9_007_199_254_740_992_u64;
        let values = [base, base + 1];
        let shape = [1usize, 2usize];
        let source = provider
            .upload_integer(&runmat_accelerate_api::HostIntegerTensorView {
                data: runmat_accelerate_api::HostIntegerDataView::U64(&values),
                shape: &shape,
            })
            .expect("upload integer population");
        let source = source
            .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
            .expect("validated provenance");
        let Value::GpuTensor(output) = block_on(randsample::randsample_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::GpuTensor(source),
                Value::Num(2.0),
            ]),
        ))
        .expect("resident integer population") else {
            panic!("expected resident output");
        };
        assert_eq!(output.shape(), &[1, 2]);
        assert!(runmat_accelerate_api::handle_is_explicit(&output));
        assert_eq!(
            runmat_accelerate_api::handle_integer_type(&output),
            Some(runmat_accelerate_api::IntegerElementType::U64)
        );
        let downloaded =
            block_on(provider.download_integer(&output)).expect("download integer population");
        let runmat_accelerate_api::HostIntegerDataOwned::U64(mut sampled) = downloaded.data else {
            panic!("expected uint64 download");
        };
        sampled.sort_unstable();
        assert_eq!(sampled, values);
    });
}

#[test]
#[cfg(feature = "wgpu")]
fn randsample_wgpu_preserves_residency_and_class_for_all_integer_populations() {
    use crate::builtins::common::{gpu_helpers, test_support};

    let _accel_guard = test_support::accel_test_lock();
    let _ = runmat_accelerate::backend::wgpu::provider::register_wgpu_provider(
        runmat_accelerate::backend::wgpu::provider::WgpuProviderOptions::default(),
    );
    let Some(provider) = runmat_accelerate_api::provider() else {
        return;
    };
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    for storage in all_population_integer_storages() {
        let expected_dtype = storage.numeric_dtype();
        let mut expected = storage.exact_values();
        expected.sort_by_key(|value| crate::value_text!(value));
        let population = Tensor::new_integer(storage, vec![1, 2]).expect("population");
        let source = gpu_helpers::upload_tensor(provider, &population).expect("upload");
        let source = source
            .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
            .expect("validated provenance");
        let output = block_on(randsample::randsample_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::GpuTensor(source),
                Value::Num(2.0),
            ]),
        ))
        .expect("resident integer population");
        let Value::GpuTensor(output_handle) = &output else {
            panic!("expected resident output");
        };
        assert!(runmat_accelerate_api::handle_is_explicit(output_handle));
        let gathered = test_support::gather(output).expect("gather output");
        assert_eq!(gathered.numeric_dtype(), expected_dtype);
        let mut actual = gathered
            .integer_storage()
            .expect("integer output")
            .exact_values();
        actual.sort_by_key(|value| crate::value_text!(value));
        assert_eq!(actual, expected);
    }
}

#[test]
fn unidrnd_generates_with_scalar_or_array_upper_bound() {
    let _lock = random::test_guard();
    random::reset_rng();
    let out = block_on(unidrnd::unidrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(3.0),
            Value::Num(2.0),
            Value::Num(2.0),
        ]),
    ))
    .unwrap();
    match out {
        Value::Tensor(t) => {
            assert_eq!(t.shape(), &[2, 2]);
            assert!(t
                .materialize_f64()
                .iter()
                .all(|value| (1.0..=3.0).contains(value)));
        }
        other => panic!("expected tensor, got {other:?}"),
    }

    random::reset_rng();
    let n = Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0], vec![3, 1]).unwrap());
    let out = block_on(unidrnd::unidrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![n]),
    ))
    .unwrap();
    match out {
        Value::Tensor(t) => {
            assert_eq!(t.shape(), &[3, 1]);
            assert_eq!(t.materialize_f64()[0], 1.0);
            assert!((1.0..=2.0).contains(&t.materialize_f64()[1]));
            assert!((1.0..=3.0).contains(&t.materialize_f64()[2]));
        }
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn unidrnd_reads_typed_integer_upper_bound_storage_exactly() {
    let _lock = random::test_guard();
    random::reset_rng();
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let n = poisoned_int_tensor(IntegerStorage::U16(vec![3, 3, 3]), vec![3, 1], f64::NAN);
    let out = block_on(unidrnd::unidrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![n]),
    ))
    .unwrap();
    match out {
        Value::Tensor(t) => {
            assert_eq!(t.shape(), &[3, 1]);
            assert!(t.materialize_f64().iter().all(|value| value.is_finite()));
            assert!(t
                .materialize_f64()
                .iter()
                .all(|value| (1.0..=3.0).contains(value)));
        }
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn unidrnd_typed_integer_roles_are_gated_and_wide_limits_must_be_exact() {
    let _guard = random::test_guard();
    random::reset_rng();
    let compatibility = crate::compatibility::push_runmat_extensions_enabled(false);
    let limit_error = block_on(unidrnd::unidrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Int(IntValue::U16(
            3,
        ))]),
    ))
    .expect_err("typed limit must be gated");
    assert_eq!(
        limit_error.identifier(),
        UNIDRND_INTEGER_LIMIT_EXTENSION.error_identifier
    );
    let size_error = block_on(unidrnd::unidrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(3.0),
            Value::Int(IntValue::U8(2)),
        ]),
    ))
    .expect_err("typed size must be gated");
    assert_eq!(
        size_error.identifier(),
        UNIDRND_INTEGER_SIZE_EXTENSION.error_identifier
    );
    drop(compatibility);

    let extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let lossy = block_on(unidrnd::unidrnd_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Int(IntValue::U64(
            9_007_199_254_740_993,
        ))]),
    ))
    .expect_err("lossy upper limit must reject");
    assert!(lossy.message().contains("exactly representable"));
    drop(extensions);
}

#[test]
fn dividerand_partitions_indices_into_row_vectors() {
    let _lock = random::test_guard();
    random::reset_rng();
    let _guard = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
    let out = block_on(dividerand::dividerand_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(10.0),
            Value::Num(0.6),
            Value::Num(0.2),
            Value::Num(0.2),
        ]),
    ))
    .unwrap();
    match out {
        Value::OutputList(values) => {
            assert_eq!(values.len(), 3);
            let mut seen = Vec::new();
            for (value, expected_len) in values.iter().zip([6usize, 2, 2]) {
                match value {
                    Value::Tensor(t) => {
                        assert_eq!(t.shape(), &[1, expected_len]);
                        seen.extend_from_slice(&t.materialize_f64());
                    }
                    other => panic!("expected tensor indices, got {other:?}"),
                }
            }
            seen.sort_by(|a, b| a.partial_cmp(b).unwrap());
            assert_eq!(seen, (1..=10).map(|idx| idx as f64).collect::<Vec<_>>());
        }
        other => panic!("expected output list, got {other:?}"),
    }
}

#[test]
fn dividerand_supports_defaults_and_empty_partitions() {
    let _lock = random::test_guard();
    random::reset_rng();
    {
        let _guard = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
        let out = block_on(dividerand::dividerand_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(4.0)]),
        ))
        .unwrap();
        match out {
            Value::OutputList(values) => {
                let shapes = values
                    .iter()
                    .map(|value| match value {
                        Value::Tensor(t) => t.shape().to_vec(),
                        other => panic!("expected tensor indices, got {other:?}"),
                    })
                    .collect::<Vec<_>>();
                assert_eq!(shapes, vec![vec![1, 3], vec![1, 1], vec![1, 0]]);
            }
            other => panic!("expected output list, got {other:?}"),
        }
    }

    random::reset_rng();
    {
        let _guard = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
        let out = block_on(dividerand::dividerand_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Num(3.0),
                Value::Num(1.0),
                Value::Num(0.0),
                Value::Num(0.0),
            ]),
        ))
        .unwrap();
        match out {
            Value::OutputList(values) => {
                assert!(matches!(&values[0], Value::Tensor(t) if t.shape() == [1, 3]));
                assert!(matches!(&values[1], Value::Tensor(t) if t.shape() == [1, 0]));
                assert!(matches!(&values[2], Value::Tensor(t) if t.shape() == [1, 0]));
            }
            other => panic!("expected output list, got {other:?}"),
        }
    }
}

#[test]
fn dividerand_q_accepts_every_typed_integer_scalar_exactly() {
    let values = [
        IntValue::I8(3),
        IntValue::I16(3),
        IntValue::I32(3),
        IntValue::I64(3),
        IntValue::U8(3),
        IntValue::U16(3),
        IntValue::U32(3),
        IntValue::U64(3),
    ];
    for value in values {
        assert_eq!(
            parse_nonnegative_usize("dividerand", Value::Int(value), "Q").unwrap(),
            3
        );
    }
    assert_eq!(DIVIDERAND_INTEGER_CAPABILITIES.len(), 1);
}

#[test]
fn dividerand_resident_extension_rejects_before_gather() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let handle = provider
            .upload(&runmat_accelerate_api::HostTensorView {
                data: &[3.0],
                shape: &[1, 1],
            })
            .expect("resident Q upload");
        provider.reset_telemetry();
        let strict = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = block_on(dividerand::dividerand_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![Value::GpuTensor(
                handle.clone(),
            )]),
        ))
        .expect_err("resident argument must reject before gather");
        assert_eq!(
            error.identifier(),
            DIVIDERAND_RESIDENT_ARGUMENT_EXTENSION.error_identifier
        );
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
        drop(strict);
        drop(handle);
    });
}

#[test]
fn dividerand_rejects_bad_arguments() {
    let err = block_on(dividerand::dividerand_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(3.5),
            Value::Num(0.7),
            Value::Num(0.2),
            Value::Num(0.1),
        ]),
    ))
    .unwrap_err();
    assert!(err.message().contains("nonnegative integer"));

    let err = block_on(dividerand::dividerand_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(3.0),
            Value::Num(0.0),
            Value::Num(0.0),
            Value::Num(0.0),
        ]),
    ))
    .unwrap_err();
    assert!(err.message().contains("at least one ratio"));

    let err = block_on(dividerand::dividerand_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(3.0),
            Value::Num(1.0),
        ]),
    ))
    .unwrap_err();
    assert!(err.message().contains("expected Q"));
}

#[test]
fn dividerand_handles_extreme_ratios_and_rejects_excessive_q() {
    assert_eq!(
        dividerand_counts(10, [f64::MAX, f64::MAX, f64::MAX]),
        [4, 3, 3]
    );

    let err = block_on(dividerand::dividerand_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(
            (MAX_DIVIDERAND_Q + 1) as f64,
        )]),
    ))
    .unwrap_err();
    assert!(err.message().contains("maximum supported value"));
}

#[test]
fn bootstrp_descriptor_declares_integer_forms_and_extensions() {
    let builtin = runmat_builtins::builtin_catalog_entries()
        .iter()
        .find(|entry| entry.identity == runmat_builtins::BOOTSTRP_CATALOG_ENTRY.identity)
        .expect("canonical bootstrp contract");
    assert_eq!(builtin.extensions, &BOOTSTRP_EXTENSIONS);
    assert_eq!(builtin.integer_capabilities.len(), 3);
    assert_eq!(
        builtin
            .integer_capabilities
            .iter()
            .map(|capability| capability.form)
            .collect::<Vec<_>>(),
        BOOTSTRP_INTEGER_CAPABILITIES
            .iter()
            .map(|capability| capability.form)
            .collect::<Vec<_>>()
    );
}

#[test]
fn bootstrp_extensions_are_independently_mode_gated() {
    let empty_callback =
        || Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).expect("empty callback"));
    let data = || Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![2, 1]).expect("double data"));
    let integer_data = || {
        Value::Tensor(
            Tensor::new_integer(IntegerStorage::U16(vec![1, 2]), vec![2, 1]).expect("integer data"),
        )
    };
    let integer_weights = || {
        Value::Tensor(
            Tensor::new_integer(IntegerStorage::U8(vec![1, 1]), vec![2, 1])
                .expect("integer weights"),
        )
    };
    let logical_weights =
        || Value::LogicalArray(LogicalArray::new(vec![1, 1], vec![2, 1]).expect("logical weights"));

    let cases = [
        (
            vec![Value::Int(IntValue::U16(2)), empty_callback(), data()],
            BOOTSTRP_INTEGER_NBOOT_EXTENSION.error_identifier,
        ),
        (
            vec![Value::Bool(true), empty_callback(), data()],
            BOOTSTRP_LOGICAL_NBOOT_EXTENSION.error_identifier,
        ),
        (
            vec![Value::Num(2.0), empty_callback(), integer_data()],
            BOOTSTRP_INTEGER_DATA_EXTENSION.error_identifier,
        ),
        (
            vec![
                Value::Num(2.0),
                empty_callback(),
                data(),
                Value::from("Weights"),
                integer_weights(),
            ],
            BOOTSTRP_INTEGER_WEIGHTS_EXTENSION.error_identifier,
        ),
        (
            vec![
                Value::Num(2.0),
                empty_callback(),
                data(),
                Value::from("Weights"),
                logical_weights(),
            ],
            BOOTSTRP_LOGICAL_WEIGHTS_EXTENSION.error_identifier,
        ),
        (
            vec![Value::Num(2.0), Value::from("mean"), data()],
            BOOTSTRP_TEXT_CALLABLE_EXTENSION.error_identifier,
        ),
    ];

    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    for (args, identifier) in cases {
        let error = block_on(bootstrp::bootstrp_builtin(
            crate::builtins::common::test_support::builtin_arguments(args),
        ))
        .expect_err("strict mode must reject");
        assert_eq!(error.identifier(), identifier);
    }
}

#[test]
fn bootstrp_integer_extensions_preserve_exact_callback_output() {
    let _lock = random::test_guard();
    random::reset_rng();
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    let _outputs = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let wide = 9_007_199_254_740_993_u64;
    let data = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![wide, 7]), vec![2, 1]).expect("integer data"),
    );
    let weights = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U8(vec![1, 0]), vec![2, 1]).expect("integer weights"),
    );
    let Value::OutputList(outputs) = block_on(bootstrp::bootstrp_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Int(IntValue::U16(2)),
            Value::FunctionHandle("min".into()),
            data,
            Value::from("Weights"),
            weights,
        ]),
    ))
    .expect("RunMat integer bootstrap") else {
        panic!("expected output list");
    };
    assert!(matches!(
        &outputs[0],
        Value::Tensor(tensor)
            if tensor.shape() == [2, 1]
                && tensor.integer_storage() == Some(&IntegerStorage::U64(vec![wide, wide]))
    ));
    assert!(matches!(
        &outputs[1],
        Value::Tensor(tensor)
            if tensor.shape() == [2, 2]
                && tensor.materialize_f64() == vec![1.0; 4]
    ));
}

#[test]
fn bootstrp_gpu_extension_rejects_before_gather_and_admits_resident_nboot() {
    use runmat_accelerate_api::HostTensorView;

    crate::builtins::common::test_support::with_test_provider(|provider| {
        let handle = provider
            .upload(&HostTensorView {
                data: &[2.0],
                shape: &[1, 1],
            })
            .expect("resident nboot");
        let empty_callback =
            || Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).expect("empty callback"));
        let data = || Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![2, 1]).expect("double data"));
        {
            let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
            let error = block_on(bootstrp::bootstrp_builtin(
                crate::builtins::common::test_support::builtin_arguments(vec![
                    Value::GpuTensor(handle.clone()),
                    empty_callback(),
                    data(),
                ]),
            ))
            .expect_err("strict mode rejects resident input");
            assert_eq!(
                error.identifier(),
                BOOTSTRP_GPU_INPUT_EXTENSION.error_identifier
            );
        }
        {
            let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
            let Value::Tensor(output) = block_on(bootstrp::bootstrp_builtin(
                crate::builtins::common::test_support::builtin_arguments(vec![
                    Value::GpuTensor(handle),
                    empty_callback(),
                    data(),
                ]),
            ))
            .expect("RunMat resident nboot") else {
                panic!("expected empty bootstat tensor");
            };
            assert_eq!(output.shape(), &[2, 0]);
        }
    });
}

#[test]
fn bootstrp_assembles_homogeneous_callback_rows_without_class_loss() {
    let numeric_cases = [
        NumericStorage::F64(vec![1.0, 2.0]),
        NumericStorage::F32(vec![1.0, 2.0]),
        NumericStorage::I8(vec![-1, 2]),
        NumericStorage::I16(vec![-1, 2]),
        NumericStorage::I32(vec![-1, 2]),
        NumericStorage::I64(vec![-1, 2]),
        NumericStorage::U8(vec![1, 2]),
        NumericStorage::U16(vec![1, 2]),
        NumericStorage::U32(vec![1, 2]),
        NumericStorage::U64(vec![9_007_199_254_740_993, u64::MAX]),
    ];
    for storage in numeric_cases {
        let expected = storage.clone();
        let output =
            assemble_bootstat(vec![BootstatRow::Numeric(storage)], 1).expect("numeric bootstat");
        let Value::Tensor(tensor) = output else {
            panic!("expected tensor bootstat");
        };
        assert_eq!(tensor.shape(), &[1, 2]);
        assert_eq!(tensor.into_numeric_storage(), Ok(expected));
    }

    let Value::LogicalArray(logical) =
        assemble_bootstat(vec![BootstatRow::Logical(vec![1, 0])], 1).expect("logical bootstat")
    else {
        panic!("expected logical bootstat");
    };
    assert_eq!(logical.shape, vec![1, 2]);
    assert_eq!(logical.data, vec![1, 0]);
}

#[test]
fn bootstrp_weighted_mean_returns_stats_and_samples() {
    let _lock = random::test_guard();
    random::reset_rng();
    let data = Value::Tensor(Tensor::new(vec![10.0, 20.0, 30.0], vec![3, 1]).unwrap());
    let _guard = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let out = block_on(bootstrp::bootstrp_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(4.0),
            Value::FunctionHandle("mean".into()),
            data,
            Value::from("Weights"),
            Value::Tensor(Tensor::new(vec![1.0, 0.0, 0.0], vec![3, 1]).unwrap()),
        ]),
    ))
    .unwrap();
    match out {
        Value::OutputList(values) => {
            assert_eq!(values.len(), 2);
            match &values[0] {
                Value::Tensor(t) => {
                    assert_eq!(t.shape(), &[4, 1]);
                    assert_eq!(t.materialize_f64(), vec![10.0; 4]);
                }
                Value::Num(value) => assert_eq!(*value, 10.0),
                other => panic!("expected tensor bootstat, got {other:?}"),
            }
            match &values[1] {
                Value::Tensor(t) => {
                    assert_eq!(t.shape(), &[3, 4]);
                    assert_eq!(t.materialize_f64(), vec![1.0; 12]);
                }
                other => panic!("expected tensor bootsam, got {other:?}"),
            }
        }
        other => panic!("expected output list, got {other:?}"),
    }
}

#[test]
fn bootstrp_empty_function_returns_indices_without_evaluating() {
    let _lock = random::test_guard();
    random::reset_rng();
    let data = Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0], vec![3, 1]).unwrap());
    let _guard = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let out = block_on(bootstrp::bootstrp_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(2.0),
            Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).unwrap()),
            data,
        ]),
    ))
    .unwrap();
    match out {
        Value::OutputList(values) => {
            assert_eq!(values.len(), 2);
            match &values[0] {
                Value::Tensor(t) => assert_eq!(t.shape(), &[2, 0]),
                other => panic!("expected empty tensor bootstat, got {other:?}"),
            }
            match &values[1] {
                Value::Tensor(t) => {
                    assert_eq!(t.shape(), &[3, 2]);
                    assert!(t
                        .materialize_f64()
                        .iter()
                        .all(|idx| (1.0..=3.0).contains(idx)));
                }
                other => panic!("expected tensor bootsam, got {other:?}"),
            }
        }
        other => panic!("expected output list, got {other:?}"),
    }
}

#[test]
fn bootstrp_multiple_data_arguments_sample_rows_together() {
    let _lock = random::test_guard();
    random::reset_rng();
    let x = Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![4, 1]).unwrap());
    let y = Value::Tensor(Tensor::new(vec![2.0, 4.0, 6.0, 8.0], vec![4, 1]).unwrap());
    let out = block_on(bootstrp::bootstrp_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(3.0),
            Value::FunctionHandle("corr".into()),
            x,
            y,
        ]),
    ))
    .unwrap();
    match out {
        Value::Tensor(t) => assert_eq!(t.shape(), &[3, 1]),
        other => panic!("expected tensor bootstat, got {other:?}"),
    }
}

#[test]
fn bootstrp_scalar_data_arguments_are_passed_through() {
    let _lock = random::test_guard();
    random::reset_rng();
    let out = block_on(bootstrp::bootstrp_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(3.0),
            Value::FunctionHandle("mean".into()),
            Value::Num(42.0),
        ]),
    ))
    .unwrap();
    match out {
        Value::Tensor(t) => {
            assert_eq!(t.shape(), &[3, 1]);
            assert_eq!(t.materialize_f64(), vec![42.0; 3]);
        }
        other => panic!("expected tensor bootstat, got {other:?}"),
    }
}

#[test]
fn bootstrp_row_vector_sampling_ignores_scalar_passthrough_for_axis_choice() {
    let _lock = random::test_guard();
    random::reset_rng();
    let row = Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![1, 4]).unwrap());
    let _guard = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let out = block_on(bootstrp::bootstrp_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(2.0),
            Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).unwrap()),
            row,
            Value::from("tag"),
        ]),
    ))
    .unwrap();
    match out {
        Value::OutputList(values) => match &values[1] {
            Value::Tensor(t) => {
                assert_eq!(t.shape(), &[4, 2]);
                assert!(t
                    .materialize_f64()
                    .iter()
                    .all(|idx| (1.0..=4.0).contains(idx)));
            }
            other => panic!("expected tensor bootsam, got {other:?}"),
        },
        other => panic!("expected output list, got {other:?}"),
    }
}

#[test]
fn bootstrp_rejects_mismatched_data_and_extra_outputs() {
    let x = Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0], vec![3, 1]).unwrap());
    let y = Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap());
    let err = block_on(bootstrp::bootstrp_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(2.0),
            Value::FunctionHandle("corr".into()),
            x,
            y,
        ]),
    ))
    .unwrap_err();
    assert!(err.message().contains("same number of rows"));

    let _guard = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
    let data = Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0], vec![3, 1]).unwrap());
    let err = block_on(bootstrp::bootstrp_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(2.0),
            Value::FunctionHandle("definitely_missing_bootstrap_callback".into()),
            data,
        ]),
    ))
    .unwrap_err();
    assert!(err.message().contains("too many output"));
}

#[test]
fn sampling_count_parsers_preserve_typed_integers_and_reject_lossy_f64() {
    assert_eq!(
        parse_positive_usize("test", &Value::Int(runmat_value::IntValue::U16(3)), "k",).unwrap(),
        3
    );
    assert_eq!(
        parse_nonnegative_usize("test", Value::Int(runmat_value::IntValue::U16(0)), "Q",).unwrap(),
        0
    );
    for value in [
        Value::Int(runmat_value::IntValue::I8(-1)),
        Value::Num(1.5),
        Value::Num(usize::MAX as f64 + 1.0),
    ] {
        assert!(parse_positive_usize("test", &value, "k").is_err());
    }
    for value in [
        Value::Int(runmat_value::IntValue::I8(-1)),
        Value::Num(-0.5),
        Value::Num(usize::MAX as f64 + 1.0),
    ] {
        assert!(parse_nonnegative_usize("test", value, "Q").is_err());
    }
}

#[test]
fn sampling_scalar_parsers_read_typed_integer_tensor_storage_exactly() {
    assert_eq!(
        parse_positive_usize(
            "datasample",
            &poisoned_int_tensor(IntegerStorage::U16(vec![3]), vec![1, 1], f64::NAN),
            "k",
        )
        .unwrap(),
        3
    );
    assert!(parse_positive_usize(
        "datasample",
        &poisoned_int_tensor(IntegerStorage::I16(vec![-1]), vec![1, 1], 3.0),
        "k",
    )
    .is_err());
    assert_eq!(
        parse_nonnegative_usize(
            "dividerand",
            poisoned_int_tensor(IntegerStorage::U16(vec![4]), vec![1, 1], -1.0),
            "Q",
        )
        .unwrap(),
        4
    );
    assert!(parse_nonnegative_usize(
        "dividerand",
        poisoned_int_tensor(IntegerStorage::I16(vec![-1]), vec![1, 1], 4.0),
        "Q",
    )
    .is_err());
    assert_eq!(
        parse_nonnegative_scalar_ratio(
            poisoned_int_tensor(IntegerStorage::U8(vec![1]), vec![1, 1], f64::NAN),
            "trainRatio",
        )
        .unwrap(),
        1.0
    );
}

#[test]
fn bootstrp_empty_function_detection_uses_typed_integer_storage_length() {
    let scalar =
        Tensor::new_integer(IntegerStorage::U16(vec![1]), vec![1, 1]).expect("typed scalar");
    assert!(!is_empty_function(&Value::Tensor(scalar)));

    let empty =
        Tensor::new_integer(IntegerStorage::U16(Vec::new()), vec![0, 0]).expect("typed empty");
    assert!(is_empty_function(&Value::Tensor(empty)));
}

#[test]
fn sampling_weight_and_bootstat_converters_read_typed_integer_storage_exactly() {
    assert_eq!(
        parse_weights(
            "datasample",
            poisoned_int_tensor(IntegerStorage::U16(vec![0, 2, 3]), vec![3, 1], f64::NAN),
            3,
        )
        .unwrap(),
        vec![0.0, 2.0, 3.0]
    );

    let BootstatRow::Numeric(storage) = block_on(bootstat_row(poisoned_int_tensor(
        IntegerStorage::I16(vec![4, 5]),
        vec![1, 2],
        f64::NAN,
    )))
    .unwrap() else {
        panic!("expected numeric callback row");
    };
    assert_eq!(storage, NumericStorage::I16(vec![4, 5]));
}
