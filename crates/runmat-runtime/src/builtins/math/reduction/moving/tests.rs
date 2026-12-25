use super::*;
use futures::executor::block_on;
use runmat_accelerate_api::HostTensorView;
use runmat_value::{IntegerComplexStorage, IntegerStorage, NumericStorage};

fn call(name: &'static str, op: MovingOp, args: Vec<Value>) -> BuiltinResult<Value> {
    block_on(dispatch::moving_builtin(
        None,
        name,
        op,
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
}

fn tensor(data: Vec<f64>, shape: Vec<usize>) -> Value {
    Value::Tensor(Tensor::new(data, shape).unwrap())
}

#[test]
fn moving_operations_reject_typed_complex_integer_inputs() {
    let input = Value::ComplexTensor(
        ComplexTensor::new_integer(
            IntegerComplexStorage::new(
                IntegerStorage::U64(vec![u64::MAX]),
                IntegerStorage::U64(vec![1]),
            )
            .expect("storage"),
            vec![1, 1],
        )
        .expect("tensor"),
    );
    let err = call("movmean", MovingOp::Mean, vec![input, Value::Num(1.0)])
        .expect_err("typed complex integer input must reject");
    assert!(err.message().contains("complex numbers with integer types"));
}

#[test]
fn moving_integer_data_contracts_are_operation_specific() {
    let storages = vec![
        IntegerStorage::I8(vec![1, 3, 2]),
        IntegerStorage::I16(vec![1, 3, 2]),
        IntegerStorage::I32(vec![1, 3, 2]),
        IntegerStorage::I64(vec![1, 3, 2]),
        IntegerStorage::U8(vec![1, 3, 2]),
        IntegerStorage::U16(vec![1, 3, 2]),
        IntegerStorage::U32(vec![1, 3, 2]),
        IntegerStorage::U64(vec![1, 3, 2]),
    ];
    for storage in storages {
        let dtype = storage.numeric_dtype();
        for (name, op) in [
            ("movsum", MovingOp::Sum),
            ("movprod", MovingOp::Prod),
            ("movmean", MovingOp::Mean),
        ] {
            let input = Tensor::new_integer(storage.clone(), vec![1, 3]).expect("integer input");
            let output = expect_tensor(
                call(name, op, vec![Value::Tensor(input), Value::Num(1.0)])
                    .expect("floating moving reduction"),
            );
            assert_eq!(
                output
                    .into_numeric_storage()
                    .expect("numeric output")
                    .numeric_dtype(),
                runmat_value::NumericDType::F64,
                "{name} with {dtype:?}"
            );
        }
        for (name, op) in [
            ("movmin", MovingOp::Min),
            ("movmax", MovingOp::Max),
            ("movmedian", MovingOp::Median),
        ] {
            let input = Tensor::new_integer(storage.clone(), vec![1, 3]).expect("integer input");
            let output = expect_tensor(
                call(name, op, vec![Value::Tensor(input), Value::Num(3.0)])
                    .expect("exact moving reduction"),
            );
            assert_eq!(output.numeric_dtype(), dtype, "{name} with {dtype:?}");
        }
    }
}

#[test]
fn moving_integer_extrema_and_median_are_exact_above_flintmax() {
    let base = (1_u64 << 63) + 16;
    let input = || {
        Value::Tensor(
            Tensor::new_integer(
                IntegerStorage::U64(vec![base, base + 2, base + 1]),
                vec![1, 3],
            )
            .expect("wide input"),
        )
    };
    let expected = [
        ("movmin", MovingOp::Min, vec![base, base, base + 1]),
        ("movmax", MovingOp::Max, vec![base + 2, base + 2, base + 2]),
        (
            "movmedian",
            MovingOp::Median,
            vec![base + 1, base + 1, base + 2],
        ),
    ];
    for (name, op, expected) in expected {
        let output = expect_tensor(
            call(name, op, vec![input(), Value::Num(3.0)]).expect("wide moving reduction"),
        );
        assert_eq!(
            output
                .integer_storage()
                .expect("integer output")
                .exact_values(),
            expected.into_iter().map(IntValue::U64).collect::<Vec<_>>(),
            "{name}"
        );
    }
}

#[test]
fn moving_integer_endpoint_fill_stays_exact() {
    let fill = u64::MAX;
    let input = Tensor::new_integer(IntegerStorage::U64(vec![fill - 2, fill - 3]), vec![1, 2])
        .expect("wide input");
    let output = expect_tensor(
        call(
            "movmax",
            MovingOp::Max,
            vec![
                Value::Tensor(input),
                Value::Num(3.0),
                Value::from("Endpoints"),
                Value::Int(IntValue::U64(fill)),
            ],
        )
        .expect("exact endpoint fill"),
    );
    assert_eq!(
        output
            .integer_storage()
            .expect("integer output")
            .exact_values(),
        vec![IntValue::U64(fill), IntValue::U64(fill)]
    );
}

#[test]
fn moving_dispersion_rejects_every_integer_data_class() {
    let storages = vec![
        IntegerStorage::I8(vec![1]),
        IntegerStorage::I16(vec![1]),
        IntegerStorage::I32(vec![1]),
        IntegerStorage::I64(vec![1]),
        IntegerStorage::U8(vec![1]),
        IntegerStorage::U16(vec![1]),
        IntegerStorage::U32(vec![1]),
        IntegerStorage::U64(vec![1]),
    ];
    for storage in storages {
        for (name, op) in [("movstd", MovingOp::Std), ("movvar", MovingOp::Var)] {
            let input = Tensor::new_integer(storage.clone(), vec![1, 1]).expect("integer input");
            for extensions_enabled in [false, true] {
                let _compat =
                    crate::compatibility::push_runmat_extensions_enabled(extensions_enabled);
                let error = call(
                    name,
                    op,
                    vec![Value::Tensor(input.clone()), Value::Num(1.0)],
                )
                .expect_err("integer data must reject");
                assert_eq!(
                    error.identifier(),
                    Some(if name == "movstd" {
                        "RunMat:movstd:InvalidInput"
                    } else {
                        "RunMat:movvar:InvalidInput"
                    })
                );
            }
        }
    }
}

#[test]
fn moving_dispersion_rejects_resident_integer_data_before_provider_dispatch() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let input = Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1])
            .expect("integer input");
        let handle = gpu_helpers::upload_tensor(provider, &input).expect("integer upload");
        for (name, op) in [("movstd", MovingOp::Std), ("movvar", MovingOp::Var)] {
            for extensions_enabled in [false, true] {
                let _compat =
                    crate::compatibility::push_runmat_extensions_enabled(extensions_enabled);
                let error = call(
                    name,
                    op,
                    vec![Value::GpuTensor(handle.clone()), Value::Num(1.0)],
                )
                .expect_err("resident integer data must reject");
                assert_eq!(
                    error.identifier(),
                    Some(if name == "movstd" {
                        "RunMat:movstd:InvalidInput"
                    } else {
                        "RunMat:movvar:InvalidInput"
                    })
                );
            }
        }
        handle.release().unwrap();
    });
}

#[test]
fn moving_dispersion_typed_integer_controls_follow_compatibility_mode() {
    for (name, op, identifier) in [
        (
            "movstd",
            MovingOp::Std,
            "RunMat:compatibility:MovstdTypedIntegerControlExtension",
        ),
        (
            "movvar",
            MovingOp::Var,
            "RunMat:compatibility:MovvarTypedIntegerControlExtension",
        ),
    ] {
        let args = || {
            vec![
                tensor(vec![1.0, 2.0, 3.0], vec![1, 3]),
                Value::Num(3.0),
                Value::Int(IntValue::U64(1)),
            ]
        };
        {
            let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
            let error = call(name, op, args()).expect_err("strict mode must reject");
            assert_eq!(error.identifier(), Some(identifier));
        }
        {
            let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
            call(name, op, args()).expect("RunMat mode accepts typed integer control");
        }
    }
}

fn expect_tensor(value: Value) -> Tensor {
    match value {
        Value::Tensor(t) => t,
        Value::Num(n) => Tensor::new(vec![n], vec![1, 1]).unwrap(),
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn gpu_count_window_reductions_return_resident_results() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let input = provider
            .upload(&HostTensorView {
                data: &[1.0, 2.0, f64::NAN, 4.0],
                shape: &[1, 4],
            })
            .expect("upload");
        let result = call(
            "movsum",
            MovingOp::Sum,
            vec![
                Value::GpuTensor(input.clone()),
                Value::Num(3.0),
                Value::from("omitnan"),
            ],
        )
        .expect("movsum gpu");
        let Value::GpuTensor(sum_handle) = result else {
            panic!("expected resident gpu result");
        };
        assert!(runmat_accelerate_api::provider_for_handle(&sum_handle).is_some());
        let sum =
            crate::builtins::common::test_support::gather(Value::GpuTensor(sum_handle.clone()))
                .expect("gather sum");
        assert_eq!(sum.shape(), [1, 4]);
        assert_eq!(sum.materialize_f64(), vec![3.0, 3.0, 6.0, 4.0]);

        let var_input = provider
            .upload(&HostTensorView {
                data: &[1.0, 2.0],
                shape: &[1, 2],
            })
            .expect("upload var");
        let result = call(
            "movvar",
            MovingOp::Var,
            vec![
                Value::GpuTensor(var_input.clone()),
                Value::Num(3.0),
                Value::from("Endpoints"),
                Value::Num(0.0),
            ],
        )
        .expect("movvar gpu");
        let Value::GpuTensor(var_handle) = result else {
            panic!("expected resident gpu var result");
        };
        assert!(runmat_accelerate_api::provider_for_handle(&var_handle).is_some());
        let var =
            crate::builtins::common::test_support::gather(Value::GpuTensor(var_handle.clone()))
                .expect("gather var");
        assert_eq!(var.shape(), [1, 2]);
        assert_eq!(var.materialize_f64(), vec![1.0, 1.0]);

        let median_input = provider
            .upload(&HostTensorView {
                data: &[1.0, f64::NAN, 3.0, 9.0],
                shape: &[1, 4],
            })
            .expect("upload median");
        let result = call(
            "movmedian",
            MovingOp::Median,
            vec![
                Value::GpuTensor(median_input.clone()),
                Value::Num(3.0),
                Value::from("omitnan"),
            ],
        )
        .expect("movmedian gpu");
        let Value::GpuTensor(median_handle) = result else {
            panic!("expected resident gpu median result");
        };
        assert!(runmat_accelerate_api::provider_for_handle(&median_handle).is_some());
        let median =
            crate::builtins::common::test_support::gather(Value::GpuTensor(median_handle.clone()))
                .expect("gather median");
        assert_eq!(median.shape(), [1, 4]);
        assert_eq!(median.materialize_f64(), vec![1.0, 2.0, 6.0, 6.0]);

        input.release().unwrap();
        sum_handle.release().unwrap();
        var_input.release().unwrap();
        var_handle.release().unwrap();
        median_input.release().unwrap();
        median_handle.release().unwrap();
    });
}

#[test]
fn movsum_shrink_vector() {
    let result = call(
        "movsum",
        MovingOp::Sum,
        vec![tensor(vec![1., 2., 3., 4.], vec![1, 4]), Value::Num(3.0)],
    )
    .expect("movsum");
    let out = expect_tensor(result);
    assert_eq!(out.shape(), [1, 4]);
    assert_eq!(out.materialize_f64(), vec![3.0, 6.0, 9.0, 7.0]);
}

#[test]
fn moving_real_preserves_native_single_output_class() {
    let input = Tensor::from_f32(vec![1.0, 2.0, 3.0, 4.0], vec![1, 4]).expect("input");
    let result = call(
        "movmean",
        MovingOp::Mean,
        vec![Value::Tensor(input), Value::Num(3.0)],
    )
    .expect("movmean");
    let output = expect_tensor(result);
    assert_eq!(
        output.into_numeric_storage().expect("native storage"),
        NumericStorage::F32(vec![1.5, 2.0, 3.0, 3.5])
    );
}

#[test]
fn movmean_matrix_dimension_two() {
    let input = tensor(vec![1., 2., 3., 4., 5., 6.], vec![2, 3]);
    let result = call(
        "movmean",
        MovingOp::Mean,
        vec![input, Value::Num(3.0), Value::Num(2.0)],
    )
    .expect("movmean");
    let out = expect_tensor(result);
    assert_eq!(out.shape(), [2, 3]);
    assert_eq!(out.materialize_f64(), vec![2.0, 3.0, 3.0, 4.0, 4.0, 5.0]);
}

#[test]
fn movprod_omitnan_and_asymmetric_window() {
    let input = tensor(vec![2., f64::NAN, 3., 4.], vec![1, 4]);
    let window = tensor(vec![1., 0.], vec![1, 2]);
    let result = call(
        "movprod",
        MovingOp::Prod,
        vec![input, window, Value::from("omitnan")],
    )
    .expect("movprod");
    let out = expect_tensor(result);
    assert_eq!(out.materialize_f64(), vec![2.0, 2.0, 3.0, 12.0]);
}

#[test]
fn moving_window_vector_reads_typed_integer_storage_exactly() {
    for shape in [vec![1, 2], vec![2, 1], vec![1, 2, 1]] {
        let window = Tensor::new_integer(IntegerStorage::I16(vec![1, 0]), shape).unwrap();
        assert!(arguments::parse_window("movsum", &Value::Tensor(window)).is_ok());
    }
    let window = Tensor::new_integer(IntegerStorage::I16(vec![1, 0]), vec![1, 1, 2]).unwrap();
    assert_eq!(
        arguments::parse_window("movsum", &Value::Tensor(window))
            .unwrap_err()
            .identifier(),
        Some("RunMat:movsum:InvalidArgument"),
    );
    let input = tensor(vec![2., f64::NAN, 3., 4.], vec![1, 4]);
    let window = Tensor::new_integer(IntegerStorage::I16(vec![1, 0]), vec![1, 2]).expect("window");

    let result = call(
        "movprod",
        MovingOp::Prod,
        vec![input, Value::Tensor(window), Value::from("omitnan")],
    )
    .expect("movprod");
    let out = expect_tensor(result);
    assert_eq!(out.materialize_f64(), vec![2.0, 2.0, 3.0, 12.0]);
}

#[test]
fn moving_window_uses_all_integer_storage_classes_without_mirror() {
    let storages = vec![
        IntegerStorage::I8(vec![3]),
        IntegerStorage::I16(vec![3]),
        IntegerStorage::I32(vec![3]),
        IntegerStorage::I64(vec![3]),
        IntegerStorage::U8(vec![3]),
        IntegerStorage::U16(vec![3]),
        IntegerStorage::U32(vec![3]),
        IntegerStorage::U64(vec![3]),
    ];
    for storage in storages {
        let window = Tensor::new_integer(storage, vec![1, 1]).expect("window");
        assert!(matches!(
            arguments::parse_window("movsum", &Value::Tensor(window)),
            Ok(WindowSpec::Counts {
                before: 1,
                after: 1
            })
        ));
    }
}

#[test]
fn movmin_fill_endpoint_includes_fill_value() {
    let result = call(
        "movmin",
        MovingOp::Min,
        vec![
            tensor(vec![4., 2., 8.], vec![1, 3]),
            Value::Num(3.0),
            Value::from("Endpoints"),
            Value::Num(0.0),
        ],
    )
    .expect("movmin");
    let out = expect_tensor(result);
    assert_eq!(out.materialize_f64(), vec![0.0, 2.0, 0.0]);
}

#[test]
fn movmax_discard_endpoint_shortens_dimension() {
    let result = call(
        "movmax",
        MovingOp::Max,
        vec![
            tensor(vec![1., 9., 3., 4.], vec![1, 4]),
            Value::Num(3.0),
            Value::from("Endpoints"),
            Value::from("discard"),
        ],
    )
    .expect("movmax");
    let out = expect_tensor(result);
    assert_eq!(out.shape(), [1, 2]);
    assert_eq!(out.materialize_f64(), vec![9.0, 9.0]);
}

#[test]
fn movmedian_even_window_uses_average_middle() {
    let result = call(
        "movmedian",
        MovingOp::Median,
        vec![tensor(vec![1., 10., 3., 8.], vec![1, 4]), Value::Num(2.0)],
    )
    .expect("movmedian");
    let out = expect_tensor(result);
    assert_eq!(out.materialize_f64(), vec![1.0, 5.5, 6.5, 5.5]);
}

#[test]
fn movstd_defaults_to_sample_normalization_and_accepts_population_weight() {
    let input = tensor(vec![4., 8., 6.], vec![1, 3]);
    let sample = call(
        "movstd",
        MovingOp::Std,
        vec![input.clone(), Value::Num(3.0)],
    )
    .expect("movstd sample");
    let population = call(
        "movstd",
        MovingOp::Std,
        vec![input, Value::Num(3.0), Value::Num(1.0)],
    )
    .expect("movstd population");
    let sample = expect_tensor(sample);
    let population = expect_tensor(population);
    assert!((sample.materialize_f64()[0] - 8.0_f64.sqrt()).abs() < 1e-12);
    assert!((sample.materialize_f64()[1] - 2.0).abs() < 1e-12);
    assert!((sample.materialize_f64()[2] - 2.0_f64.sqrt()).abs() < 1e-12);
    assert!((population.materialize_f64()[0] - 2.0).abs() < 1e-12);
    assert!((population.materialize_f64()[1] - (8.0_f64 / 3.0).sqrt()).abs() < 1e-12);
    assert!((population.materialize_f64()[2] - 1.0).abs() < 1e-12);
}

#[test]
fn movstd_normalization_reads_typed_integer_tensor_storage_exactly() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let input = tensor(vec![4., 8., 6.], vec![1, 3]);
    let normalization =
        Tensor::new_integer(IntegerStorage::U64(vec![1]), vec![1, 1]).expect("integer tensor");

    let result = call(
        "movstd",
        MovingOp::Std,
        vec![input, Value::Num(3.0), Value::Tensor(normalization)],
    )
    .expect("movstd population");
    let output = expect_tensor(result);
    assert!((output.materialize_f64()[0] - 2.0).abs() < 1e-12);
    assert!((output.materialize_f64()[1] - (8.0_f64 / 3.0).sqrt()).abs() < 1e-12);
    assert!((output.materialize_f64()[2] - 1.0).abs() < 1e-12);
}

#[test]
fn moving_normalization_uses_all_integer_storage_classes_without_mirror() {
    let storages = vec![
        IntegerStorage::I8(vec![1]),
        IntegerStorage::I16(vec![1]),
        IntegerStorage::I32(vec![1]),
        IntegerStorage::I64(vec![1]),
        IntegerStorage::U8(vec![1]),
        IntegerStorage::U16(vec![1]),
        IntegerStorage::U32(vec![1]),
        IntegerStorage::U64(vec![1]),
    ];
    for storage in storages {
        let normalization = Tensor::new_integer(storage, vec![1, 1]).expect("normalization");
        assert!(matches!(
            arguments::parse_variance_normalization("movstd", &Value::Tensor(normalization)),
            Ok(Some(VarianceNormalization::Population))
        ));
    }
}

#[test]
fn movstd_uses_weight_then_dimension_grammar() {
    let input = tensor(vec![4., -1., -1., 8., -2., 3., 6., -3., 4.], vec![3, 3]);
    let result = call(
        "movstd",
        MovingOp::Std,
        vec![input, Value::Num(3.0), Value::Num(0.0), Value::Num(2.0)],
    )
    .expect("movstd dim");
    let out = expect_tensor(result);
    assert_eq!(out.shape(), [3, 3]);
    assert!((out.materialize_f64()[0] - 8.0_f64.sqrt()).abs() < 1e-12);
    assert!((out.materialize_f64()[1] - (0.5_f64).sqrt()).abs() < 1e-12);
    assert!((out.materialize_f64()[2] - 8.0_f64.sqrt()).abs() < 1e-12);
    assert!((out.materialize_f64()[3] - 2.0).abs() < 1e-12);
    assert!((out.materialize_f64()[4] - 1.0).abs() < 1e-12);
    assert!((out.materialize_f64()[5] - (7.0_f64).sqrt()).abs() < 1e-12);
}

#[test]
fn movstd_combines_weight_dimension_and_nanflag() {
    let input = tensor(
        vec![4., -1., -1., f64::NAN, -2., 3., 6., -3., 4.],
        vec![3, 3],
    );
    let result = call(
        "movstd",
        MovingOp::Std,
        vec![
            input,
            Value::Num(3.0),
            Value::Num(0.0),
            Value::Num(2.0),
            Value::from("omitnan"),
        ],
    )
    .expect("movstd dim omitnan");
    let out = expect_tensor(result);
    assert_eq!(out.shape(), [3, 3]);
    assert_eq!(out.materialize_f64()[0], 0.0);
    assert!((out.materialize_f64()[1] - 0.5_f64.sqrt()).abs() < 1e-12);
    assert!((out.materialize_f64()[2] - 8.0_f64.sqrt()).abs() < 1e-12);
    assert!((out.materialize_f64()[3] - 2.0_f64.sqrt()).abs() < 1e-12);
    assert_eq!(out.materialize_f64()[6], 0.0);
}

#[test]
fn movstd_rejects_dimension_without_explicit_weight() {
    let err = call(
        "movstd",
        MovingOp::Std,
        vec![
            tensor(vec![1., 2., 3.], vec![1, 3]),
            Value::Num(3.0),
            Value::Num(2.0),
        ],
    )
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:movstd:InvalidArgument"));
}

#[test]
fn movvar_supports_omitnan_endpoints_and_samplepoints() {
    let omit = call(
        "movvar",
        MovingOp::Var,
        vec![
            tensor(vec![4., f64::NAN, -1.], vec![1, 3]),
            Value::Num(3.0),
            Value::from("omitnan"),
        ],
    )
    .expect("movvar omitnan");
    assert_eq!(expect_tensor(omit).materialize_f64(), vec![0.0, 12.5, 0.0]);

    let fill = call(
        "movvar",
        MovingOp::Var,
        vec![
            tensor(vec![1., 2.], vec![1, 2]),
            Value::Num(3.0),
            Value::from("Endpoints"),
            Value::Num(0.0),
        ],
    )
    .expect("movvar fill");
    assert_eq!(expect_tensor(fill).materialize_f64(), vec![1.0, 1.0]);

    let sample_points = call(
        "movvar",
        MovingOp::Var,
        vec![
            tensor(vec![1., 2., 4.], vec![1, 3]),
            Value::Num(2.1),
            Value::from("SamplePoints"),
            tensor(vec![0., 1., 3.], vec![1, 3]),
        ],
    )
    .expect("movvar samplepoints");
    assert_eq!(
        expect_tensor(sample_points).materialize_f64(),
        vec![0.5, 0.5, 0.0]
    );
}

#[test]
fn movvar_large_repeated_fill_uses_stable_accumulation() {
    let result = call(
        "movvar",
        MovingOp::Var,
        vec![
            tensor(vec![1.0e308], vec![1, 1]),
            Value::Num(1_000_001.0),
            Value::from("Endpoints"),
            Value::Num(1.0e308),
        ],
    )
    .expect("movvar stable fill");
    let out = expect_tensor(result);
    assert_eq!(out.shape(), [1, 1]);
    assert_eq!(out.materialize_f64(), vec![0.0]);
}

#[test]
fn movstd_discard_endpoint_shortens_dimension() {
    let result = call(
        "movstd",
        MovingOp::Std,
        vec![
            tensor(vec![1., 2., 3., 4.], vec![1, 4]),
            Value::Num(3.0),
            Value::from("Endpoints"),
            Value::from("discard"),
        ],
    )
    .expect("movstd discard");
    let out = expect_tensor(result);
    assert_eq!(out.shape(), [1, 2]);
    assert_eq!(out.materialize_f64(), vec![1.0, 1.0]);
}

#[test]
fn complex_movvar_uses_squared_complex_distance() {
    let input = Value::ComplexTensor(
        ComplexTensor::new(vec![(1., 0.), (3., 0.), (3., 4.)], vec![1, 3]).unwrap(),
    );
    let result =
        call("movvar", MovingOp::Var, vec![input, Value::Num(3.0)]).expect("complex movvar");
    let out = expect_tensor(result);
    assert_eq!(out.shape(), [1, 3]);
    assert!((out.materialize_f64()[0] - 2.0).abs() < 1e-12);
    assert!((out.materialize_f64()[1] - 20.0 / 3.0).abs() < 1e-12);
}

#[test]
fn moving_include_nan_by_default() {
    let result = call(
        "movsum",
        MovingOp::Sum,
        vec![tensor(vec![1., f64::NAN, 3.], vec![1, 3]), Value::Num(3.0)],
    )
    .expect("movsum");
    let out = expect_tensor(result);
    assert!(out.materialize_f64()[0].is_nan());
    assert!(out.materialize_f64()[1].is_nan());
    assert!(out.materialize_f64()[2].is_nan());
}

#[test]
fn complex_movsum_supported() {
    let input = Value::ComplexTensor(
        ComplexTensor::new(vec![(1., 1.), (2., -1.), (3., 0.)], vec![1, 3]).unwrap(),
    );
    let result = call("movsum", MovingOp::Sum, vec![input, Value::Num(3.0)]).expect("movsum");
    let Value::ComplexTensor(out) = result else {
        panic!("expected complex tensor");
    };
    assert_eq!(
        out.materialize_f64(),
        vec![(3.0, 0.0), (6.0, 0.0), (5.0, -1.0)]
    );
}

#[test]
fn samplepoints_support_irregular_numeric_windows() {
    for shape in [vec![2, 2], vec![1, 1, 4]] {
        let error = call(
            "movsum",
            MovingOp::Sum,
            vec![
                tensor(vec![1., 2., 3., 4.], vec![1, 4]),
                Value::Num(2.1),
                Value::from("SamplePoints"),
                tensor(vec![0., 1., 3., 4.], shape),
            ],
        )
        .unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:movsum:InvalidArgument"));
    }
    let result = call(
        "movsum",
        MovingOp::Sum,
        vec![
            tensor(vec![1., 2., 3.], vec![1, 3]),
            Value::Num(2.1),
            Value::from("SamplePoints"),
            tensor(vec![0., 1., 3.], vec![1, 3]),
        ],
    )
    .expect("movsum samplepoints");
    let out = expect_tensor(result);
    assert_eq!(out.materialize_f64(), vec![3.0, 3.0, 3.0]);
}

#[test]
fn moving_gpu_sample_points_follow_compatibility_mode() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        for (name, op, identifier) in [
            (
                "movsum",
                MovingOp::Sum,
                "RunMat:compatibility:MovsumGpuSamplePointsExtension",
            ),
            (
                "movprod",
                MovingOp::Prod,
                "RunMat:compatibility:MovprodGpuSamplePointsExtension",
            ),
            (
                "movmean",
                MovingOp::Mean,
                "RunMat:compatibility:MovmeanGpuSamplePointsExtension",
            ),
            (
                "movmedian",
                MovingOp::Median,
                "RunMat:compatibility:MovmedianGpuSamplePointsExtension",
            ),
            (
                "movmin",
                MovingOp::Min,
                "RunMat:compatibility:MovminGpuSamplePointsExtension",
            ),
            (
                "movmax",
                MovingOp::Max,
                "RunMat:compatibility:MovmaxGpuSamplePointsExtension",
            ),
            (
                "movstd",
                MovingOp::Std,
                "RunMat:compatibility:MovstdGpuSamplePointsExtension",
            ),
            (
                "movvar",
                MovingOp::Var,
                "RunMat:compatibility:MovvarGpuSamplePointsExtension",
            ),
        ] {
            let input = provider
                .upload(&HostTensorView {
                    data: &[1.0, 2.0, 4.0],
                    shape: &[1, 3],
                })
                .expect("upload");
            let args = || {
                vec![
                    Value::GpuTensor(input.clone()),
                    Value::Num(2.1),
                    Value::from("SamplePoints"),
                    tensor(vec![0.0, 1.0, 3.0], vec![1, 3]),
                ]
            };
            {
                let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
                let error = call(name, op, args()).expect_err("strict mode must reject");
                assert_eq!(error.identifier(), Some(identifier));
            }
            {
                let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
                let output = call(name, op, args()).expect("RunMat mode accepts GPU SamplePoints");
                let Value::GpuTensor(output) = output else {
                    panic!("{name} must return a resident result");
                };
                output.release().unwrap();
            }
            input.release().unwrap();
        }
    });
}

#[test]
fn movmedian_gpu_large_window_follows_compatibility_mode() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let values = (0..33).map(f64::from).collect::<Vec<_>>();
        let input = provider
            .upload(&HostTensorView {
                data: &values,
                shape: &[1, 33],
            })
            .expect("upload");
        {
            let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
            let error = call(
                "movmedian",
                MovingOp::Median,
                vec![Value::GpuTensor(input.clone()), Value::Num(33.0)],
            )
            .expect_err("strict mode must reject");
            assert_eq!(
                error.identifier(),
                Some("RunMat:compatibility:MovmedianGpuLargeWindowExtension")
            );
        }
        {
            let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
            let output = call(
                "movmedian",
                MovingOp::Median,
                vec![Value::GpuTensor(input.clone()), Value::Num(33.0)],
            )
            .expect("RunMat mode accepts large GPU window");
            let Value::GpuTensor(output) = output else {
                panic!("movmedian must return resident result");
            };
            output.release().unwrap();
        }
        input.release().unwrap();
    });
}

#[test]
fn huge_shrink_window_is_clamped_to_input_extent() {
    let result = call(
        "movsum",
        MovingOp::Sum,
        vec![tensor(vec![1., 2.], vec![1, 2]), Value::Num(1.0e12)],
    )
    .expect("movsum huge shrink");
    let out = expect_tensor(result);
    assert_eq!(out.materialize_f64(), vec![3.0, 3.0]);
}

#[test]
fn huge_fill_window_accounts_for_repeated_fill_without_expansion() {
    let result = call(
        "movmean",
        MovingOp::Mean,
        vec![
            tensor(vec![1., 2.], vec![1, 2]),
            Value::Num(1.0e12),
            Value::from("Endpoints"),
            Value::Num(0.0),
        ],
    )
    .expect("movmean huge fill");
    let out = expect_tensor(result);
    assert_eq!(out.materialize_f64(), vec![3.0e-12, 3.0e-12]);
}

#[test]
fn complex_movmin_movmax_and_movmedian_use_magnitude_ordering() {
    let input = Value::ComplexTensor(
        ComplexTensor::new(vec![(3., 0.), (1., 1.), (-2., 0.)], vec![1, 3]).unwrap(),
    );
    let min = call(
        "movmin",
        MovingOp::Min,
        vec![input.clone(), Value::Num(3.0)],
    )
    .expect("movmin");
    let max = call(
        "movmax",
        MovingOp::Max,
        vec![input.clone(), Value::Num(3.0)],
    )
    .expect("movmax");
    let median = call("movmedian", MovingOp::Median, vec![input, Value::Num(3.0)]).expect("median");

    let Value::ComplexTensor(min) = min else {
        panic!("expected complex movmin");
    };
    let Value::ComplexTensor(max) = max else {
        panic!("expected complex movmax");
    };
    let Value::ComplexTensor(median) = median else {
        panic!("expected complex movmedian");
    };
    assert_eq!(min.materialize_f64()[1], (1.0, 1.0));
    assert_eq!(max.materialize_f64()[1], (3.0, 0.0));
    assert_eq!(median.materialize_f64()[1], (-2.0, 0.0));
}

#[test]
fn rejects_oversized_window_without_overflowing() {
    let boundary = if usize::BITS == 64 {
        usize::MAX as f64
    } else {
        (usize::MAX as f64) + 1.0
    };
    let err = call(
        "movsum",
        MovingOp::Sum,
        vec![
            tensor(vec![1., 2.], vec![1, 2]),
            Value::Tensor(Tensor::new(vec![boundary, 1.0], vec![1, 2]).unwrap()),
        ],
    )
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:movsum:InvalidArgument"));
}

#[test]
fn dim_beyond_rank_behaves_like_trailing_singleton_dimension() {
    let result = call(
        "movsum",
        MovingOp::Sum,
        vec![
            tensor(vec![2., 3.], vec![1, 2]),
            Value::Num(3.0),
            Value::Num(4.0),
            Value::from("Endpoints"),
            Value::Num(10.0),
        ],
    )
    .expect("movsum trailing dim");
    let out = expect_tensor(result);
    assert_eq!(out.shape(), [1, 2, 1, 1]);
    assert_eq!(out.materialize_f64(), vec![22.0, 23.0]);
}

#[test]
fn omitnan_empty_windows_use_sum_and_product_identities() {
    let nan = tensor(vec![f64::NAN], vec![1, 1]);
    let sum = call(
        "movsum",
        MovingOp::Sum,
        vec![nan.clone(), Value::Num(1.0), Value::from("omitnan")],
    )
    .expect("movsum omitnan");
    let prod = call(
        "movprod",
        MovingOp::Prod,
        vec![nan, Value::Num(1.0), Value::from("omitnan")],
    )
    .expect("movprod omitnan");
    assert_eq!(expect_tensor(sum).materialize_f64(), vec![0.0]);
    assert_eq!(expect_tensor(prod).materialize_f64(), vec![1.0]);
}

#[test]
fn movmin_omits_nan_by_default_and_accepts_missing_alias() {
    let input = tensor(vec![f64::NAN, 2.0, 3.0], vec![1, 3]);
    let defaulted = call(
        "movmin",
        MovingOp::Min,
        vec![input.clone(), Value::Num(3.0)],
    )
    .expect("movmin");
    let explicit = call(
        "movmin",
        MovingOp::Min,
        vec![input, Value::Num(3.0), Value::from("includemissing")],
    )
    .expect("movmin");
    assert_eq!(
        expect_tensor(defaulted).materialize_f64(),
        vec![2.0, 2.0, 2.0]
    );
    assert!(expect_tensor(explicit).materialize_f64()[0].is_nan());
}
