use super::*;
use futures::executor::block_on;
use runmat_builtins::builtin_catalog_entry_by_name;
use runmat_value::{CharArray, IntegerComplexStorage, IntegerStorage, SparseTensor};

fn real_matrix(data: Vec<f64>, rows: usize, cols: usize) -> Value {
    Value::Tensor(Tensor::new_2d(data, rows, cols).unwrap())
}

#[test]
fn eigs_rejects_typed_complex_integer_inputs() {
    let tensor = ComplexTensor::new_integer(
        IntegerComplexStorage::new(
            IntegerStorage::U64(vec![u64::MAX]),
            IntegerStorage::U64(vec![1]),
        )
        .expect("storage"),
        vec![1, 1],
    )
    .expect("tensor");
    let err = block_on(eigs_builtin(
        Value::ComplexTensor(tensor),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect_err("typed complex integer input must reject");
    assert!(err.message().contains("complex numbers with integer types"));
}

#[test]
fn eigs_sigma_parser_reads_typed_integer_complex_scalar_without_mirror() {
    let storage =
        IntegerComplexStorage::new(IntegerStorage::I16(vec![3]), IntegerStorage::I16(vec![-2]))
            .expect("storage");
    let tensor = ComplexTensor::new_integer(storage, vec![1, 1]).expect("tensor");

    match parse_sigma(&Value::ComplexTensor(tensor)).expect("sigma") {
        Some(Sigma::Near(value)) => assert_eq!(value, Complex64::new(3.0, -2.0)),
        _ => panic!("expected near sigma"),
    }
}

fn tensor(value: Value) -> Tensor {
    match value {
        Value::Tensor(tensor) => tensor,
        other => panic!("expected tensor, got {other:?}"),
    }
}

fn outputs(value: Value) -> Vec<Value> {
    match value {
        Value::OutputList(values) => values
            .try_into_owned()
            .expect("unique output list")
            .try_into_unbounded_vec()
            .expect("unbounded output list"),
        other => panic!("expected output list, got {other:?}"),
    }
}

#[test]
fn eigs_selected_real_columns_preserve_native_single_storage() {
    let matrix = Value::Tensor(
        Tensor::from_f32(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).expect("single vectors"),
    );
    let selected = tensor(
        block_on(dense::publish_columns(
            None,
            NumericDType::F32,
            2,
            1,
            |row, _| eig::host::element(&matrix, row + 2),
        ))
        .expect("selected column"),
    );
    assert_eq!(selected.numeric_dtype(), runmat_value::NumericDType::F32);
    assert_eq!(selected.shape(), [2, 1]);
    assert_eq!(selected.materialize_f64(), vec![3.0, 4.0]);
}

fn call(a: Value, rest: Vec<Value>) -> BuiltinResult<Value> {
    let rest = crate::call::BuiltinArguments::from_borrowed(&rest, None)?;
    block_on(eigs_builtin(a, rest))
}

#[test]
fn eigs_nonfloating_coefficients_follow_compatibility_mode() {
    let integer_matrix = || {
        Value::Tensor(
            Tensor::new_integer(IntegerStorage::I16(vec![1, 0, 0, 8]), vec![2, 2])
                .expect("integer coefficient matrix"),
        )
    };
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = call(integer_matrix(), Vec::new()).expect_err("MATLAB mode rejects integer A");
        assert_eq!(
            error.identifier(),
            Some("RunMat:compatibility:EigsNonfloatingMatrixExtension")
        );

        let a = real_matrix(vec![1.0, 0.0, 0.0, 8.0], 2, 2);
        let error =
            call(a, vec![integer_matrix()]).expect_err("MATLAB mode rejects integer generalized B");
        assert_eq!(
            error.identifier(),
            Some("RunMat:compatibility:EigsNonfloatingMatrixExtension")
        );

        let a = real_matrix(vec![1.0, 0.0, 0.0, 8.0], 2, 2);
        let k = Value::Int(IntValue::I16(1));
        assert!(call(a, vec![k]).is_ok(), "integer k is not a coefficient");
    }
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
        assert!(call(integer_matrix(), Vec::new()).is_ok());
    }

    let handle = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            vec![2, 2],
            runmat_accelerate_api::NumericElementType::I16,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .unwrap()
        .handle;
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = call(Value::GpuTensor(handle.clone()), Vec::new())
            .expect_err("MATLAB mode rejects resident integer A before gather");
        assert_eq!(
            error.identifier(),
            Some("RunMat:compatibility:EigsGpuInputExtension")
        );
    }
}

#[test]
fn eigs_integer_controls_have_role_specific_strict_mode_errors() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let a = real_matrix(vec![1.0, 0.0, 0.0, 8.0], 2, 2);
    let sigma =
        Value::Tensor(Tensor::new_integer(IntegerStorage::I16(vec![7]), vec![1, 1]).unwrap());
    let error =
        call(a.clone(), vec![Value::Num(1.0), sigma]).expect_err("typed-integer sigma must gate");
    assert_eq!(
        error.identifier(),
        EIGS_INTEGER_SIGMA_EXTENSION.error_identifier
    );

    let mut options = runmat_value::UnboundedStructValueBuilder::new();
    options.insert(
        "StartVector",
        Value::Tensor(Tensor::new_integer(IntegerStorage::U16(vec![1, 2]), vec![2, 1]).unwrap()),
    );
    let error = call(a, vec![Value::Num(1.0), Value::Struct(options.finish())])
        .expect_err("typed-integer StartVector must gate");
    assert_eq!(
        error.identifier(),
        EIGS_INTEGER_START_VECTOR_EXTENSION.error_identifier
    );
}

#[test]
fn eigs_nested_resident_start_vector_gates_before_recursive_gather() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let a = real_matrix(vec![1.0, 0.0, 0.0, 8.0], 2, 2);
    let mut options = runmat_value::UnboundedStructValueBuilder::new();
    options.insert(
        "StartVector",
        Value::GpuTensor(
            runmat_accelerate_api::test_support::TestAllocationOwner::new()
                .allocate_zeroed(
                    vec![2, 1],
                    runmat_accelerate_api::NumericElementType::F64,
                    runmat_accelerate_api::GpuTensorStorage::Real,
                )
                .unwrap()
                .handle,
        ),
    );
    let error = call(a, vec![Value::Num(1.0), Value::Struct(options.finish())])
        .expect_err("nested resident StartVector must gate before gather");
    assert_eq!(
        error.identifier(),
        EIGS_GPU_INPUT_EXTENSION.error_identifier
    );
}

#[test]
fn eigs_admits_all_integer_coefficient_classes_and_rejects_wide_boundaries() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let storages = [
        IntegerStorage::I8(vec![2]),
        IntegerStorage::I16(vec![2]),
        IntegerStorage::I32(vec![2]),
        IntegerStorage::I64(vec![2]),
        IntegerStorage::U8(vec![2]),
        IntegerStorage::U16(vec![2]),
        IntegerStorage::U32(vec![2]),
        IntegerStorage::U64(vec![2]),
    ];
    for storage in storages {
        let a = Value::Tensor(Tensor::new_integer(storage, vec![1, 1]).unwrap());
        assert!(call(a, Vec::new()).is_ok());
    }

    let wide = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![(1_u64 << 53) + 1]), vec![1, 1]).unwrap(),
    );
    let error = call(wide, Vec::new()).expect_err("wide coefficient must reject");
    assert!(error.message().contains("exactly representable as double"));

    let a = real_matrix(vec![1.0, 0.0, 0.0, 8.0], 2, 2);
    let wide_sigma = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![(1_u64 << 53) + 1]), vec![1, 1]).unwrap(),
    );
    let error = call(a, vec![Value::Num(1.0), wide_sigma]).expect_err("wide sigma must reject");
    assert!(error.message().contains("exactly representable as double"));
}

#[test]
fn eigs_preserves_single_outputs_and_registers_integer_policy() {
    let a = Value::Tensor(Tensor::from_f32(vec![1.0, 0.0, 0.0, 8.0], vec![2, 2]).unwrap());
    let output = tensor(call(a, vec![Value::Num(1.0)]).unwrap());
    assert_eq!(output.numeric_dtype(), NumericDType::F32);

    let builtin = builtin_catalog_entry_by_name(NAME).expect("registered eigs catalog entry");
    assert_eq!(builtin.extensions, &EIGS_EXTENSIONS);
    assert_eq!(builtin.integer_capabilities.len(), 4);

    use crate::context::{
        host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeContext,
        RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
    };
    struct Managed(ManagedHostEffectLedger);
    impl RuntimeParallelService for Managed {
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
    for single in [false, true] {
        for n in [1, 2] {
            for limit in [0, 1 << 20] {
                let ledger = ManagedHostEffectLedger::new(limit);
                let runtime = RuntimeContext::new(std::rc::Rc::new(
                    crate::execution::RuntimeExecutionService::new(),
                ))
                .with_service_ports(
                    RuntimeServicePorts::default()
                        .with_parallel(std::rc::Rc::new(Managed(ledger.clone()))),
                );
                let input = if single {
                    Value::Tensor(
                        Tensor::from_f32(
                            if n == 1 {
                                vec![8.]
                            } else {
                                vec![1., 0., 0., 8.]
                            },
                            vec![n, n],
                        )
                        .unwrap(),
                    )
                } else {
                    Value::Tensor(
                        Tensor::new(
                            if n == 1 {
                                vec![8.]
                            } else {
                                vec![1., 0., 0., 8.]
                            },
                            vec![n, n],
                        )
                        .unwrap(),
                    )
                };
                let result = block_on(eigs_builtin_context(
                    Some(runtime),
                    input,
                    crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(1.)]),
                ));
                if limit == 0 {
                    let error = result.expect_err("zero budget must deny before dense work");
                    let mut source: &(dyn std::error::Error + 'static) = &error;
                    while !source.is::<crate::context::host_allocation::HostAllocationError>() {
                        source = source.source().expect("original admission cause");
                    }
                } else {
                    let output = result.expect("funded full EVD");
                    let Value::Tensor(value) = &output else {
                        panic!("eigs subset retains matrix storage")
                    };
                    assert_eq!(
                        value.numeric_dtype(),
                        if single {
                            NumericDType::F32
                        } else {
                            NumericDType::F64
                        }
                    );
                    assert_eq!(value.shape(), [1, 1]);
                    assert!(
                        (value.numeric_value_at(0).unwrap().materialize_f64() - 8.).abs() < 1e-5
                    );
                    assert!(ledger.snapshot().live_claimed_bytes > 0);
                    drop(output);
                }
                assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
                assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
            }
        }
    }
}

#[test]
fn eigs_defaults_to_largest_magnitude_six_clamped() {
    let a = real_matrix(vec![1.0, 0.0, 0.0, 4.0], 2, 2);
    let out = tensor(call(a, Vec::new()).unwrap());
    assert_eq!(out.shape(), [2, 1]);
    assert_eq!(out.materialize_f64(), vec![4.0, 1.0]);
}

#[test]
fn eigs_selects_smallestabs_from_sparse_input() {
    let sparse =
        SparseTensor::new(3, 3, vec![0, 1, 2, 3], vec![0, 1, 2], vec![10.0, 2.0, -4.0]).unwrap();
    let out = tensor(
        call(
            Value::SparseTensor(sparse),
            vec![
                Value::Num(2.0),
                Value::CharArray(CharArray::new_row("smallestabs")),
            ],
        )
        .unwrap(),
    );
    for (actual, expected) in out.materialize_f64().iter().zip([2.0, -4.0]) {
        assert!((actual - expected).abs() < 1e-10);
    }
}

#[test]
fn eigs_supports_two_and_three_output_forms() {
    let guard = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
    let a = real_matrix(vec![2.0, 0.0, 0.0, 5.0], 2, 2);
    let out = outputs(call(a, vec![Value::Num(1.0)]).unwrap());
    drop(guard);
    assert_eq!(out.len(), 3);
    assert_eq!(tensor(out[0].clone()).shape(), [2, 1]);
    let d = tensor(out[1].clone());
    assert_eq!(d.shape(), [1, 1]);
    assert_eq!(d.materialize_f64(), vec![5.0]);
    assert_eq!(out[2], Value::Num(0.0));
}

#[test]
fn eigs_numeric_sigma_selects_nearest() {
    let a = real_matrix(vec![1.0, 0.0, 0.0, 8.0], 2, 2);
    let out = tensor(call(a, vec![Value::Num(1.0), Value::Num(7.25)]).unwrap());
    assert_eq!(out.materialize_f64(), vec![8.0]);
}

#[test]
fn eigs_reads_integer_tensor_k_and_sigma_storage() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let a = real_matrix(vec![1.0, 0.0, 0.0, 8.0], 2, 2);
    let k = Tensor::new_integer(IntegerStorage::U64(vec![1]), vec![1, 1]).unwrap();
    let sigma = Tensor::new_integer(IntegerStorage::I16(vec![7]), vec![1, 1]).unwrap();
    let out = tensor(call(a, vec![Value::Tensor(k), Value::Tensor(sigma)]).unwrap());
    assert_eq!(out.materialize_f64(), vec![8.0]);
}

#[test]
fn eigs_reads_integer_tensor_vector_options_exactly() {
    let permutation = Tensor::new_integer(IntegerStorage::U16(vec![2, 1, 3]), vec![1, 3]).unwrap();
    assert_eq!(
        parse_permutation(&Value::Tensor(permutation), 3)
            .unwrap()
            .as_ref(),
        &[2, 1, 3]
    );

    let initial = Tensor::new_integer(IntegerStorage::I16(vec![3, 2, 1]), vec![3, 1]).unwrap();
    assert_eq!(
        numeric_vector_len(&Value::Tensor(initial.clone()), "StartVector").unwrap(),
        3
    );
    block_on(parse_named_option(
        None,
        "StartVector",
        &Value::Tensor(initial),
        3,
        1,
        &mut ParsedOptions::default(),
    ))
    .expect("actual dense start-vector admission");
    let wide = Value::Tensor(
        Tensor::new_integer(
            IntegerStorage::U64(vec![1, (1u64 << 53) + 1, 3]),
            vec![3, 1],
        )
        .unwrap(),
    );
    let error = block_on(parse_named_option(
        None,
        "StartVector",
        &wide,
        3,
        1,
        &mut ParsedOptions::default(),
    ))
    .expect_err("actual role rejects wide native integers");
    assert!(error.message().contains("exactly representable as double"));

    let fail = Tensor::new_integer(IntegerStorage::U8(vec![1]), vec![1, 1]).unwrap();
    assert!(parse_bool(&Value::Tensor(fail), "Fail").unwrap());
}

#[test]
fn eigs_generalized_reuses_eig_path() {
    let a = real_matrix(vec![2.0, 0.0, 0.0, 9.0], 2, 2);
    let b = real_matrix(vec![1.0, 0.0, 0.0, 3.0], 2, 2);
    let out = tensor(
        call(
            a,
            vec![
                b,
                Value::Num(1.0),
                Value::CharArray(CharArray::new_row("smallestreal")),
            ],
        )
        .unwrap(),
    );
    assert_eq!(out.materialize_f64(), vec![2.0]);
}

#[test]
fn eigs_validates_options_without_affecting_exact_fallback() {
    let mut opts = runmat_value::UnboundedStructValueBuilder::new();
    opts.insert("tol", Value::Num(1e-9));
    let maxit = Tensor::new_integer(IntegerStorage::U16(vec![100]), vec![1, 1]).unwrap();
    opts.insert("maxit", Value::Tensor(maxit));
    let p = Tensor::new_integer(IntegerStorage::U16(vec![4]), vec![1, 1]).unwrap();
    opts.insert("p", Value::Tensor(p));
    opts.insert(
        "v0",
        Value::Tensor(Tensor::new(vec![1.0, 0.0], vec![2, 1]).unwrap()),
    );
    opts.insert("fail", Value::CharArray(CharArray::new_row("keep")));
    let disp = Tensor::new_integer(IntegerStorage::U8(vec![0]), vec![1, 1]).unwrap();
    opts.insert("disp", Value::Tensor(disp));
    let a = real_matrix(vec![1.0, 0.0, 0.0, 3.0], 2, 2);
    let out = tensor(
        call(
            a,
            vec![
                Value::Num(1.0),
                Value::String("lm".into()),
                Value::Struct(opts.finish()),
            ],
        )
        .unwrap(),
    );
    assert_eq!(out.materialize_f64(), vec![3.0]);
}

#[test]
fn eigs_validates_generalized_option_sigma_constraints() {
    let a = real_matrix(vec![2.0, 0.0, 0.0, 9.0], 2, 2);
    let b = real_matrix(vec![1.0, 0.0, 0.0, 3.0], 2, 2);
    let mut chol_opts = runmat_value::UnboundedStructValueBuilder::new();
    chol_opts.insert("IsCholesky", Value::Bool(true));
    assert!(call(
        a.clone(),
        vec![
            b.clone(),
            Value::Num(1.0),
            Value::Num(2.0),
            Value::Struct(chol_opts.finish())
        ],
    )
    .is_err());

    let mut spd_opts = runmat_value::UnboundedStructValueBuilder::new();
    spd_opts.insert("IsSymmetricDefinite", Value::Bool(true));
    assert!(call(
        a,
        vec![
            b,
            Value::Num(1.0),
            Value::CharArray(CharArray::new_row("largestabs")),
            Value::Struct(spd_opts.finish()),
        ],
    )
    .is_err());
}

#[test]
fn eigs_rejects_too_small_subspace_dimension() {
    let a = real_matrix(vec![1.0, 0.0, 0.0, 3.0], 2, 2);
    let mut opts = runmat_value::UnboundedStructValueBuilder::new();
    opts.insert("p", Value::Num(2.0));
    assert!(call(
        a,
        vec![
            Value::Num(1.0),
            Value::String("lm".into()),
            Value::Struct(opts.finish())
        ]
    )
    .is_err());
}

#[test]
fn eigs_positive_integer_options_read_typed_storage_and_reject_float_boundary() {
    let wide = if usize::BITS == 64 {
        9_007_199_254_740_993
    } else {
        u32::MAX as u64
    };
    let typed =
        Tensor::new_integer(IntegerStorage::U64(vec![wide]), vec![1, 1]).expect("typed option");

    assert_eq!(
        positive_integer_option(&Value::Tensor(typed), "MaxIterations").expect("typed option"),
        wide as usize
    );

    let boundary = if usize::BITS == 64 {
        usize::MAX as f64
    } else {
        (usize::MAX as f64) + 1.0
    };
    assert!(positive_integer_option(&Value::Num(boundary), "MaxIterations").is_err());
    assert!(parse_k(&Value::Num(usize::MAX as f64 + 1.0)).is_err());
}

#[test]
fn eigs_accepts_cholesky_factor_for_generalized_b() {
    let a = real_matrix(vec![2.0, 0.0, 0.0, 9.0], 2, 2);
    let r = real_matrix(vec![1.0, 0.0, 0.0, 2.0], 2, 2);
    let mut opts = runmat_value::UnboundedStructValueBuilder::new();
    opts.insert("IsCholesky", Value::Bool(true));
    let out = tensor(
        call(
            a,
            vec![
                r,
                Value::Num(1.0),
                Value::CharArray(CharArray::new_row("smallestreal")),
                Value::Struct(opts.finish()),
            ],
        )
        .unwrap(),
    );
    assert_eq!(out.materialize_f64(), vec![2.0]);
}

#[test]
fn eigs_cholesky_factor_reads_typed_integer_storage_exactly() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let a = real_matrix(vec![2.0, 0.0, 0.0, 9.0], 2, 2);
    let r = Tensor::new_integer(IntegerStorage::U16(vec![1, 0, 0, 2]), vec![2, 2]).unwrap();
    let mut opts = runmat_value::UnboundedStructValueBuilder::new();
    opts.insert("IsCholesky", Value::Bool(true));

    let out = tensor(
        call(
            a,
            vec![
                Value::Tensor(r),
                Value::Num(1.0),
                Value::CharArray(CharArray::new_row("smallestreal")),
                Value::Struct(opts.finish()),
            ],
        )
        .unwrap(),
    );

    assert_eq!(out.materialize_f64(), vec![2.0]);
}

#[test]
fn eigs_start_vector_length_reads_typed_integer_storage_exactly() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let a = real_matrix(vec![1.0, 0.0, 0.0, 3.0], 2, 2);
    let start = Tensor::new_integer(IntegerStorage::U16(vec![1, 2]), vec![2, 1]).unwrap();
    let mut opts = runmat_value::UnboundedStructValueBuilder::new();
    opts.insert("StartVector", Value::Tensor(start));

    let out = tensor(call(a, vec![Value::Num(1.0), Value::Struct(opts.finish())]).unwrap());

    assert_eq!(out.shape(), [1, 1]);
    assert_eq!(out.materialize_f64(), vec![3.0]);
}

#[test]
fn eigs_rejects_bad_k_sigma_and_function_handle() {
    let a = real_matrix(vec![1.0, 0.0, 0.0, 3.0], 2, 2);
    assert!(call(a.clone(), vec![Value::Num(0.0)]).is_err());
    assert!(call(
        a.clone(),
        vec![Value::Num(1.0), Value::CharArray(CharArray::new_row("bad"))],
    )
    .is_err());
    assert!(call(Value::FunctionHandle("afun".into()), vec![Value::Num(2.0)]).is_err());
}
