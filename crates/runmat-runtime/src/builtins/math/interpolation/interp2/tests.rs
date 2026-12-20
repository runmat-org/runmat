use super::*;
use futures::executor::block_on;
use runmat_value::IntegerStorage;
use std::rc::Rc;

struct SplineManagedParallel(crate::context::host_effect::ManagedHostEffectLedger);

impl crate::context::RuntimeParallelService for SplineManagedParallel {
    fn supports(&self, _: crate::context::ParallelCapability) -> bool {
        false
    }
    fn placement_resources(&self) -> crate::context::RuntimeParallelResources {
        let snapshot = self.0.snapshot();
        crate::context::RuntimeParallelResources {
            memory_available_bytes: Some(snapshot.free_bytes()),
            epoch: snapshot.epoch,
            ..crate::context::RuntimeParallelResources::default()
        }
    }
    fn managed_host_effect_ledger(
        &self,
    ) -> Option<crate::context::host_effect::ManagedHostEffectLedger> {
        Some(self.0.clone())
    }
}

fn managed_runtime(
    ledger: crate::context::host_effect::ManagedHostEffectLedger,
) -> crate::context::RuntimeContext {
    crate::context::RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            crate::context::RuntimeServicePorts::default()
                .with_parallel(Rc::new(SplineManagedParallel(ledger))),
        )
}

fn row(values: &[f64]) -> Value {
    Value::Tensor(Tensor::new(values.to_vec(), vec![1, values.len()]).expect("tensor"))
}

fn integer_tensor(storage: IntegerStorage, shape: Vec<usize>) -> Value {
    let tensor = Tensor::new_integer(storage, shape).expect("integer tensor");
    Value::Tensor(tensor)
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn interp2_sample_grid_preserves_dense_rank_boundaries() {
    for (data, shape, dimensions) in [
        (vec![7.0], Vec::new(), (0, 0)),
        (vec![1.0, 2.0, 3.0, 4.0], vec![4], (1, 4)),
    ] {
        let z = Tensor::new(data, shape).unwrap();
        assert_eq!(interp2_matrix_dimensions(&z), dimensions);
        let error = block_on(interp2_builtin(vec![
            Value::Tensor(z),
            Value::Num(1.5),
            Value::Num(1.5),
        ]))
        .expect_err("Z needs two rows and two columns");
        assert_eq!(
            error.identifier(),
            INTERP2_ERROR_INVALID_ARGUMENT.identifier
        );
        assert!(error
            .message()
            .contains("at least two rows and two columns"));
    }
}

#[test]
fn interp2_implicit_axes_bilinear_scalar() {
    let z = Value::Tensor(Tensor::new(vec![1.0, 3.0, 2.0, 4.0], vec![2, 2]).expect("tensor"));
    let value =
        block_on(interp2_builtin(vec![z, Value::Num(1.5), Value::Num(1.5)])).expect("interp2");
    let Value::Num(result) = value else {
        panic!("expected scalar");
    };
    assert!((result - 2.5).abs() < 1e-12);
}

#[test]
fn interp2_vector_axes_nearest() {
    let z = Value::Tensor(Tensor::new(vec![1.0, 3.0, 2.0, 4.0], vec![2, 2]).expect("tensor"));
    let value = block_on(interp2_builtin(vec![
        row(&[10.0, 20.0]),
        row(&[100.0, 200.0]),
        z,
        Value::Num(18.0),
        Value::Num(120.0),
        Value::String("nearest".to_string().into()),
    ]))
    .expect("interp2");
    assert_eq!(value, Value::Num(2.0));
}

#[test]
fn interp2_spline_reproduces_independent_bivariate_quadratic() {
    let x = [0.0, 0.7, 2.0, 4.0];
    let y = [-1.0, 0.0, 1.5, 3.0];
    let polynomial = |x: f64, y: f64| x * x + 3.0 * x * y + 2.0 * y * y;
    let z: Vec<f64> = x
        .iter()
        .flat_map(|&col| y.iter().map(move |&row| polynomial(col, row)))
        .collect();
    let result = block_on(interp2_builtin(vec![
        row(&x),
        row(&y),
        Value::Tensor(Tensor::new(z.clone(), vec![4, 4]).unwrap()),
        Value::Num(1.2),
        Value::Num(0.4),
        Value::String("spline".into()),
    ]))
    .expect("tensor-product spline");
    let Value::Num(actual) = result else {
        panic!("double scalar expected")
    };
    assert!((actual - polynomial(1.2, 0.4)).abs() < 1e-9);
    let single = block_on(interp2_builtin(vec![
        row(&x),
        row(&y),
        Value::Tensor(
            Tensor::from_f32(
                z.into_iter().map(|value| value as f32).collect(),
                vec![4, 4],
            )
            .unwrap(),
        ),
        Value::Num(1.2),
        Value::Num(0.4),
        Value::String("spline".into()),
    ]))
    .expect("single spline");
    let Value::Tensor(single) = single else {
        panic!("single scalar must retain its tensor class")
    };
    assert_eq!(single.numeric_dtype(), NumericDType::F32);
    assert_eq!(single.shape(), &[1, 1]);
    assert!((single.materialize_f64()[0] - polynomial(1.2, 0.4)).abs() < 1e-5);
}

#[test]
fn interp2_spline_preserves_complex_single_and_query_meshgrid_shape() {
    let x = [0.0, 1.0, 2.0, 3.0];
    let y = [0.0, 1.0, 2.0, 3.0];
    let z: Vec<(f32, f32)> = x
        .iter()
        .flat_map(|&col| {
            y.iter()
                .map(move |&row| ((col + row) as f32, (2.0 * col - row) as f32))
        })
        .collect();
    let samples = ComplexTensor::from_f32(z, vec![4, 4]).unwrap();
    let result = block_on(interp2_builtin(vec![
        row(&x),
        row(&y),
        Value::ComplexTensor(samples),
        row(&[0.5, 1.5, 2.5]),
        Value::Tensor(Tensor::new(vec![0.25, 1.25], vec![2, 1]).unwrap()),
        Value::String("spline".into()),
    ]))
    .expect("complex single spline");
    let Value::ComplexTensor(output) = result else {
        panic!("complex output expected")
    };
    assert_eq!(output.shape(), &[2, 3]);
    assert_eq!(output.numeric_dtype(), NumericDType::F32);
    let values = output.materialize_f64();
    assert!((values[0].0 - 0.75).abs() < 1e-5);
    assert!((values[0].1 - 0.75).abs() < 1e-5);
    assert!((values[5].0 - 3.75).abs() < 1e-5);
    assert!((values[5].1 - 3.75).abs() < 1e-5);
}

#[test]
fn interp2_finite_spline_retains_only_the_exact_complex_output_claim() {
    let ledger =
        crate::context::host_effect::ManagedHostEffectLedger::new_with_epoch(1_000_000, 17);
    let runtime = managed_runtime(ledger.clone());
    let samples = ComplexTensor::from_f32(
        (0..16).map(|n| (n as f32, -(n as f32))).collect(),
        vec![4, 4],
    )
    .unwrap();
    let args = || {
        vec![
            Value::ComplexTensor(samples.clone()),
            row(&[1.25, 2.25, 3.25]),
            Value::Tensor(Tensor::new(vec![1.5, 2.5], vec![2, 1]).unwrap()),
            Value::String("spline".into()),
        ]
    };
    let output = block_on(interp2_builtin_registered(
        Some(runtime.clone()),
        crate::builtins::common::test_support::builtin_arguments(args()),
    ))
    .expect("managed complex spline");
    let Value::ComplexTensor(output) = output else {
        panic!("complex output expected")
    };
    assert_eq!(output.shape(), &[2, 3]);
    assert_eq!(output.numeric_dtype(), NumericDType::F32);
    let retained =
        crate::context::host_allocation::HostAllocationPlan::retained_complex_tensor_bytes(
            NumericDType::F32,
            &[2, 3],
        )
        .unwrap();
    assert_eq!(ledger.snapshot().live_reserved_bytes, retained);
    assert_eq!(ledger.snapshot().live_claimed_bytes, retained);
    drop(output);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);

    let narrow = crate::context::host_effect::ManagedHostEffectLedger::new_with_epoch(32, 18);
    let failure = block_on(interp2_builtin_registered(
        Some(managed_runtime(narrow.clone())),
        crate::builtins::common::test_support::builtin_arguments(args()),
    ))
    .expect_err("finite admission must precede spline materialization");
    assert_eq!(
        failure.identifier(),
        Some("RunMat:Interpolation:HostAllocation")
    );
    assert_eq!(narrow.snapshot().live_reserved_bytes, 0);

    let owner = runmat_accelerate_api::test_support::TestAllocationOwner::new();
    let resident = owner
        .allocate_zeroed(
            vec![4, 4],
            runmat_accelerate_api::NumericElementType::F32,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .unwrap();
    let failure = block_on(interp2_builtin_registered(
        Some(managed_runtime(narrow.clone())),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::GpuTensor(resident.handle),
            Value::Num(1.5),
            Value::Num(1.5),
            Value::String("spline".into()),
        ]),
    ))
    .expect_err("finite capacity must reject before provider download");
    assert_eq!(
        failure.identifier(),
        Some("RunMat:Interpolation:HostAllocation")
    );
    assert_eq!(narrow.snapshot().live_reserved_bytes, 0);
}

#[test]
fn interp2_rejects_nonrectilinear_full_meshgrid() {
    let x = Tensor::new(vec![0.0, 0.0, 1.0, 1.1], vec![2, 2]).unwrap();
    let y = Tensor::new(vec![0.0, 1.0, 0.0, 1.0], vec![2, 2]).unwrap();
    let z = Tensor::new(vec![0.0, 1.0, 1.0, 2.0], vec![2, 2]).unwrap();
    let error = block_on(interp2_builtin(vec![
        Value::Tensor(x),
        Value::Tensor(y),
        Value::Tensor(z),
        Value::Num(0.5),
        Value::Num(0.5),
        Value::String("spline".into()),
    ]))
    .expect_err("malformed meshgrid must not be sampled by first row only");
    assert!(error.message().contains("full meshgrid"));
}

#[test]
fn interp2_vector_axes_read_typed_integer_storage_exactly() {
    let args = || {
        vec![
            integer_tensor(IntegerStorage::I16(vec![10, 20]), vec![1, 2]),
            integer_tensor(IntegerStorage::I16(vec![100, 200]), vec![1, 2]),
            integer_tensor(IntegerStorage::I16(vec![1, 3, 2, 4]), vec![2, 2]),
            Value::Num(18.0),
            Value::Num(120.0),
            Value::String("nearest".to_string().into()),
        ]
    };
    let error =
        block_on(interp2_builtin(args())).expect_err("compatible mode rejects integer grids");
    assert_eq!(
        error.identifier(),
        INTERP2_INTEGER_SAMPLE_EXTENSION.error_identifier
    );
    let _guard = crate::compatibility::push_runmat_extensions_enabled(true);
    let value = block_on(interp2_builtin(args())).expect("RunMat interp2");

    assert_eq!(value, Value::Num(2.0));
}

#[test]
fn interp2_full_grid_axes_read_typed_integer_storage_exactly() {
    let _guard = crate::compatibility::push_runmat_extensions_enabled(true);
    let x_grid = integer_tensor(IntegerStorage::I16(vec![10, 10, 20, 20]), vec![2, 2]);
    let y_grid = integer_tensor(IntegerStorage::I16(vec![100, 200, 100, 200]), vec![2, 2]);
    let value = block_on(interp2_builtin(vec![
        x_grid,
        y_grid,
        integer_tensor(IntegerStorage::I16(vec![1, 3, 2, 4]), vec![2, 2]),
        Value::Num(18.0),
        Value::Num(120.0),
        Value::String("nearest".to_string().into()),
    ]))
    .expect("interp2");

    assert_eq!(value, Value::Num(2.0));
}

#[test]
fn interp2_integer_extrapolation_is_independently_gated() {
    let args = || {
        vec![
            Value::Tensor(Tensor::new(vec![1.0, 3.0, 2.0, 4.0], vec![2, 2]).expect("tensor")),
            Value::Num(0.0),
            Value::Num(0.0),
            Value::String("linear".to_string().into()),
            Value::Int(runmat_value::IntValue::I16(99)),
        ]
    };
    let error = block_on(interp2_builtin(args()))
        .expect_err("compatible mode rejects integer extrapolation");
    assert_eq!(
        error.identifier(),
        INTERP2_INTEGER_EXTRAPOLATION_EXTENSION.error_identifier
    );
    let _guard = crate::compatibility::push_runmat_extensions_enabled(true);
    assert_eq!(
        block_on(interp2_builtin(args())).expect("RunMat extrapolation"),
        Value::Num(99.0)
    );
}

#[test]
fn interp2_descriptor_signatures_cover_surface() {
    let labels: Vec<&str> = INTERP2_DESCRIPTOR
        .signatures
        .iter()
        .map(|signature| signature.label)
        .collect();
    assert!(labels.contains(&"Vq = interp2(Z, Xq, Yq)"));
    assert!(labels.contains(&"Vq = interp2(X, Y, Z, Xq, Yq)"));
    assert!(labels.contains(&"Vq = interp2(X, Y, Z, Xq, Yq, method, extrap)"));
}

#[test]
fn interp2_descriptor_errors_have_stable_codes() {
    let codes: Vec<&str> = INTERP2_DESCRIPTOR
        .errors
        .iter()
        .map(|error| error.code)
        .collect();
    assert!(codes.contains(&"RM.INTERP2.INVALID_ARGUMENT"));
    assert!(codes.contains(&"RM.INTERP2.INVALID_INPUT"));
    assert!(codes.contains(&"RM.INTERP2.INTERNAL"));
}

#[test]
fn interp2_too_few_args_uses_stable_identifier() {
    let err = block_on(interp2_builtin(vec![Value::Num(1.0), Value::Num(2.0)]))
        .expect_err("expected interp2 argument error");
    assert_eq!(err.identifier(), INTERP2_ERROR_INVALID_ARGUMENT.identifier);
}
