use super::*;
use futures::executor::block_on;
use runmat_builtins::{LQR_DESCRIPTOR, LQR_ERROR_INVALID_DIMENSIONS, LQR_ERROR_UNSUPPORTED_INPUT};
use runmat_value::{IntValue, IntegerStorage};
use std::rc::Rc;

use crate::context::host_effect::ManagedHostEffectLedger;
use crate::context::{
    ParallelCapability, RuntimeContext, RuntimeParallelResources, RuntimeParallelService,
    RuntimeServicePorts,
};

struct LqrManagedParallel(ManagedHostEffectLedger);

impl RuntimeParallelService for LqrManagedParallel {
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

fn tensor(data: Vec<f64>, rows: usize, cols: usize) -> Value {
    Value::Tensor(Tensor::new(data, vec![rows, cols]).expect("tensor"))
}

fn integer_tensor(storage: IntegerStorage, rows: usize, cols: usize) -> Value {
    let tensor = Tensor::new_integer(storage, vec![rows, cols]).expect("integer tensor");
    Value::Tensor(tensor)
}

fn output_list(value: Value) -> Vec<Value> {
    match value {
        Value::OutputList(values) => {
            crate::sequence::into_unbounded_output_values(values).expect("ordinary LQR outputs")
        }
        other => panic!("expected output list, got {other:?}"),
    }
}

fn matrix_from_value(value: &Value) -> DMatrix<f64> {
    match value {
        Value::Tensor(tensor) => {
            let (rows, cols) = state_matrix_dimensions(tensor);
            DMatrix::from_column_slice(rows, cols, &tensor.materialize_f64())
        }
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn lqr_double_integrator_matches_known_solution() {
    let _guard = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
    let result = block_on(lqr_builtin(
        None,
        tensor(vec![0.0, 0.0, 1.0, 0.0], 2, 2),
        crate::builtins::common::test_support::builtin_arguments(vec![
            tensor(vec![0.0, 1.0], 2, 1),
            tensor(vec![1.0, 0.0, 0.0, 1.0], 2, 2),
            Value::Num(1.0),
        ]),
    ))
    .expect("lqr");
    let outputs = output_list(result);
    let k = matrix_from_value(&outputs[0]);
    let s = matrix_from_value(&outputs[1]);

    assert!((k[(0, 0)] - 1.0).abs() < 1.0e-8);
    assert!((k[(0, 1)] - 3.0_f64.sqrt()).abs() < 1.0e-8);
    assert!((s[(0, 0)] - 3.0_f64.sqrt()).abs() < 1.0e-8);
    assert!((s[(0, 1)] - 1.0).abs() < 1.0e-8);
    assert!((s[(1, 1)] - 3.0_f64.sqrt()).abs() < 1.0e-8);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn pendulum_lqr_runs_through_ordinary_and_managed_riccati_workers() {
    let p = 0.0132;
    let a = vec![
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        -0.0024 / p,
        0.0,
        -0.006 / p,
        0.0,
        0.035316 / p,
        0.0,
        0.41202 / p,
        0.0,
        0.0,
        1.0,
        0.0,
    ];
    let b = vec![0.0, 0.024 / p, 0.0, 0.06 / p];
    let q = vec![
        5000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let run = |runtime| {
        block_on(lqr_builtin(
            runtime,
            tensor(a.clone(), 4, 4),
            crate::builtins::common::test_support::builtin_arguments(vec![
                tensor(b.clone(), 4, 1),
                tensor(q.clone(), 4, 4),
                Value::Num(1.0),
            ]),
        ))
        .expect("pendulum LQR gain")
    };
    let ordinary = matrix_from_value(&run(None));
    let ledger = ManagedHostEffectLedger::new(16 * 1024 * 1024);
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default()
                .with_parallel(Rc::new(LqrManagedParallel(ledger.clone()))),
        );
    let managed = matrix_from_value(&run(Some(runtime)));
    for (index, expected) in [-70.711, -37.82, 105.56, 20.919].into_iter().enumerate() {
        assert!((ordinary[(0, index)] - expected).abs() < 0.02);
        assert!((managed[(0, index)] - ordinary[(0, index)]).abs() < 1.0e-7);
    }
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn lqr_preserves_rank_one_dense_matrix_projection() {
    let error = block_on(lqr_builtin(
        None,
        Value::Tensor(Tensor::new(vec![0.0, 1.0], vec![2]).unwrap()),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(1.0),
            Value::Num(1.0),
            Value::Num(1.0),
        ]),
    ))
    .expect_err("rank-one A is a one-by-two matrix");
    assert!(error.message().contains("A must be square, got 1x2"));
}

#[test]
fn lqr_accepts_typed_integer_matrices_at_double_boundary() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let _guard = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let result = block_on(lqr_builtin(
        None,
        integer_tensor(IntegerStorage::I16(vec![0, 0, 1, 0]), 2, 2),
        crate::builtins::common::test_support::builtin_arguments(vec![
            integer_tensor(IntegerStorage::I16(vec![0, 1]), 2, 1),
            integer_tensor(IntegerStorage::U16(vec![1, 0, 0, 1]), 2, 2),
            integer_tensor(IntegerStorage::U8(vec![1]), 1, 1),
        ]),
    ))
    .expect("lqr");
    let outputs = output_list(result);
    let k = matrix_from_value(&outputs[0]);
    let s = matrix_from_value(&outputs[1]);
    assert_eq!(k.nrows(), 1);
    assert_eq!(k.ncols(), 2);
    assert!(k.iter().all(|value| value.is_finite()));
    assert!(s.iter().all(|value| value.is_finite()));
}

#[test]
fn strict_mode_rejects_integer_matrix_before_provider_access() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(false);
    let host_error = block_on(lqr_builtin(
        None,
        integer_tensor(IntegerStorage::I16(vec![-1]), 1, 1),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(1.0),
            Value::Num(1.0),
            Value::Num(1.0),
        ]),
    ))
    .expect_err("strict host integer extension gate");
    assert_eq!(
        host_error.identifier(),
        LQR_INTEGER_MATRIX_EXTENSION.error_identifier
    );
    let allocation = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            vec![1, 1],
            runmat_accelerate_api::NumericElementType::U64,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .expect("allocate integer handle");
    let error = block_on(lqr_builtin(
        None,
        Value::GpuTensor(allocation.handle.clone()),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(1.0),
            Value::Num(1.0),
            Value::Num(1.0),
        ]),
    ))
    .expect_err("strict integer extension gate");
    assert_eq!(
        error.identifier(),
        LQR_INTEGER_MATRIX_EXTENSION.error_identifier
    );
    assert_eq!(allocation.probe.retirements(), 0);
    allocation.handle.release().expect("release handle");
    assert_eq!(allocation.probe.retirements(), 1);
}

#[test]
fn invalid_arity_precedes_integer_extension_admission() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(false);
    let error = block_on(lqr_builtin(
        None,
        Value::Int(IntValue::I16(1)),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .expect_err("invalid call shape");
    assert_eq!(error.identifier(), LQR_ERROR_INVALID_ARGUMENT.identifier);
}

#[test]
fn zero_output_request_still_validates_the_riccati_problem() {
    let _outputs = crate::output_count::push_output_count(Some(0)).expect("output-count scope");
    let error = block_on(lqr_builtin(
        None,
        Value::Num(-1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(1.0),
            Value::Num(-1.0),
            Value::Num(1.0),
        ]),
    ))
    .expect_err("negative Q must not succeed when no output is requested");
    assert_eq!(error.identifier(), LQR_ERROR_INVALID_DIMENSIONS.identifier);
}

#[test]
fn all_integer_scalar_classes_enter_double_solver_in_runmat_mode() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    for gain in [
        IntValue::I8(1),
        IntValue::I16(1),
        IntValue::I32(1),
        IntValue::I64(1),
        IntValue::U8(1),
        IntValue::U16(1),
        IntValue::U32(1),
        IntValue::U64(1),
    ] {
        let result = block_on(lqr_builtin(
            None,
            Value::Num(-1.0),
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Num(1.0),
                Value::Num(1.0),
                Value::Int(gain),
            ]),
        ))
        .expect("integer R accepted");
        let gain_matrix = matrix_from_value(&result);
        assert_eq!(gain_matrix.shape(), (1, 1));
        assert!(gain_matrix[(0, 0)].is_finite());
    }
}

#[test]
fn resident_float_matrices_gather_for_host_solver() {
    let a = Tensor::new(vec![0.0, 0.0, 1.0, 0.0], vec![2, 2]).unwrap();
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let resident =
            crate::builtins::common::gpu_helpers::upload_tensor(provider, &a).expect("upload A");
        provider.reset_telemetry();
        let result = block_on(lqr_builtin(
            None,
            Value::GpuTensor(resident),
            crate::builtins::common::test_support::builtin_arguments(vec![
                tensor(vec![0.0, 1.0], 2, 1),
                tensor(vec![1.0, 0.0, 0.0, 1.0], 2, 2),
                Value::Num(1.0),
            ]),
        ))
        .expect("resident LQR");
        assert_eq!(matrix_from_value(&result).shape(), (1, 2));
        assert!(provider.telemetry_snapshot().download_bytes > 0);
    });
}

#[test]
fn state_space_required_properties_preflight_before_resident_gather() {
    let a = Tensor::new(vec![0.0, 0.0, 1.0, 0.0], vec![2, 2]).unwrap();
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let resident =
            crate::builtins::common::gpu_helpers::upload_tensor(provider, &a).expect("upload A");
        let mut model = ObjectInstance::new(SS_CLASS.to_string());
        model.replace_property_unbounded("Ts".into(), Value::Num(0.0));
        model.replace_property_unbounded("A".into(), Value::GpuTensor(resident.clone()));
        model.replace_property_unbounded("B".into(), tensor(vec![0.0, 1.0], 2, 1));
        provider.reset_telemetry();
        let result = block_on(lqr_builtin(
            None,
            Value::Object(model.clone()),
            crate::builtins::common::test_support::builtin_arguments(vec![
                tensor(vec![1.0, 0.0, 0.0, 1.0], 2, 2),
                Value::Num(1.0),
            ]),
        ))
        .expect("resident ss LQR");
        assert_eq!(matrix_from_value(&result).shape(), (1, 2));
        assert!(provider.telemetry_snapshot().download_bytes > 0);

        crate::builtins::common::test_support::remove_object_property_unbounded(&mut model, "B");
        provider.reset_telemetry();
        let error = block_on(lqr_builtin(
            None,
            Value::Object(model),
            crate::builtins::common::test_support::builtin_arguments(vec![
                tensor(vec![1.0, 0.0, 0.0, 1.0], 2, 2),
                Value::Num(1.0),
            ]),
        ))
        .expect_err("missing B");
        assert_eq!(error.identifier(), LQR_ERROR_INVALID_MODEL.identifier);
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}

#[test]
fn invalid_host_weight_precedes_resident_state_matrix_download() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let a = Tensor::new(vec![0.0, 0.0, 1.0, 0.0], vec![2, 2]).unwrap();
        let resident = crate::builtins::common::gpu_helpers::upload_tensor(provider, &a).unwrap();
        provider.reset_telemetry();
        let error = block_on(lqr_builtin(
            None,
            Value::GpuTensor(resident),
            crate::builtins::common::test_support::builtin_arguments(vec![
                tensor(vec![0.0, 1.0], 2, 1),
                Value::String("bad".into()),
                Value::Num(1.0),
            ]),
        ))
        .expect_err("invalid Q");
        assert_eq!(error.identifier(), LQR_ERROR_UNSUPPORTED_INPUT.identifier);
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}

#[test]
fn lqr_cross_weight_changes_gain_and_satisfies_care() {
    let _guard = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let result = block_on(lqr_builtin(
        None,
        tensor(vec![0.0, 0.0, 1.0, 0.0], 2, 2),
        crate::builtins::common::test_support::builtin_arguments(vec![
            tensor(vec![0.0, 1.0], 2, 1),
            tensor(vec![2.0, 0.0, 0.0, 3.0], 2, 2),
            Value::Num(2.0),
            tensor(vec![0.25, 0.0], 2, 1),
        ]),
    ))
    .expect("lqr with N");
    let outputs = output_list(result);
    let k = matrix_from_value(&outputs[0]);
    let s = matrix_from_value(&outputs[1]);
    assert!(k[(0, 0)].is_finite());
    assert!(k[(0, 1)].is_finite());

    let a = DMatrix::from_column_slice(2, 2, &[0.0, 0.0, 1.0, 0.0]);
    let b = DMatrix::from_column_slice(2, 1, &[0.0, 1.0]);
    let q = DMatrix::from_column_slice(2, 2, &[2.0, 0.0, 0.0, 3.0]);
    let r_inv = DMatrix::from_element(1, 1, 0.5);
    let n = DMatrix::from_column_slice(2, 1, &[0.25, 0.0]);
    let residual = a.transpose() * &s + &s * &a
        - (&s * &b + &n) * r_inv * (b.transpose() * &s + n.transpose())
        + q;
    assert!(max_abs_matrix(&residual) < 1.0e-7);
}

#[test]
fn lqr_accepts_continuous_state_space_object() {
    let sys = block_on(crate::builtins::control::ss::ss_builtin(
        None,
        tensor(vec![0.0, 0.0, 1.0, 0.0], 2, 2),
        tensor(vec![0.0, 1.0], 2, 1),
        tensor(vec![1.0, 0.0], 1, 2),
        Value::Num(0.0),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect("ss");
    let k = block_on(lqr_builtin(
        None,
        sys,
        crate::builtins::common::test_support::builtin_arguments(vec![
            tensor(vec![1.0, 0.0, 0.0, 1.0], 2, 2),
            Value::Num(1.0),
        ]),
    ))
    .expect("lqr(sys)");
    let k = matrix_from_value(&k);
    assert_eq!(k.nrows(), 1);
    assert_eq!(k.ncols(), 2);
}

#[test]
fn lqr_accepts_discrete_state_space_object() {
    let sys = block_on(crate::builtins::control::ss::ss_builtin(
        None,
        tensor(vec![1.0, 0.0, 0.1, 1.0], 2, 2),
        tensor(vec![0.005, 0.1], 2, 1),
        tensor(vec![1.0, 0.0], 1, 2),
        Value::Num(0.0),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(0.1)]),
    ))
    .expect("discrete ss");
    let _guard = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
    let result = block_on(lqr_builtin(
        None,
        sys,
        crate::builtins::common::test_support::builtin_arguments(vec![
            tensor(vec![1.0, 0.0, 0.0, 1.0], 2, 2),
            Value::Num(1.0),
        ]),
    ))
    .expect("lqr(discrete sys)");
    let outputs = output_list(result);
    let k = matrix_from_value(&outputs[0]);
    let s = matrix_from_value(&outputs[1]);

    assert_eq!(k.nrows(), 1);
    assert_eq!(k.ncols(), 2);
    assert!(s[(0, 0)].is_finite());
    assert!(s[(1, 1)].is_finite());
    match &outputs[2] {
        Value::ComplexTensor(poles) => {
            assert_eq!(poles.shape(), &[2, 1]);
            assert!(poles
                .materialize_f64()
                .iter()
                .all(|(re, im)| (re * re + im * im).sqrt() < 1.0));
        }
        other => panic!("expected complex pole tensor, got {other:?}"),
    }
}

#[test]
fn lqr_accepts_typed_integer_sample_time_property_on_state_space_object() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let sample_time = Tensor::new_integer(IntegerStorage::U16(vec![1]), vec![1, 1]).unwrap();
    let sys = block_on(crate::builtins::control::ss::ss_builtin(
        None,
        tensor(vec![1.0, 0.0, 1.0, 1.0], 2, 2),
        tensor(vec![0.0, 1.0], 2, 1),
        tensor(vec![1.0, 0.0], 1, 2),
        Value::Num(0.0),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Tensor(sample_time)]),
    ))
    .expect("discrete ss");
    let _guard = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let result = block_on(lqr_builtin(
        None,
        sys,
        crate::builtins::common::test_support::builtin_arguments(vec![
            tensor(vec![1.0, 0.0, 0.0, 1.0], 2, 2),
            Value::Num(1.0),
        ]),
    ))
    .expect("lqr(discrete sys)");
    let outputs = output_list(result);
    let k = matrix_from_value(&outputs[0]);
    assert_eq!(k.nrows(), 1);
    assert_eq!(k.ncols(), 2);
}

#[test]
fn lqr_rejects_bad_dimensions() {
    let err = block_on(lqr_builtin(
        None,
        tensor(vec![0.0, 0.0, 1.0, 0.0], 2, 2),
        crate::builtins::common::test_support::builtin_arguments(vec![
            tensor(vec![0.0, 1.0], 2, 1),
            tensor(vec![1.0], 1, 1),
            Value::Num(1.0),
        ]),
    ))
    .expect_err("dimension mismatch");
    assert_eq!(err.identifier(), LQR_ERROR_INVALID_DIMENSIONS.identifier);
}

#[test]
fn lqr_rejects_non_positive_definite_r() {
    let err = block_on(lqr_builtin(
        None,
        tensor(vec![0.0, 0.0, 1.0, 0.0], 2, 2),
        crate::builtins::common::test_support::builtin_arguments(vec![
            tensor(vec![0.0, 1.0], 2, 1),
            tensor(vec![1.0, 0.0, 0.0, 1.0], 2, 2),
            Value::Num(-1.0),
        ]),
    ))
    .expect_err("invalid R");
    assert_eq!(err.identifier(), LQR_ERROR_INVALID_DIMENSIONS.identifier);
    assert!(err.to_string().contains("positive definite"));
}

#[test]
fn lqr_rejects_indefinite_block_cost() {
    let err = block_on(lqr_builtin(
        None,
        tensor(vec![0.0, 0.0, 1.0, 0.0], 2, 2),
        crate::builtins::common::test_support::builtin_arguments(vec![
            tensor(vec![0.0, 1.0], 2, 1),
            tensor(vec![1.0, 0.0, 0.0, 1.0], 2, 2),
            Value::Num(1.0),
            tensor(vec![2.0, 0.0], 2, 1),
        ]),
    ))
    .expect_err("indefinite block cost");
    assert_eq!(err.identifier(), LQR_ERROR_INVALID_DIMENSIONS.identifier);
    assert!(err.to_string().contains("positive semidefinite"));
}

#[test]
fn lqr_zero_requested_outputs_still_reject_invalid_call_shape() {
    let _guard = crate::output_count::push_output_count(Some(0)).expect("output-count scope");
    let error = block_on(lqr_builtin(
        None,
        Value::String("not matrices".to_string().into()),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect_err("zero-output LQR still validates the call");
    assert_eq!(error.identifier(), LQR_ERROR_INVALID_ARGUMENT.identifier);
}

#[test]
fn lqr_catalog_descriptor_covers_matrix_and_model_forms() {
    let labels: Vec<&str> = LQR_DESCRIPTOR
        .signatures
        .iter()
        .map(|signature| signature.label)
        .collect();
    assert!(labels.contains(&"K = lqr(A, B, Q, R)"));
    assert!(labels.contains(&"[K, S, e] = lqr(sys, Q, R, N)"));
}
