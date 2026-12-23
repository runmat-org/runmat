use super::*;

#[test]
fn invalid_host_xmax_precedes_resident_sample_access() {
    use runmat_accelerate_api::{
        test_support::TestAllocationOwner, GpuTensorStorage, NumericElementType,
    };
    let owner = TestAllocationOwner::new();
    let input = owner
        .allocate_zeroed(vec![1, 2], NumericElementType::F64, GpuTensorStorage::Real)
        .unwrap();
    input.probe.mark_unavailable();
    let err =
        call_with_xmax(Value::GpuTensor(input.handle), Value::Num(2.0)).expect_err("host xmax");
    assert_eq!(err.identifier(), SAWTOOTH_ERROR_XMAX_RANGE.identifier);
}

#[test]
fn integer_sample_literal_boundary_matches_catalog_fact() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let error =
        call(Value::Int(IntValue::U64((1_u64 << 53) + 1))).expect_err("inexact sample time");
    assert!(error.message().contains("exactly representable"));
    assert!(matches!(
        call(Value::Int(IntValue::U64(1_u64 << 54))).unwrap(),
        Value::Num(_)
    ));
}

#[test]
fn invalid_host_sample_precedes_resident_xmax_access() {
    use runmat_accelerate_api::{
        test_support::TestAllocationOwner, GpuTensorStorage, NumericElementType,
    };
    let owner = TestAllocationOwner::new();
    let control = owner
        .allocate_zeroed(vec![1, 1], NumericElementType::F64, GpuTensorStorage::Real)
        .unwrap();
    control.probe.mark_unavailable();
    let error = call_with_xmax(
        Value::String("invalid".into()),
        Value::GpuTensor(control.handle),
    )
    .expect_err("invalid sample before control download");
    assert_eq!(error.identifier(), SAWTOOTH_ERROR_INVALID_INPUT.identifier);
}

use futures::executor::block_on;
use runmat_builtins::builtin_function_by_name;
use runmat_value::{IntValue, LogicalArray, Tensor};

fn call(t: Value) -> BuiltinResult<Value> {
    block_on(sawtooth_builtin(t, Vec::new()))
}

fn call_with_xmax(t: Value, xmax: Value) -> BuiltinResult<Value> {
    block_on(sawtooth_builtin(t, vec![xmax]))
}

fn expect_num(value: Value) -> f64 {
    match value {
        Value::Num(v) => v,
        other => panic!("expected scalar result, got {other:?}"),
    }
}

fn expect_tensor(value: Value) -> Tensor {
    match value {
        Value::Tensor(t) => t,
        other => panic!("expected tensor result, got {other:?}"),
    }
}

fn assert_close(got: f64, want: f64) {
    assert!(
        (got - want).abs() < 1e-12,
        "got {got}, expected {want} (diff {})",
        (got - want).abs()
    );
}

#[test]
fn sawtooth_descriptor_signatures_and_errors() {
    let entry = runmat_builtins::builtin_catalog_entry_by_name(BUILTIN_NAME).unwrap();
    assert!(builtin_function_by_name(BUILTIN_NAME).is_none());
    let bindings = crate::builtin::runtime_builtin_bindings_by_name(BUILTIN_NAME);
    assert_eq!(bindings.len(), 1);
    assert_eq!(
        bindings[0].identity,
        entry.binding_identity(&entry.bindings[0])
    );
    let descriptor = entry.descriptor;
    let labels: Vec<&str> = descriptor.signatures.iter().map(|sig| sig.label).collect();
    assert!(labels.contains(&"Y = sawtooth(t)"));
    assert!(labels.contains(&"Y = sawtooth(t, xmax)"));
    assert!(descriptor
        .errors
        .iter()
        .any(|err| err.code == "RM.SAWTOOTH.XMAX_RANGE"));
}

#[test]
fn sawtooth_default_is_rising_within_first_period() {
    assert_close(expect_num(call(Value::Num(0.0)).unwrap()), -1.0);
    assert_close(expect_num(call(Value::Num(PI / 2.0)).unwrap()), -0.5);
    assert_close(expect_num(call(Value::Num(PI)).unwrap()), 0.0);
    assert_close(expect_num(call(Value::Num(3.0 * PI / 2.0)).unwrap()), 0.5);
}

#[test]
fn sawtooth_period_boundary_wraps_to_minus_one() {
    assert_close(expect_num(call(Value::Num(TWO_PI)).unwrap()), -1.0);
    assert_close(expect_num(call(Value::Num(4.0 * PI)).unwrap()), -1.0);
    assert_close(expect_num(call(Value::Num(-TWO_PI)).unwrap()), -1.0);
}

#[test]
fn sawtooth_negative_time_wraps_into_period() {
    assert_close(expect_num(call(Value::Num(-PI)).unwrap()), 0.0);
    assert_close(expect_num(call(Value::Num(-PI / 2.0)).unwrap()), 0.5);
}

#[test]
fn sawtooth_vector_two_periods_ranges_from_minus_one_to_just_below_one() {
    let n: usize = 100;
    let total = 4.0 * PI;
    let step = total / (n as f64 - 1.0);
    let data: Vec<f64> = (0..n).map(|i| i as f64 * step).collect();
    let tensor = Tensor::new(data.clone(), vec![1, n]).unwrap();
    let result = expect_tensor(call(Value::Tensor(tensor)).unwrap());
    assert_eq!(result.shape(), vec![1, n]);
    let min = result
        .materialize_f64()
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min);
    let max = result
        .materialize_f64()
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        (-1.0 - 1e-12..=-1.0 + 1e-12).contains(&min),
        "min should be -1, got {min}"
    );
    assert!(
        max <= 1.0 + 1e-12 && max > 0.95,
        "max should approach 1 from below, got {max}"
    );
    // First and last samples land exactly on period boundaries (t=0 and t=4*pi)
    // so the rising sawtooth resets to -1 at both ends.
    assert_close(result.materialize_f64()[0], -1.0);
    assert_close(*result.materialize_f64().last().unwrap(), -1.0);

    // Each sample must satisfy the elementwise formula.
    for (idx, (&t, &y)) in data.iter().zip(result.materialize_f64().iter()).enumerate() {
        assert_close(y, sawtooth_scalar(t, 1.0));
        if !y.is_finite() {
            panic!("non-finite sample at index {idx}");
        }
    }

    // There should be exactly two period boundaries in (0, 4*pi]: the inner
    // reset near index 50 (sample just after 2*pi) and the closing sample.
    let reset_count = result
        .materialize_f64()
        .iter()
        .enumerate()
        .filter(|(idx, &y)| *idx > 0 && y < result.materialize_f64()[idx - 1])
        .count();
    assert_eq!(
        reset_count, 2,
        "expected two period resets across two periods"
    );
}

#[test]
fn sawtooth_xmax_half_is_triangle_wave_with_peak_at_pi() {
    let half = Value::Num(0.5);
    assert_close(
        expect_num(call_with_xmax(Value::Num(0.0), half.clone()).unwrap()),
        -1.0,
    );
    assert_close(
        expect_num(call_with_xmax(Value::Num(PI / 2.0), half.clone()).unwrap()),
        0.0,
    );
    assert_close(
        expect_num(call_with_xmax(Value::Num(PI), half.clone()).unwrap()),
        1.0,
    );
    assert_close(
        expect_num(call_with_xmax(Value::Num(3.0 * PI / 2.0), half.clone()).unwrap()),
        0.0,
    );
    assert_close(
        expect_num(call_with_xmax(Value::Num(TWO_PI), half).unwrap()),
        -1.0,
    );
}

#[test]
fn sawtooth_xmax_zero_is_pure_falling() {
    let zero = Value::Num(0.0);
    assert_close(
        expect_num(call_with_xmax(Value::Num(0.0), zero.clone()).unwrap()),
        1.0,
    );
    assert_close(
        expect_num(call_with_xmax(Value::Num(PI), zero.clone()).unwrap()),
        0.0,
    );
    assert_close(
        expect_num(call_with_xmax(Value::Num(TWO_PI), zero).unwrap()),
        1.0,
    );
}

#[test]
fn sawtooth_xmax_one_is_pure_rising() {
    let one = Value::Num(1.0);
    assert_close(
        expect_num(call_with_xmax(Value::Num(0.0), one.clone()).unwrap()),
        -1.0,
    );
    assert_close(
        expect_num(call_with_xmax(Value::Num(PI), one.clone()).unwrap()),
        0.0,
    );
    // The default call (no xmax) must agree with the explicit xmax = 1 form.
    for &t in &[-3.7, -1.0, 0.0, 0.25, PI, 5.5, 9.0] {
        assert_close(
            expect_num(call(Value::Num(t)).unwrap()),
            expect_num(call_with_xmax(Value::Num(t), one.clone()).unwrap()),
        );
    }
}

#[test]
fn sawtooth_xmax_rejects_out_of_range() {
    assert!(call_with_xmax(Value::Num(0.0), Value::Num(-0.1)).is_err());
    assert!(call_with_xmax(Value::Num(0.0), Value::Num(1.1)).is_err());
    assert!(call_with_xmax(Value::Num(0.0), Value::Num(f64::NAN)).is_err());
    assert!(call_with_xmax(Value::Num(0.0), Value::Num(f64::INFINITY)).is_err());
}

#[test]
fn sawtooth_xmax_rejects_non_scalar() {
    let tensor = Tensor::new(vec![0.5, 1.0], vec![1, 2]).unwrap();
    assert!(call_with_xmax(Value::Num(0.0), Value::Tensor(tensor)).is_err());
}

#[test]
fn sawtooth_int_and_logical_promote_to_double() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let int_result = expect_num(call(Value::Int(IntValue::I32(0))).unwrap());
    assert_close(int_result, -1.0);

    let bool_result = expect_num(call(Value::Bool(false)).unwrap());
    assert_close(bool_result, -1.0);

    let logical = LogicalArray::new(vec![0, 1], vec![1, 2]).unwrap();
    let result = expect_tensor(call(Value::LogicalArray(logical)).unwrap());
    assert_eq!(result.shape(), vec![1, 2]);
    assert_close(result.materialize_f64()[0], -1.0);
    assert_close(result.materialize_f64()[1], sawtooth_scalar(1.0, 1.0));
}

#[test]
fn sawtooth_single_extension_promotes_to_documented_double_domain() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let input = Tensor::from_numeric_storage(
        runmat_value::NumericStorage::F32(vec![0.0, 1.0]),
        vec![1, 2],
    )
    .unwrap();
    let result = expect_tensor(call(Value::Tensor(input)).unwrap());
    assert_eq!(result.numeric_dtype(), runmat_value::NumericDType::F64);
    assert_close(result.materialize_f64()[0], -1.0);
    assert_close(result.materialize_f64()[1], sawtooth_scalar(1.0, 1.0));
}

#[test]
fn sawtooth_extensions_follow_compatibility_mode() {
    let single = || {
        Value::Tensor(
            Tensor::from_numeric_storage(
                runmat_value::NumericStorage::F32(vec![0.0, 1.0]),
                vec![1, 2],
            )
            .expect("single input"),
        )
    };
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = call(single()).expect_err("MATLAB mode rejects single input");
        assert_eq!(
            error.identifier(),
            Some("RunMat:compatibility:SawtoothNondoubleInputExtension")
        );
    }
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
        assert!(call(single()).is_ok());
    }

    let handle = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            vec![1, 2],
            runmat_accelerate_api::NumericElementType::F64,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .expect("admit owned fixture")
        .handle;
    let handle = handle
        .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
        .expect("publish provenance view");
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let error = call(Value::GpuTensor(handle))
        .expect_err("MATLAB mode rejects explicit interactive gpuArray input before gather");
    assert_eq!(
        error.identifier(),
        Some("RunMat:compatibility:SawtoothGpuInputExtension")
    );
}

#[test]
fn sawtooth_automatic_residency_can_materialize_in_matlab_mode() {
    use crate::builtins::common::test_support;

    test_support::with_test_provider(|provider| {
        let input = Tensor::new(vec![0.0, std::f64::consts::PI], vec![1, 2]).unwrap();
        let automatic = gpu_helpers::upload_tensor(provider, &input).unwrap();
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let result = call(Value::GpuTensor(automatic)).expect("automatic host materialization");
        assert_eq!(expect_tensor(result).materialize_f64(), vec![-1.0, 0.0]);
    });
}

#[test]
fn sawtooth_nonfinite_inputs_return_nan() {
    assert!(expect_num(call(Value::Num(f64::NAN)).unwrap()).is_nan());
    assert!(expect_num(call(Value::Num(f64::INFINITY)).unwrap()).is_nan());
    assert!(expect_num(call(Value::Num(f64::NEG_INFINITY)).unwrap()).is_nan());
}

#[test]
fn sawtooth_complex_input_errors() {
    let err = call(Value::Complex(1.0, 2.0)).expect_err("complex sawtooth should error");
    assert!(err
        .message()
        .contains("sawtooth: input must be real; complex values are not supported"));
}

#[test]
fn sawtooth_text_input_errors() {
    let err = call(Value::String("0".into())).expect_err("text sawtooth should error");
    assert!(err.message().contains("sawtooth: expected numeric input"));
}

#[test]
fn sawtooth_preserves_matrix_shape() {
    let tensor = Tensor::new(vec![0.0, PI / 2.0, PI, 3.0 * PI / 2.0], vec![2, 2]).unwrap();
    let result = expect_tensor(call(Value::Tensor(tensor)).unwrap());
    assert_eq!(result.shape(), vec![2, 2]);
    let expected = [-1.0, -0.5, 0.0, 0.5];
    for (got, want) in result.materialize_f64().iter().zip(expected) {
        assert_close(*got, want);
    }
}
