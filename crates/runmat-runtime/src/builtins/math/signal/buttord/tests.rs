use super::*;
use futures::executor::block_on;
use runmat_builtins::BuiltinIntegerOutputClassRule;
use runmat_builtins::{builtin_catalog_entry_by_name, builtin_function_by_name};
use runmat_value::{IntValue, IntegerStorage, NumericDType, Tensor};

#[test]
fn integer_input_roles_bind_exact_extension_and_error_family() {
    for (role, label, extension, error) in [
        (
            OrderInputRole::Wp,
            "Wp",
            &BUTTORD_INTEGER_FREQUENCY_EXTENSION,
            &BUTTORD_ERROR_INVALID_FREQUENCY,
        ),
        (
            OrderInputRole::Ws,
            "Ws",
            &BUTTORD_INTEGER_FREQUENCY_EXTENSION,
            &BUTTORD_ERROR_INVALID_FREQUENCY,
        ),
        (
            OrderInputRole::Rp,
            "Rp",
            &BUTTORD_INTEGER_ATTENUATION_EXTENSION,
            &BUTTORD_ERROR_INVALID_ATTENUATION,
        ),
        (
            OrderInputRole::Rs,
            "Rs",
            &BUTTORD_INTEGER_ATTENUATION_EXTENSION,
            &BUTTORD_ERROR_INVALID_ATTENUATION,
        ),
    ] {
        assert_eq!(role.label(), label);
        assert_eq!(role.extension().id, extension.id);
        assert_eq!(role.error().identifier, error.identifier);
    }
}

fn call(
    wp: Value,
    ws: Value,
    rp: Value,
    rs: Value,
    rest: &[Value],
    outputs: Option<usize>,
) -> BuiltinResult<Value> {
    let _guard = outputs
        .map(|count| crate::output_count::push_output_count(Some(count)))
        .transpose()
        .expect("output-count scope");
    block_on(evaluate(wp, ws, rp, rs, rest))
}

fn outputs(value: Value) -> (f64, Vec<f64>) {
    let Value::OutputList(values) = value else {
        panic!("expected output list");
    };
    let order = match &values[0] {
        Value::Num(value) => *value,
        other => panic!("expected scalar order, got {other:?}"),
    };
    let wn = match &values[1] {
        Value::Num(value) => vec![*value],
        Value::Tensor(tensor) => tensor.materialize_f64().clone(),
        other => panic!("expected Wn, got {other:?}"),
    };
    (order, wn)
}

fn integer_tensor(storage: IntegerStorage, shape: Vec<usize>) -> Tensor {
    Tensor::new_integer(storage, shape).expect("typed integer tensor")
}

#[cfg(feature = "wgpu")]
fn register_wgpu_provider_available() -> bool {
    runmat_accelerate::backend::wgpu::provider::register_wgpu_provider(
        runmat_accelerate::backend::wgpu::provider::WgpuProviderOptions::default(),
    )
    .is_ok()
        && runmat_accelerate_api::provider().is_some()
}

#[test]
fn descriptor_is_registered() {
    let builtin = builtin_catalog_entry_by_name(BUILTIN_NAME).expect("buttord catalog entry");
    assert!(builtin_function_by_name(BUILTIN_NAME).is_none());
    assert_eq!(builtin.bindings.len(), 1);
    let compiled = crate::builtin::runtime_builtin_bindings_by_name(BUILTIN_NAME);
    assert_eq!(compiled.len(), 1);
    assert_eq!(
        compiled[0].identity,
        builtin.binding_identity(&builtin.bindings[0])
    );
    let descriptor = builtin.descriptor;
    assert!(descriptor
        .signatures
        .iter()
        .any(|sig| sig.label == "[n, Wn] = buttord(Wp, Ws, Rp, Rs)"));
    assert_eq!(builtin.extensions.len(), 6);
    assert_eq!(builtin.integer_capabilities.len(), 2);
    assert!(builtin
        .integer_capabilities
        .iter()
        .all(|capability| capability.output_class == BuiltinIntegerOutputClassRule::Double));
}

#[test]
fn digital_lowpass_order_and_cutoff() {
    let out = call(
        Value::Num(0.2),
        Value::Num(0.3),
        Value::Num(1.0),
        Value::Num(40.0),
        &[],
        Some(2),
    )
    .unwrap();
    let (n, wn) = outputs(out);
    assert_eq!(n, 12.0);
    assert_eq!(wn.len(), 1);
    assert!((wn[0] - 0.2108).abs() < 5e-4);
}

#[test]
fn digital_highpass_order_and_cutoff() {
    let out = call(
        Value::Num(0.5),
        Value::Num(0.3),
        Value::Num(1.0),
        Value::Num(40.0),
        &[],
        Some(2),
    )
    .unwrap();
    let (n, wn) = outputs(out);
    assert_eq!(n, 8.0);
    assert_eq!(wn.len(), 1);
    assert!((wn[0] - 0.4732).abs() < 5e-4);
}

#[test]
fn analog_lowpass_keeps_radian_cutoff() {
    let out = call(
        Value::Num(10.0),
        Value::Num(20.0),
        Value::Num(1.0),
        Value::Num(40.0),
        &[Value::from("s")],
        Some(2),
    )
    .unwrap();
    let (n, wn) = outputs(out);
    assert_eq!(n, 8.0);
    assert_eq!(wn.len(), 1);
    assert!(wn[0] > 10.0);
    assert!(wn[0] < 12.0);
}

#[test]
fn analog_lowpass_reads_typed_integer_design_args_exactly() {
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    let out = call(
        Value::Tensor(integer_tensor(IntegerStorage::I16(vec![10]), vec![1, 1])),
        Value::Tensor(integer_tensor(IntegerStorage::I16(vec![20]), vec![1, 1])),
        Value::Tensor(integer_tensor(IntegerStorage::U16(vec![1]), vec![1, 1])),
        Value::Tensor(integer_tensor(IntegerStorage::U16(vec![40]), vec![1, 1])),
        &[Value::from("s")],
        Some(2),
    )
    .unwrap();
    let (n, wn) = outputs(out);
    assert_eq!(n, 8.0);
    assert_eq!(wn.len(), 1);
    assert!(wn[0] > 10.0);
    assert!(wn[0] < 12.0);
}

#[test]
fn integer_boundary_rejects_rounding_but_accepts_exact_wide_multiple() {
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    let mut cooperation = SignalCooperation::new(None, BUILTIN_NAME);
    let Err(inexact) = block_on(prepare_integer_role(
        Value::Int(IntValue::U64((1_u64 << 53) + 1)),
        OrderInputRole::Wp,
        &mut cooperation,
    )) else {
        panic!("rounded integer must fail before order analysis");
    };
    assert_eq!(
        inexact.identifier(),
        BUTTORD_ERROR_INVALID_FREQUENCY.identifier
    );
    let exact = block_on(prepare_integer_role(
        Value::Int(IntValue::U64((1_u64 << 53) + 2)),
        OrderInputRole::Wp,
        &mut cooperation,
    ))
    .expect("exact binary64 multiple is admissible");
    assert!(matches!(exact, Value::Int(IntValue::U64(value)) if value == (1_u64 << 53) + 2));
}

#[test]
fn buttord_accepts_all_integer_frequency_and_attenuation_classes_only_in_runmat_mode() {
    let integer_values = || {
        [
            Value::Int(IntValue::I8(1)),
            Value::Int(IntValue::I16(1)),
            Value::Int(IntValue::I32(1)),
            Value::Int(IntValue::I64(1)),
            Value::Int(IntValue::U8(1)),
            Value::Int(IntValue::U16(1)),
            Value::Int(IntValue::U32(1)),
            Value::Int(IntValue::U64(1)),
        ]
    };
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let err = call(
            Value::Int(IntValue::U64(1)),
            Value::Num(2.0),
            Value::Num(1.0),
            Value::Num(40.0),
            &[Value::from("s")],
            Some(2),
        )
        .expect_err("integer frequency must be gated");
        assert_eq!(
            err.identifier(),
            Some("RunMat:compatibility:ButtordIntegerFrequencyExtension")
        );
        let err = call(
            Value::Num(1.0),
            Value::Num(2.0),
            Value::Int(IntValue::U64(1)),
            Value::Num(40.0),
            &[Value::from("s")],
            Some(2),
        )
        .expect_err("integer attenuation must be gated");
        assert_eq!(
            err.identifier(),
            Some("RunMat:compatibility:ButtordIntegerAttenuationExtension")
        );
    }

    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    for wp in integer_values() {
        let out = call(
            wp,
            Value::Num(2.0),
            Value::Num(1.0),
            Value::Num(40.0),
            &[Value::from("s")],
            Some(2),
        )
        .expect("integer frequency");
        let Value::OutputList(values) = out else {
            panic!("expected output list");
        };
        assert!(values.iter().all(|value| matches!(value, Value::Num(_))));
    }
    for rp in integer_values() {
        let out = call(
            Value::Num(1.0),
            Value::Num(2.0),
            rp,
            Value::Num(40.0),
            &[Value::from("s")],
            Some(2),
        )
        .expect("integer attenuation");
        let Value::OutputList(values) = out else {
            panic!("expected output list");
        };
        assert!(values.iter().all(|value| matches!(value, Value::Num(_))));
    }
}

#[test]
fn buttord_logical_and_complex_extensions_are_independently_gated() {
    let cases = [
        (
            Value::Bool(true),
            Value::Num(2.0),
            Value::Num(1.0),
            Value::Num(40.0),
            "RunMat:compatibility:ButtordLogicalFrequencyExtension",
        ),
        (
            Value::Complex(1.0, 0.0),
            Value::Num(2.0),
            Value::Num(1.0),
            Value::Num(40.0),
            "RunMat:compatibility:ButtordComplexFrequencyExtension",
        ),
        (
            Value::Num(1.0),
            Value::Num(2.0),
            Value::Bool(true),
            Value::Num(40.0),
            "RunMat:compatibility:ButtordLogicalAttenuationExtension",
        ),
    ];
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    for (wp, ws, rp, rs, identifier) in cases {
        let err = call(wp, ws, rp, rs, &[Value::from("s")], Some(2))
            .expect_err("extension must be gated");
        assert_eq!(err.identifier(), Some(identifier));
    }
}

#[test]
fn buttord_documented_single_inputs_return_double_outputs_in_compatibility_mode() {
    let scalar =
        |value| Value::Tensor(Tensor::from_f32(vec![value], vec![1, 1]).expect("single scalar"));
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let Value::OutputList(values) = call(
        scalar(1.0),
        scalar(2.0),
        scalar(1.0),
        scalar(40.0),
        &[Value::from("s")],
        Some(2),
    )
    .expect("documented single form") else {
        panic!("expected output list");
    };
    assert!(values.iter().all(|value| {
        matches!(value, Value::Num(_))
            || matches!(value, Value::Tensor(tensor) if tensor.numeric_dtype() == NumericDType::F64)
    }));
}

#[cfg(feature = "wgpu")]
#[test]
fn buttord_gpu_inputs_are_gated_before_gather_and_runmat_fallback_is_host_double() {
    let _lock = crate::builtins::common::test_support::accel_test_lock();
    if !register_wgpu_provider_available() {
        return;
    }
    let provider = runmat_accelerate_api::provider().expect("provider");
    let upload = |value| {
        let tensor = Tensor::new(vec![value], vec![1, 1]).expect("scalar");
        crate::builtins::common::gpu_helpers::upload_tensor(provider, &tensor).expect("upload")
    };
    let wp = upload(1.0);
    let ws = upload(2.0);
    let rp = upload(1.0);
    let rs = upload(40.0);
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let err = call(
            Value::GpuTensor(wp.clone()),
            Value::Num(2.0),
            Value::Num(1.0),
            Value::Num(40.0),
            &[Value::from("s")],
            Some(2),
        )
        .expect_err("gpu input must be gated");
        assert_eq!(
            err.identifier(),
            Some("RunMat:compatibility:ButtordGpuInputExtension")
        );
    }
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    let Value::OutputList(values) = call(
        Value::GpuTensor(wp),
        Value::GpuTensor(ws),
        Value::GpuTensor(rp),
        Value::GpuTensor(rs),
        &[Value::from("s")],
        Some(2),
    )
    .expect("host fallback") else {
        panic!("expected output list");
    };
    assert!(values.iter().all(|value| {
        matches!(value, Value::Num(_))
            || matches!(value, Value::Tensor(tensor) if tensor.numeric_dtype() == NumericDType::F64)
    }));
}

#[test]
fn bandpass_returns_two_cutoff_edges() {
    let wp = Tensor::new(vec![0.3, 0.5], vec![1, 2]).unwrap();
    let ws = Tensor::new(vec![0.2, 0.6], vec![1, 2]).unwrap();
    let out = call(
        Value::Tensor(wp),
        Value::Tensor(ws),
        Value::Num(1.0),
        Value::Num(30.0),
        &[],
        Some(2),
    )
    .unwrap();
    let (n, wn) = outputs(out);
    assert!(n >= 1.0);
    assert_eq!(wn.len(), 2);
    assert!(wn[0] < 0.3);
    assert!(wn[1] > 0.5);
    assert!(wn[0] < wn[1]);
}

#[test]
fn bandstop_uses_passband_edges_for_transform_basis() {
    let wp = Tensor::new(vec![0.2, 0.7], vec![1, 2]).unwrap();
    let ws = Tensor::new(vec![0.35, 0.5], vec![1, 2]).unwrap();
    let out = call(
        Value::Tensor(wp),
        Value::Tensor(ws),
        Value::Num(1.0),
        Value::Num(40.0),
        &[],
        Some(2),
    )
    .unwrap();
    let (n, wn) = outputs(out);
    assert!(n >= 1.0);
    assert_eq!(wn.len(), 2);
    assert!(wn[0] < 0.35);
    assert!(wn[1] > 0.5);
}

#[test]
fn rejects_invalid_specs() {
    let err = call(
        Value::Num(0.2),
        Value::Num(0.3),
        Value::Num(1.0),
        Value::Num(40.0),
        &[],
        Some(3),
    )
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:buttord:TooManyOutputs"));

    let err = call(
        Value::Num(0.2),
        Value::Num(0.3),
        Value::Num(40.0),
        Value::Num(1.0),
        &[],
        Some(2),
    )
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:buttord:InvalidAttenuation"));

    let err = call(
        Value::Num(1.2),
        Value::Num(1.4),
        Value::Num(1.0),
        Value::Num(20.0),
        &[],
        Some(2),
    )
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:buttord:InvalidFrequency"));

    let err = call(
        Value::Num(0.2),
        Value::Num(0.2000001),
        Value::Num(1.0),
        Value::Num(1.0e6),
        &[],
        Some(2),
    )
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:buttord:InvalidFrequency"));
}
