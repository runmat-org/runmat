use super::*;
use crate::builtins::common::{gpu_helpers, test_support};
use futures::executor::block_on;
use runmat_builtins::{builtin_catalog_entry_by_name, builtin_function_by_name};
use runmat_builtins::{CHEB2ORD_EXTENSIONS, CHEB2ORD_INTEGER_CAPABILITIES};
use runmat_value::{IntValue, IntegerStorage, Tensor};

#[test]
fn integer_input_roles_bind_exact_extension_and_error_family() {
    for (role, label, extension, error) in [
        (
            OrderInputRole::Wp,
            "Wp",
            &CHEB2ORD_INTEGER_FREQUENCY_EXTENSION,
            &CHEB2ORD_ERROR_INVALID_FREQUENCY,
        ),
        (
            OrderInputRole::Ws,
            "Ws",
            &CHEB2ORD_INTEGER_FREQUENCY_EXTENSION,
            &CHEB2ORD_ERROR_INVALID_FREQUENCY,
        ),
        (
            OrderInputRole::Rp,
            "Rp",
            &CHEB2ORD_INTEGER_ATTENUATION_EXTENSION,
            &CHEB2ORD_ERROR_INVALID_ATTENUATION,
        ),
        (
            OrderInputRole::Rs,
            "Rs",
            &CHEB2ORD_INTEGER_ATTENUATION_EXTENSION,
            &CHEB2ORD_ERROR_INVALID_ATTENUATION,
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

#[test]
fn descriptor_is_registered() {
    let builtin = builtin_catalog_entry_by_name(BUILTIN_NAME).expect("cheb2ord catalog entry");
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
        .any(|sig| sig.label == "[n, Wn] = cheb2ord(Wp, Ws, Rp, Rs)"));
}

#[test]
fn production_highpass_repro_resolves() {
    let out = call(
        Value::Num(5000.0 / (20000.0 / 2.0)),
        Value::Num(4700.0 / (20000.0 / 2.0)),
        Value::Num(1.0),
        Value::Num(25.0),
        &[],
        Some(2),
    )
    .unwrap();
    let (n, wn) = outputs(out);
    assert_eq!(n, 10.0);
    assert_eq!(wn.len(), 1);
    assert!((wn[0] - 0.472_175_327_294_252_1).abs() < 1e-12);
}

#[test]
fn digital_lowpass_and_highpass_return_stopband_side_edges() {
    let low = call(
        Value::Num(0.2),
        Value::Num(0.3),
        Value::Num(1.0),
        Value::Num(40.0),
        &[],
        Some(2),
    )
    .unwrap();
    let (n, wn) = outputs(low);
    assert_eq!(n, 6.0);
    assert_eq!(wn.len(), 1);
    assert!(wn[0] > 0.2);
    assert!(wn[0] < 0.3);

    let high = call(
        Value::Num(0.5),
        Value::Num(0.3),
        Value::Num(1.0),
        Value::Num(40.0),
        &[],
        Some(2),
    )
    .unwrap();
    let (n, wn) = outputs(high);
    assert_eq!(n, 5.0);
    assert_eq!(wn.len(), 1);
    assert!(wn[0] > 0.3);
    assert!(wn[0] < 0.5);
}

#[test]
fn bandpass_and_bandstop_return_two_edges() {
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

    let wp = Tensor::new(vec![0.1, 0.6], vec![1, 2]).unwrap();
    let ws = Tensor::new(vec![0.2, 0.5], vec![1, 2]).unwrap();
    let out = call(
        Value::Tensor(wp),
        Value::Tensor(ws),
        Value::Num(3.0),
        Value::Num(60.0),
        &[],
        Some(2),
    )
    .unwrap();
    let (n, wn) = outputs(out);
    assert_eq!(n, 7.0);
    assert_eq!(wn.len(), 2);
    assert!((wn[0] - 0.197_768_738_814_104_7).abs() < 1e-12);
    assert!((wn[1] - 0.503_814_419_296_416_3).abs() < 1e-12);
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
    assert_eq!(n, 5.0);
    assert_eq!(wn.len(), 1);
    assert!(wn[0] > 10.0);
    assert!(wn[0] < 20.0);
}

#[test]
fn analog_lowpass_reads_typed_integer_design_args_exactly() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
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
    assert_eq!(n, 5.0);
    assert_eq!(wn.len(), 1);
    assert!(wn[0] > 10.0);
    assert!(wn[0] < 20.0);
}

#[test]
fn analog_design_executes_every_integer_class() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let cases = [
        (
            IntValue::I8(10),
            IntValue::I8(20),
            IntValue::I8(1),
            IntValue::I8(40),
        ),
        (
            IntValue::I16(10),
            IntValue::I16(20),
            IntValue::I16(1),
            IntValue::I16(40),
        ),
        (
            IntValue::I32(10),
            IntValue::I32(20),
            IntValue::I32(1),
            IntValue::I32(40),
        ),
        (
            IntValue::I64(10),
            IntValue::I64(20),
            IntValue::I64(1),
            IntValue::I64(40),
        ),
        (
            IntValue::U8(10),
            IntValue::U8(20),
            IntValue::U8(1),
            IntValue::U8(40),
        ),
        (
            IntValue::U16(10),
            IntValue::U16(20),
            IntValue::U16(1),
            IntValue::U16(40),
        ),
        (
            IntValue::U32(10),
            IntValue::U32(20),
            IntValue::U32(1),
            IntValue::U32(40),
        ),
        (
            IntValue::U64(10),
            IntValue::U64(20),
            IntValue::U64(1),
            IntValue::U64(40),
        ),
    ];
    for (wp, ws, rp, rs) in cases {
        let out = call(
            Value::Int(wp),
            Value::Int(ws),
            Value::Int(rp),
            Value::Int(rs),
            &[Value::from("s")],
            Some(2),
        )
        .unwrap();
        let (order, wn) = outputs(out);
        assert_eq!(order, 5.0);
        assert!(wn[0] > 10.0 && wn[0] < 20.0);
    }
}

#[test]
fn integer_metadata_and_compatibility_gates_are_role_specific() {
    assert_eq!(CHEB2ORD_INTEGER_CAPABILITIES.len(), 2);
    assert!(CHEB2ORD_INTEGER_CAPABILITIES.iter().all(|capability| {
        capability
            .inputs
            .iter()
            .all(|input| input.classes.len() == 8)
    }));
    assert_eq!(CHEB2ORD_EXTENSIONS.len(), 4);

    let _guard = crate::compatibility::push_runmat_extensions_enabled(false);
    let frequency = call(
        Value::Int(runmat_value::IntValue::I16(10)),
        Value::Num(20.0),
        Value::Num(1.0),
        Value::Num(40.0),
        &[Value::from("s")],
        Some(1),
    )
    .unwrap_err();
    assert_eq!(
        frequency.identifier(),
        Some("RunMat:compatibility:Cheb2ordIntegerFrequencyExtension")
    );

    let attenuation = call(
        Value::Num(10.0),
        Value::Num(20.0),
        Value::Int(runmat_value::IntValue::U16(1)),
        Value::Num(40.0),
        &[Value::from("s")],
        Some(1),
    )
    .unwrap_err();
    assert_eq!(
        attenuation.identifier(),
        Some("RunMat:compatibility:Cheb2ordIntegerAttenuationExtension")
    );
}

#[test]
fn wide_integer_extension_rejects_before_lossy_double_computation() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let err = call(
        Value::Int(runmat_value::IntValue::U64((1_u64 << 53) + 1)),
        Value::Int(runmat_value::IntValue::U64((1_u64 << 53) + 2)),
        Value::Num(1.0),
        Value::Num(40.0),
        &[Value::from("s")],
        Some(1),
    )
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:cheb2ord:InvalidFrequency"));
    assert!(err.message().contains("exactly representable as double"));
}

#[test]
fn exact_wide_integer_multiple_passes_shared_binary64_boundary() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let mut cooperation = SignalCooperation::new(None, BUILTIN_NAME);
    let exact = block_on(prepare_numeric_value(
        Value::Int(IntValue::U64((1_u64 << 53) + 2)),
        OrderInputRole::Wp,
        &mut cooperation,
    ))
    .expect("exact binary64 multiple is admissible");
    assert!(matches!(exact, Value::Int(IntValue::U64(value)) if value == (1_u64 << 53) + 2));
}

#[test]
fn logical_and_resident_gates_run_before_provider_access() {
    {
        let _guard = crate::compatibility::push_runmat_extensions_enabled(false);
        let logical = call(
            Value::Bool(true),
            Value::Num(20.0),
            Value::Num(1.0),
            Value::Num(40.0),
            &[Value::from("s")],
            Some(1),
        )
        .unwrap_err();
        assert_eq!(
            logical.identifier(),
            Some("RunMat:compatibility:Cheb2ordLogicalInputExtension")
        );
    }

    test_support::with_test_provider(|provider| {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
        let tensor = Tensor::new_integer(IntegerStorage::U16(vec![10]), vec![1, 1]).unwrap();
        let handle = gpu_helpers::upload_tensor(provider, &tensor).unwrap();
        {
            let _guard = crate::compatibility::push_runmat_extensions_enabled(false);
            let error = call(
                Value::GpuTensor(handle.clone()),
                Value::Num(20.0),
                Value::Num(1.0),
                Value::Num(40.0),
                &[Value::from("s")],
                Some(1),
            )
            .unwrap_err();
            assert_eq!(
                error.identifier(),
                Some("RunMat:compatibility:Cheb2ordIntegerFrequencyExtension")
            );
        }
        let out = call(
            Value::GpuTensor(handle.clone()),
            Value::Num(20.0),
            Value::Num(1.0),
            Value::Num(40.0),
            &[Value::from("s")],
            Some(1),
        )
        .unwrap();
        assert!(matches!(out, Value::OutputList(values) if values.len() == 1));
        let _ = handle.release();
    });
}

#[test]
fn output_count_and_invalid_specs() {
    let one = call(
        Value::Num(0.2),
        Value::Num(0.3),
        Value::Num(1.0),
        Value::Num(40.0),
        &[],
        Some(1),
    )
    .unwrap();
    let Value::OutputList(values) = one else {
        panic!("expected output list");
    };
    assert_eq!(values.len(), 1);

    let err = call(
        Value::Num(0.2),
        Value::Num(0.3),
        Value::Num(1.0),
        Value::Num(40.0),
        &[],
        Some(3),
    )
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:cheb2ord:TooManyOutputs"));

    let err = call(
        Value::Num(0.2),
        Value::Num(0.3),
        Value::Num(40.0),
        Value::Num(1.0),
        &[],
        Some(2),
    )
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:cheb2ord:InvalidAttenuation"));

    let err = call(
        Value::Num(1.2),
        Value::Num(1.4),
        Value::Num(1.0),
        Value::Num(20.0),
        &[],
        Some(2),
    )
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:cheb2ord:InvalidFrequency"));

    let err = call(
        Value::Num(0.2),
        Value::Num(0.3),
        Value::Num(1.0),
        Value::Num(20.0),
        &[Value::from("z")],
        Some(2),
    )
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:cheb2ord:InvalidOption"));

    let err = call(
        Value::Num(0.2),
        Value::Num(0.2000001),
        Value::Num(1.0),
        Value::Num(1.0e6),
        &[],
        Some(2),
    )
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:cheb2ord:InvalidFrequency"));
}
