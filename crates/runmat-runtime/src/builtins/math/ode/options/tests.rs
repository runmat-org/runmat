use super::*;
use crate::builtins::common::test_support;
use futures::executor::block_on;
use runmat_accelerate_api::{GpuHandleProvenance, HostTensorView};

#[test]
fn scalar_single_controls_and_first_empty_defaults_keep_original_storage_semantics() {
    let mut source = runmat_value::UnboundedStructValueBuilder::new();
    source.insert(
        "RelTol",
        Value::Tensor(runmat_value::Tensor::from_f32(vec![0.002], vec![1, 1]).unwrap()),
    );
    source.insert(
        "AbsTol",
        Value::Tensor(runmat_value::Tensor::new(vec![1e-7], vec![1, 1]).unwrap()),
    );
    source.insert(
        "Refine",
        Value::Tensor(runmat_value::Tensor::zeros(vec![0, 0])),
    );
    source.insert("rEfInE", Value::Num(8.0));
    let options = block_on(admit(
        "ode45",
        parse("ode45", Some(Value::Struct(source.finish()))).unwrap(),
        super::super::ode45::ODE_COMPATIBILITY_EXTENSIONS,
    ))
    .unwrap();
    assert_eq!(options.rel_tol, 0.002_f32 as f64);
    assert_eq!(options.abs_tol, 1e-7);
    assert_eq!(
        options.refine, None,
        "the original first empty field selects the method default"
    );
    for value in [Value::Num(0.0), Value::Num(1.5), Value::Num(f64::INFINITY)] {
        let mut source = runmat_value::UnboundedStructValueBuilder::new();
        source.insert("Refine", value);
        assert!(block_on(admit(
            "ode45",
            parse("ode45", Some(Value::Struct(source.finish()))).unwrap(),
            super::super::ode45::ODE_COMPATIBILITY_EXTENSIONS,
        ))
        .is_err());
    }
}

#[test]
fn first_case_insensitive_option_wins_and_unknown_fields_are_ignored() {
    let mut source = runmat_value::UnboundedStructValueBuilder::new();
    source.insert("rElToL", Value::Num(0.02));
    source.insert("RelTol", Value::Num(0.03));
    source.insert(
        "ignoredMetadata",
        Value::String("not a solver operand".into()),
    );
    let fields = parse("ode45", Some(Value::Struct(source.finish()))).unwrap();
    let options = block_on(admit(
        "ode45",
        fields,
        super::super::ode45::ODE_COMPATIBILITY_EXTENSIONS,
    ))
    .unwrap();
    assert_eq!(options.rel_tol, 0.02);
    assert_eq!(options.abs_tol, DEFAULT_ABS_TOL);
}

#[test]
fn invalid_host_control_is_rejected_before_any_resident_transfer() {
    let mut source = runmat_value::UnboundedStructValueBuilder::new();
    source.insert("RelTol", Value::Num(-0.1));
    source.insert("MaxStep", Value::Num(0.2));
    let fields = parse("ode23", Some(Value::Struct(source.finish()))).unwrap();
    let error = block_on(admit(
        "ode23",
        fields,
        super::super::ode23::ODE_COMPATIBILITY_EXTENSIONS,
    ))
    .expect_err("negative tolerance is invalid");
    assert!(error.message().contains("RelTol must be positive"));
}

#[test]
fn ignored_resident_metadata_does_not_trigger_explicit_fallback() {
    test_support::with_test_provider(|provider| {
        let handle = provider
            .upload(&HostTensorView {
                data: &[42.0],
                shape: &[1, 1],
            })
            .unwrap()
            .with_provenance(GpuHandleProvenance::Explicit)
            .unwrap();
        let mut source = runmat_value::UnboundedStructValueBuilder::new();
        source.insert("opaqueMetadata", Value::GpuTensor(handle));
        source.insert("RelTol", Value::Num(0.02));
        let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
        let options = block_on(admit(
            "ode45",
            parse("ode45", Some(Value::Struct(source.finish()))).unwrap(),
            super::super::ode45::ODE_COMPATIBILITY_EXTENSIONS,
        ))
        .unwrap();
        assert_eq!(options.rel_tol, 0.02);
    });
}
