fn datacursormode_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    arguments: Vec<Value>,
) -> BuiltinResult<Value> {
    let arguments = crate::call::BuiltinArguments::from_borrowed(&arguments, runtime.as_ref())?;
    super::datacursormode_builtin(runtime, arguments)
}

use super::*;
use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::set::set_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{clear_figure, current_figure_handle, reset_hold_state_for_run};

fn setup_plot_tests() -> crate::builtins::plotting::state::PlotTestLockGuard {
    let guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    guard
}

#[test]
fn datacursormode_option_and_object_track_live_state() {
    let _guard = setup_plot_tests();
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    datacursormode_builtin(None, vec![Value::String("on".into())]).unwrap();
    let dcm = datacursormode_builtin(None, Vec::new()).unwrap();
    assert_eq!(
        get_builtin(vec![dcm.clone(), Value::String("Enable".into())]).unwrap(),
        Value::String("on".into())
    );

    set_builtin(vec![
        dcm.clone(),
        Value::String("DisplayStyle".into()),
        Value::String("window".into()),
        Value::String("SnapToDataVertex".into()),
        Value::String("off".into()),
    ])
    .unwrap();
    assert_eq!(
        get_builtin(vec![dcm.clone(), Value::String("DisplayStyle".into())]).unwrap(),
        Value::String("window".into())
    );
    assert_eq!(
        get_builtin(vec![dcm, Value::String("SnapToDataVertex".into())]).unwrap(),
        Value::String("off".into())
    );
}

#[test]
fn datacursormode_public_descriptor_excludes_extension_only_outputs_and_aliases() {
    let labels = DATACURSORMODE_DESCRIPTOR
        .signatures
        .iter()
        .map(|signature| signature.label)
        .collect::<Vec<_>>();
    assert_eq!(
        labels,
        vec![
            "dcm = datacursormode()",
            "datacursormode()",
            "datacursormode(option)",
        ]
    );
    assert!(DATACURSORMODE_DESCRIPTOR
        .signatures
        .iter()
        .all(|signature| !signature.label.contains("status") && !signature.label.contains("fig")));
}

#[test]
fn datacursormode_figure_handle_returns_object() {
    let _guard = setup_plot_tests();
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    datacursormode_builtin(None, vec![Value::String("off".into())]).unwrap();
    let figure = current_figure_handle().as_u32() as f64;
    let dcm = datacursormode_builtin(None, vec![Value::Num(figure)]).unwrap();
    assert!(matches!(dcm, Value::HandleObject(_)));
}

#[test]
fn datacursormode_rejects_missing_explicit_figure_handle() {
    let _guard = setup_plot_tests();
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let err = datacursormode_builtin(None, vec![Value::Num(999.0), Value::String("on".into())])
        .unwrap_err();
    assert!(err.to_string().contains("figure handle does not exist"));
}

#[test]
fn datacursormode_extensions_are_independently_gated() {
    let _guard = setup_plot_tests();
    let figure = current_figure_handle().as_u32();
    let strict = crate::compatibility::push_runmat_extensions_enabled(false);

    let _output = crate::output_count::push_output_count(Some(1)).expect("output-count scope");
    let error = datacursormode_builtin(None, vec![Value::String("on".into())])
        .expect_err("status output gate");
    assert_eq!(
        error.identifier(),
        DATACURSOR_STATUS_OUTPUT_EXTENSION.error_identifier
    );
    drop(_output);

    let error = datacursormode_builtin(None, vec![Value::Int(IntValue::U32(figure))])
        .expect_err("numeric handle gate");
    assert_eq!(
        error.identifier(),
        DATACURSOR_NUMERIC_HANDLE_EXTENSION.error_identifier
    );

    let dcm = datacursormode_builtin(None, Vec::new()).unwrap();
    let error = set_data_cursor_object_properties(
        &dcm,
        &[Value::String("SnapToDataVertex".into()), Value::Num(1.0)],
        "set",
    )
    .expect_err("broad on/off alias gate");
    assert_eq!(
        error.identifier(),
        DATACURSOR_ONOFF_ALIASES_EXTENSION.error_identifier
    );
    drop(strict);
}

#[test]
fn datacursormode_exact_handle_and_official_property_contract() {
    let _guard = setup_plot_tests();
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let figure = ensure_current_figure().as_u32() as f64;
    assert!(datacursormode_builtin(None, vec![Value::Num(figure + 0.5)]).is_err());
    assert!(datacursormode_builtin(
        None,
        vec![Value::Tensor(
            runmat_value::Tensor::new(vec![figure, figure], vec![1, 2]).unwrap(),
        )]
    )
    .is_err());

    let dcm = datacursormode_builtin(None, vec![Value::Num(figure)]).unwrap();
    assert_eq!(
        get_data_cursor_object_property(&dcm, Some("Interpreter"), "get").unwrap(),
        Some(Value::String("tex".into()))
    );
    assert_eq!(
        get_data_cursor_object_property(&dcm, Some("Figure"), "get").unwrap(),
        Some(Value::Num(figure))
    );
    assert!(set_data_cursor_object_properties(
        &dcm,
        &[Value::String("Figure".into()), Value::Num(figure)],
        "set",
    )
    .is_err());
    assert!(set_data_cursor_object_properties(
        &dcm,
        &[
            Value::String("Interpreter".into()),
            Value::String("latex".into()),
        ],
        "set",
    )
    .is_ok());
}

#[test]
fn datacursormode_enable_accepts_scalar_logical_and_updatefcn_is_constrained() {
    let _guard = setup_plot_tests();
    let dcm = datacursormode_builtin(None, Vec::new()).unwrap();
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    for flag in [0, 1] {
        let logical =
            Value::LogicalArray(runmat_value::LogicalArray::new(vec![flag], vec![1, 1]).unwrap());
        assert!(set_data_cursor_object_properties(
            &dcm,
            &[Value::String("Enable".into()), logical],
            "set",
        )
        .is_ok());
    }

    assert_eq!(
        get_data_cursor_object_property(&dcm, Some("UpdateFcn"), "get").unwrap(),
        Some(empty_update_fcn())
    );
    assert!(set_data_cursor_object_properties(
        &dcm,
        &[Value::String("UpdateFcn".into()), Value::Num(1.0)],
        "set",
    )
    .is_err());
    let callback = Value::FunctionHandle("cursor_label".into());
    assert!(set_data_cursor_object_properties(
        &dcm,
        &[Value::String("UpdateFcn".into()), callback.clone()],
        "set",
    )
    .is_ok());
    assert_eq!(
        get_data_cursor_object_property(&dcm, Some("UpdateFcn"), "get").unwrap(),
        Some(callback)
    );
    assert!(set_data_cursor_object_properties(
        &dcm,
        &[Value::String("UpdateFcn".into()), empty_update_fcn()],
        "set",
    )
    .is_ok());
}

#[test]
fn datacursormode_parses_all_eight_integer_figure_aliases_exactly() {
    let _guard = setup_plot_tests();
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let figure = ensure_current_figure().as_u32();
    for value in [
        IntValue::I8(1),
        IntValue::I16(1),
        IntValue::I32(1),
        IntValue::I64(1),
        IntValue::U8(1),
        IntValue::U16(1),
        IntValue::U32(1),
        IntValue::U64(1),
    ] {
        assert_eq!(exact_handle_u64(&Value::Int(value)).unwrap(), 1);
    }
    assert!(matches!(
        datacursormode_builtin(None, vec![Value::Int(IntValue::U32(figure))]).unwrap(),
        Value::HandleObject(_)
    ));
    let error =
        datacursormode_builtin(None, vec![Value::Int(IntValue::U64(9_007_199_254_740_993))])
            .expect_err("large integer must not round into a handle");
    assert!(error.message().contains("too large"));
}

#[test]
fn datacursormode_rejects_registered_resident_handle_without_provider_access() {
    let _guard = setup_plot_tests();
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let handle = provider
            .upload(&runmat_accelerate_api::HostTensorView {
                data: &[1.0],
                shape: &[1, 1],
            })
            .unwrap();
        provider.reset_telemetry();
        let error = datacursormode_builtin(None, vec![Value::GpuTensor(handle.clone())])
            .expect_err("resident figure alias must reject");
        assert!(error.message().contains("numeric scalar"));
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
        let _ = handle.release();
    });
}

#[test]
fn datacursormode_integer_capabilities_cover_all_classes_and_resident_rejection() {
    assert_eq!(DATACURSORMODE_INTEGER_CAPABILITIES.len(), 3);
    assert_eq!(
        DATACURSORMODE_INTEGER_CAPABILITIES[0].inputs[0]
            .classes
            .len(),
        8
    );
    assert_eq!(
        DATACURSORMODE_INTEGER_CAPABILITIES[1].inputs[0]
            .classes
            .len(),
        8
    );
    assert!(DATACURSORMODE_INTEGER_CAPABILITIES[2].inputs[0]
        .classes
        .is_empty());

    let _guard = setup_plot_tests();
    let dcm = datacursormode_builtin(None, Vec::new()).unwrap();
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    for value in [
        IntValue::I8(1),
        IntValue::I16(1),
        IntValue::I32(1),
        IntValue::I64(1),
        IntValue::U8(1),
        IntValue::U16(1),
        IntValue::U32(1),
        IntValue::U64(1),
    ] {
        assert!(set_data_cursor_object_properties(
            &dcm,
            &[Value::String("Enable".into()), Value::Int(value)],
            "set",
        )
        .is_ok());
    }
}
