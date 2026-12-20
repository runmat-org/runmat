fn pan_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    arguments: Vec<Value>,
) -> BuiltinResult<Value> {
    let arguments = crate::call::BuiltinArguments::from_borrowed(&arguments, runtime.as_ref())?;
    super::pan_builtin(runtime, arguments)
}

use super::*;
use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::set::set_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{clear_figure, current_figure_handle, reset_hold_state_for_run};

fn make_pan(args: Vec<Value>) -> BuiltinResult<Value> {
    pan_builtin(None, args)
}

fn make_zoom(args: Vec<Value>) -> BuiltinResult<Value> {
    crate::builtins::plotting::zoom::zoom_builtin(
        None,
        crate::call::BuiltinArguments::from_borrowed(&args, None)?,
    )
}

fn make_data_cursor(args: Vec<Value>) -> BuiltinResult<Value> {
    crate::builtins::plotting::datacursormode::datacursormode_builtin(
        None,
        crate::call::BuiltinArguments::from_borrowed(&args, None)?,
    )
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn mode_properties_are_figure_owned_and_old_mode_objects_cannot_retarget_reused_figures() {
    type Constructor = fn(Vec<Value>) -> BuiltinResult<Value>;
    let cases: [(Constructor, &str, &str, Value); 3] = [
        (
            make_pan,
            "ActionPreCallback",
            "UIContextMenu",
            Value::Int(runmat_value::IntValue::U64(u64::MAX)),
        ),
        (
            make_zoom,
            "ActionPostCallback",
            "ContextMenu",
            Value::Int(runmat_value::IntValue::I64(i64::MIN)),
        ),
        (
            make_data_cursor,
            "UpdateFcn",
            "Interpreter",
            Value::String("latex".into()),
        ),
    ];
    for (make, callback_property, metadata_property, metadata) in cases {
        let _guard = lock_plot_registry();
        ensure_plot_test_env();
        super::super::state::reset_plot_state();
        runmat_gc::gc_test_context(|| {
            let first =
                crate::execution::RootedValue::new(make(Vec::new()).expect("first mode handle"))
                    .unwrap();
            let callback = Value::FunctionHandle("retained_original_callback".into());
            set_builtin(vec![
                first.value().clone(),
                Value::String(callback_property.into()),
                callback.clone(),
                Value::String(metadata_property.into()),
                metadata.clone(),
            ])
            .expect("store figure behavior");
            let second = crate::execution::RootedValue::new(
                make(Vec::new()).expect("independent mode handle"),
            )
            .unwrap();
            assert_eq!(
                get_builtin(vec![
                    second.value().clone(),
                    Value::String(callback_property.into())
                ])
                .unwrap(),
                callback
            );
            assert_eq!(
                get_builtin(vec![
                    second.value().clone(),
                    Value::String(metadata_property.into())
                ])
                .unwrap(),
                metadata
            );
            let replacement = Value::FunctionHandle("replacement_callback".into());
            set_builtin(vec![
                second.value().clone(),
                Value::String(callback_property.into()),
                replacement.clone(),
            ])
            .unwrap();
            assert_eq!(
                get_builtin(vec![
                    first.value().clone(),
                    Value::String(callback_property.into())
                ])
                .unwrap(),
                replacement
            );
            let empty = Value::Tensor(runmat_value::Tensor::new(Vec::new(), vec![0, 0]).unwrap());
            set_builtin(vec![
                first.value().clone(),
                Value::String(callback_property.into()),
                empty.clone(),
            ])
            .unwrap();
            assert_eq!(
                get_builtin(vec![
                    second.value().clone(),
                    Value::String(callback_property.into())
                ])
                .unwrap(),
                empty
            );
            let old = current_figure_handle();
            super::super::state::close_figure(Some(old)).unwrap();
            let fresh = crate::execution::RootedValue::new(
                make(Vec::new()).expect("replacement figure and mode handle"),
            )
            .unwrap();
            assert_eq!(
                current_figure_handle(),
                old,
                "exercise ordinary reused default coordinate"
            );
            assert!(get_builtin(vec![
                first.value().clone(),
                Value::String(callback_property.into())
            ])
            .is_err());
            assert!(
                get_builtin(vec![second.value().clone(), Value::String("Enable".into())]).is_err()
            );
            assert!(
                get_builtin(vec![fresh.value().clone(), Value::String("Enable".into())]).is_ok()
            );
        });
    }
}

fn setup_plot_tests() -> crate::builtins::plotting::state::PlotTestLockGuard {
    let guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    guard
}

#[test]
fn pan_option_and_object_track_live_state() {
    let _guard = setup_plot_tests();
    pan_builtin(None, vec![Value::String("xon".into())]).unwrap();
    let p = pan_builtin(None, Vec::new()).unwrap();
    assert_eq!(
        get_builtin(vec![p.clone(), Value::String("Enable".into())]).unwrap(),
        Value::String("on".into())
    );
    assert_eq!(
        get_builtin(vec![p.clone(), Value::String("Motion".into())]).unwrap(),
        Value::String("horizontal".into())
    );

    set_builtin(vec![
        p.clone(),
        Value::String("Motion".into()),
        Value::String("vertical".into()),
        Value::String("Enable".into()),
        Value::String("off".into()),
    ])
    .unwrap();
    assert_eq!(
        get_builtin(vec![p, Value::String("Enable".into())]).unwrap(),
        Value::String("off".into())
    );
}

#[test]
fn pan_figure_handle_returns_object() {
    let _guard = setup_plot_tests();
    pan_builtin(None, vec![Value::String("off".into())]).unwrap();
    let figure = current_figure_handle().as_u32() as f64;
    let p = pan_builtin(None, vec![Value::Num(figure)]).unwrap();
    assert!(matches!(p, Value::HandleObject(_)));
}

#[test]
fn pan_rejects_missing_explicit_figure_handle() {
    let _guard = setup_plot_tests();
    let err = pan_builtin(None, vec![Value::Num(999.0)]).unwrap_err();
    assert!(err.to_string().contains("figure handle does not exist"));
}

#[test]
fn pan_enable_accepts_zero_and_one_from_every_integer_class() {
    let _guard = setup_plot_tests();
    let p = pan_builtin(None, Vec::new()).expect("pan object");
    for (enabled, disabled) in [
        (runmat_value::IntValue::I8(1), runmat_value::IntValue::I8(0)),
        (
            runmat_value::IntValue::I16(1),
            runmat_value::IntValue::I16(0),
        ),
        (
            runmat_value::IntValue::I32(1),
            runmat_value::IntValue::I32(0),
        ),
        (
            runmat_value::IntValue::I64(1),
            runmat_value::IntValue::I64(0),
        ),
        (runmat_value::IntValue::U8(1), runmat_value::IntValue::U8(0)),
        (
            runmat_value::IntValue::U16(1),
            runmat_value::IntValue::U16(0),
        ),
        (
            runmat_value::IntValue::U32(1),
            runmat_value::IntValue::U32(0),
        ),
        (
            runmat_value::IntValue::U64(1),
            runmat_value::IntValue::U64(0),
        ),
    ] {
        set_builtin(vec![
            p.clone(),
            Value::String("Enable".into()),
            Value::Int(enabled),
        ])
        .expect("enable pan");
        assert_eq!(
            get_builtin(vec![p.clone(), Value::String("Enable".into())]).unwrap(),
            Value::String("on".into())
        );
        set_builtin(vec![
            p.clone(),
            Value::String("Enable".into()),
            Value::Int(disabled),
        ])
        .expect("disable pan");
        assert_eq!(
            get_builtin(vec![p.clone(), Value::String("Enable".into())]).unwrap(),
            Value::String("off".into())
        );
    }
}

#[test]
fn pan_typed_target_is_gated_before_handle_resolution() {
    let _guard = setup_plot_tests();
    let figure = current_figure_handle().as_u32();
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let error = pan_builtin(None, vec![Value::Int(runmat_value::IntValue::U32(figure))])
        .expect_err("typed target must be gated");

    assert_eq!(
        error.identifier(),
        Some("RunMat:compatibility:PanIntegerGraphicsTargetExtension")
    );
}
