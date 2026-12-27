//! Per-axes hold policy through the shared graphics state.
use super::op_common::axes_target::{prepare_axes_call, PreparedAxesTarget};
use super::op_common::cmd_parsing::parse_hold_mode;
use super::state::{set_hold_for_axes_target, HoldMode};
use runmat_builtins::{HOLD_DESCRIPTOR, HOLD_ERROR_TOO_MANY_OUTPUTS};
use runmat_value::Value;
#[runmat_macros::runtime_builtin(
    name = "ishold",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::hold"
)]
pub fn ishold_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    use runmat_builtins::{ISHOLD_DESCRIPTOR, ISHOLD_OUTPUT_ERROR};
    crate::output_count::validate_fixed_outputs(
        &ISHOLD_DESCRIPTOR,
        &ISHOLD_OUTPUT_ERROR,
        "ishold",
    )?;
    let (target, rest) = prepare_axes_call(runtime.as_ref(), "ishold", args.view())?;
    if !rest.is_empty() || !ISHOLD_DESCRIPTOR.accepts_input_count(args.len()) {
        return Err(super::plotting_error(
            "ishold",
            "expected one optional axes handle",
        ));
    }
    let target = target.resolve("ishold")?;
    super::state::hold_for_axes_target(&target)
        .map(Value::Bool)
        .map_err(|source| super::plotting_error_with_source("ishold", source.to_string(), source))
}

#[runmat_macros::runtime_builtin(
    name = "hold",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::hold"
)]
pub fn hold_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &HOLD_DESCRIPTOR,
        &HOLD_ERROR_TOO_MANY_OUTPUTS,
        "hold",
    )?;
    hold_state(runtime.as_ref(), args).map_err(|mut error| {
        if error.identifier.is_none() {
            error.identifier = Some("RunMat:hold:InvalidArgument".into());
        }
        error.context = error.context.with_builtin("hold");
        error
    })
}

fn hold_state(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    let (axes_target, rest) =
        if args.len() == 1 && !matches!(args.first(), Some(Value::HandleObject(_))) {
            (PreparedAxesTarget::current(runtime), args.view())
        } else {
            prepare_axes_call(runtime, "hold", args.view())?
        };
    let mode = match rest.len() {
        0 => HoldMode::Toggle,
        1 => parse_hold_mode(&rest[0])?,
        _ => {
            return Err(crate::builtins::plotting::plotting_error(
                "hold",
                "hold: expected an optional axes handle followed by an optional mode",
            ))
        }
    };
    let target = axes_target.resolve("hold")?;
    set_hold_for_axes_target(&target, mode)
        .map_err(|source| super::plotting_error_with_source("hold", source.to_string(), source))?;
    Ok(Value::output_list(Vec::new()))
}

#[cfg(test)]
pub(crate) fn hold_builtin_source(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    hold_builtin(
        None,
        crate::call::BuiltinArguments::from_borrowed(&args, None)?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hold_descriptor_signatures_cover_core_forms() {
        let labels: Vec<&str> = HOLD_DESCRIPTOR
            .signatures
            .iter()
            .map(|sig| sig.label)
            .collect();
        assert!(labels.contains(&"hold()"));
        assert!(labels.contains(&"hold(mode)"));
        assert!(HOLD_DESCRIPTOR
            .signatures
            .iter()
            .all(|signature| signature.outputs.is_empty()));
    }

    #[test]
    fn hold_toggle_and_explicit_modes_work() {
        let _lock = crate::builtins::plotting::tests::lock_plot_registry();
        let _ = hold_builtin_source(Vec::new()).unwrap();
        assert_eq!(
            hold_builtin_source(vec![Value::String("on".into())]).unwrap(),
            Value::output_list(Vec::new())
        );
        assert_eq!(
            hold_builtin_source(vec![Value::String("off".into())]).unwrap(),
            Value::output_list(Vec::new())
        );
        assert!(hold_builtin_source(vec![Value::from("on"), Value::from("off")]).is_err());
    }

    #[test]
    fn hold_typed_integer_state_is_exact_in_compatibility_mode() {
        let _lock = crate::builtins::plotting::tests::lock_plot_registry();
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        assert!(hold_builtin_source(vec![Value::Int(runmat_value::IntValue::U8(1))]).is_ok());
        assert!(hold_builtin_source(vec![Value::Int(runmat_value::IntValue::I64(0))]).is_ok());
    }

    #[test]
    fn hold_output_admission_precedes_state_creation_and_invalid_mode_preserves_state() {
        use crate::builtins::plotting::state;
        let _lock = crate::builtins::plotting::tests::lock_plot_registry();
        state::reset_plot_state();
        {
            let _outputs =
                crate::output_count::push_output_count(Some(1)).expect("output-count scope");
            assert_eq!(
                hold_builtin_source(vec![]).unwrap_err().identifier(),
                Some("RunMat:hold:TooManyOutputs")
            );
            assert!(state::current_figure_handle_if_exists().is_none());
        }
        let _outputs = crate::output_count::push_output_count(Some(0)).expect("output-count scope");
        hold_builtin_source(vec![Value::from("on")]).unwrap();
        assert!(state::current_hold_enabled());
        for value in [
            Value::from("toggle"),
            Value::Num(0.5),
            Value::Int(runmat_value::IntValue::U64(u64::MAX)),
        ] {
            assert_eq!(
                hold_builtin_source(vec![value]).unwrap_err().identifier(),
                Some("RunMat:hold:InvalidArgument")
            );
            assert!(state::current_hold_enabled());
        }
        hold_builtin_source(vec![Value::from("")]).unwrap();
        assert!(!state::current_hold_enabled());
        hold_builtin_source(vec![]).unwrap();
        assert!(state::current_hold_enabled());
    }

    #[test]
    fn hold_explicit_target_is_axes_local() {
        use crate::builtins::plotting::state;
        let _lock = crate::builtins::plotting::tests::lock_plot_registry();
        state::reset_plot_state();
        let first = state::current_axes_state();
        // An unclaimed, empty first axes is reused by the next creation.
        let _receiver = state::axes_graphics_receiver(first.handle, first.active_index)
            .unwrap()
            .expect("first axes");
        let (_, second) = state::create_axes_for_figure(Some(first.handle)).unwrap();
        assert_ne!(first.active_index, second);
        state::select_axes_for_figure(first.handle, second).unwrap();
        hold_builtin_source(vec![
            Value::Num(state::encode_axes_handle(first.handle, first.active_index)),
            Value::from("all"),
        ])
        .unwrap();
        assert_eq!(state::current_axes_state().active_index, second);
        assert!(!state::current_hold_enabled());
        let query = |args: &[Value]| {
            ishold_builtin(
                None,
                crate::call::BuiltinArguments::from_borrowed(args, None).unwrap(),
            )
        };
        assert!(matches!(query(&[]), Ok(Value::Bool(false))));
        let handle = Value::Num(state::encode_axes_handle(first.handle, first.active_index));
        assert!(matches!(query(&[handle]), Ok(Value::Bool(true))));
        assert!(query(&[Value::from("on")]).is_err());
        assert_eq!(state::current_axes_state().active_index, second);
        hold_builtin_source(vec![Value::Bool(true)]).unwrap();
        state::select_axes_for_figure(first.handle, first.active_index).unwrap();
        assert!(state::current_hold_enabled());
    }
}
