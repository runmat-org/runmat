use runmat_builtins::semantics::ticks::{ordered, possible_tick_shape, TickAction};
use runmat_value::NumericScalar;
use runmat_value::{Tensor, Value};

use super::op_common::axes_target::prepare_axes_call;
use super::state::{
    axis_display_bounds_snapshot_for_axes_for_property, axis_ticks_snapshot_for_axes_for_property,
    set_axis_ticks_for_axes_for_property,
};
use super::{plotting_error, plotting_error_with_source};
use crate::builtins::common::tensor;
use crate::BuiltinResult;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TickAxis {
    X,
    Y,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TickMode {
    Auto,
    Manual,
}

pub fn axis_ticks_builtin(
    runtime: Option<&crate::context::RuntimeContext>,
    builtin: &'static str,
    axis: TickAxis,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let (target, args) = prepare_axes_call(runtime, builtin, args.view())?;
    let invalid = || {
        plotting_error(
            builtin,
            format!("{builtin}: expected an increasing tick vector, auto, manual or mode"),
        )
    };
    let control = args.first();
    let action = match control {
        None => TickAction::Read,
        Some(value @ (Value::String(_) | Value::StringArray(_) | Value::CharArray(_))) => {
            let text = crate::builtins::common::validation::value_text_scalar_string(value)
                .ok_or_else(invalid)?;
            TickAction::parse(&text).ok_or_else(invalid)?
        }
        Some(_) => TickAction::Set,
    };
    let entry = runmat_builtins::builtin_catalog_entry_by_name(builtin).expect("registered ticks");
    let form = action
        .signature(entry, target.is_explicit())
        .ok_or_else(invalid)?;
    if form.inputs.len() != args.len() + usize::from(target.is_explicit()) {
        return Err(invalid());
    }
    match action {
        TickAction::Read => query_ticks(builtin, axis, &target.resolve(builtin)?),
        TickAction::ReadMode => query_mode(builtin, axis, &target.resolve(builtin)?),
        TickAction::Auto | TickAction::Manual => {
            super::op_common::axes_output::validate_setter_output(builtin)?;
            let (mode, text) = if action == TickAction::Auto {
                (TickMode::Auto, "auto")
            } else {
                (TickMode::Manual, "manual")
            };
            apply_mode(builtin, axis, &target.resolve(builtin)?, mode)?;
            Ok(Value::String(text.into()))
        }
        TickAction::Set => {
            let ticks = ticks_from_value(control.ok_or_else(invalid)?, builtin)?;
            super::op_common::axes_output::validate_setter_output(builtin)?;
            set_ticks(builtin, axis, &target.resolve(builtin)?, ticks.clone())?;
            Ok(tick_value(ticks))
        }
    }
}

fn query_ticks(
    builtin: &'static str,
    axis: TickAxis,
    target: &super::state::ResolvedAxesTarget,
) -> BuiltinResult<Value> {
    let ticks = {
        let (handle, axes_index) = target.coordinates();
        let property = target.authority();

        let (x_ticks, y_ticks) = axis_ticks_snapshot_for_axes_for_property(
            property, handle, axes_index,
        )
        .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))?;
        let bounds =
            axis_display_bounds_snapshot_for_axes_for_property(property, handle, axes_index)
                .map_err(|err| {
                    plotting_error_with_source(builtin, format!("{builtin}: {err}"), err)
                })?;
        match axis {
            TickAxis::X => ticks_or_auto(x_ticks.as_deref(), axis_bounds(bounds, axis)),
            TickAxis::Y => ticks_or_auto(y_ticks.as_deref(), axis_bounds(bounds, axis)),
        }
    };
    Ok(tick_value(ticks))
}

fn query_mode(
    builtin: &'static str,
    axis: TickAxis,
    target: &super::state::ResolvedAxesTarget,
) -> BuiltinResult<Value> {
    let manual = {
        let (handle, axes_index) = target.coordinates();
        let property = target.authority();

        let (x_ticks, y_ticks) = axis_ticks_snapshot_for_axes_for_property(
            property, handle, axes_index,
        )
        .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))?;
        match axis {
            TickAxis::X => x_ticks.is_some(),
            TickAxis::Y => y_ticks.is_some(),
        }
    };
    Ok(Value::String(if manual { "manual" } else { "auto" }.into()))
}

fn apply_mode(
    builtin: &'static str,
    axis: TickAxis,
    target: &super::state::ResolvedAxesTarget,
    mode: TickMode,
) -> BuiltinResult<()> {
    let current = match mode {
        TickMode::Auto => None,
        TickMode::Manual => {
            let (handle, axes_index) = target.coordinates();
            let property = target.authority();

            let (x_ticks, y_ticks) = axis_ticks_snapshot_for_axes_for_property(
                property, handle, axes_index,
            )
            .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))?;
            let bounds =
                axis_display_bounds_snapshot_for_axes_for_property(property, handle, axes_index)
                    .map_err(|err| {
                        plotting_error_with_source(builtin, format!("{builtin}: {err}"), err)
                    })?;
            Some(match axis {
                TickAxis::X => ticks_or_auto(x_ticks.as_deref(), axis_bounds(bounds, axis)),
                TickAxis::Y => ticks_or_auto(y_ticks.as_deref(), axis_bounds(bounds, axis)),
            })
        }
    };
    match current {
        Some(ticks) => set_ticks(builtin, axis, target, ticks),
        None => clear_ticks(builtin, axis, target),
    }
}

fn set_ticks(
    builtin: &'static str,
    axis: TickAxis,
    target: &super::state::ResolvedAxesTarget,
    ticks: Vec<f64>,
) -> BuiltinResult<()> {
    {
        let (handle, axes_index) = target.coordinates();
        let property = target.authority();

        let (x_ticks, y_ticks) = axis_ticks_snapshot_for_axes_for_property(
            property, handle, axes_index,
        )
        .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))?;
        let (x, y) = match axis {
            TickAxis::X => (Some(ticks.into()), y_ticks),
            TickAxis::Y => (x_ticks, Some(ticks.into())),
        };
        set_axis_ticks_for_axes_for_property(property, handle, axes_index, x, y)
            .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))
    }
}

fn clear_ticks(
    builtin: &'static str,
    axis: TickAxis,
    target: &super::state::ResolvedAxesTarget,
) -> BuiltinResult<()> {
    {
        let (handle, axes_index) = target.coordinates();
        let property = target.authority();

        let (x_ticks, y_ticks) = axis_ticks_snapshot_for_axes_for_property(
            property, handle, axes_index,
        )
        .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))?;
        let (x, y) = match axis {
            TickAxis::X => (None, y_ticks),
            TickAxis::Y => (x_ticks, None),
        };
        set_axis_ticks_for_axes_for_property(property, handle, axes_index, x, y)
            .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))
    }
}

pub(super) fn tick_tensor_from_value(
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<Tensor> {
    // A scalar numeric Value is a one-element tick vector. Use the canonical
    // checked conversion so native integers keep their exact storage until
    // the graphics boundary. Resident controls remain unsupported.
    match value {
        Value::Num(_) | Value::Int(_) => tensor::value_into_tensor_for(builtin, value.clone()),
        _ => Tensor::try_from(value),
    }
    .map_err(|e| plotting_error(builtin, format!("{builtin}: {e}")))
}

pub(super) fn ticks_from_value(value: &Value, builtin: &'static str) -> BuiltinResult<Vec<f64>> {
    if !matches!(value, Value::Num(_) | Value::Int(_) | Value::Tensor(_))
        || !possible_tick_shape(&crate::value_fact::value_fact(value).shape)
    {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: ticks must be a real numeric vector"),
        ));
    }
    let tensor = tick_tensor_from_value(value, builtin)?;
    let exact = (0..tensor.len())
        .map(|index| {
            tensor
                .numeric_value_at(index)
                .expect("validated tick storage")
        })
        .collect::<Vec<_>>();
    if exact
        .windows(2)
        .any(|pair| !numeric_scalar_strictly_less(pair[0], pair[1]))
    {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: tick values must be strictly increasing"),
        ));
    }
    let ticks = tensor::tensor_values_f64(&tensor);
    if ticks.iter().any(|value| !value.is_finite()) {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: tick values must be finite"),
        ));
    }
    if !ordered(ticks.iter().copied().map(Some)) {
        return Err(plotting_error(
            builtin,
            format!(
                "{builtin}: tick values must remain distinct in the graphics coordinate domain"
            ),
        ));
    }
    Ok(ticks)
}

fn numeric_scalar_strictly_less(lo: NumericScalar, hi: NumericScalar) -> bool {
    match (lo, hi) {
        (NumericScalar::F64(lo), NumericScalar::F64(hi)) => lo < hi,
        (NumericScalar::F32(lo), NumericScalar::F32(hi)) => lo < hi,
        (NumericScalar::I8(lo), NumericScalar::I8(hi)) => lo < hi,
        (NumericScalar::I16(lo), NumericScalar::I16(hi)) => lo < hi,
        (NumericScalar::I32(lo), NumericScalar::I32(hi)) => lo < hi,
        (NumericScalar::I64(lo), NumericScalar::I64(hi)) => lo < hi,
        (NumericScalar::U8(lo), NumericScalar::U8(hi)) => lo < hi,
        (NumericScalar::U16(lo), NumericScalar::U16(hi)) => lo < hi,
        (NumericScalar::U32(lo), NumericScalar::U32(hi)) => lo < hi,
        (NumericScalar::U64(lo), NumericScalar::U64(hi)) => lo < hi,
        _ => lo.materialize_f64() < hi.materialize_f64(),
    }
}

fn axis_bounds(bounds: Option<(f64, f64, f64, f64)>, axis: TickAxis) -> Option<(f64, f64)> {
    bounds.map(|(x_min, x_max, y_min, y_max)| match axis {
        TickAxis::X => (x_min, x_max),
        TickAxis::Y => (y_min, y_max),
    })
}

fn ticks_or_auto(explicit: Option<&[f64]>, bounds: Option<(f64, f64)>) -> Vec<f64> {
    if let Some(ticks) = explicit {
        return ticks.to_vec();
    }
    let (lo, hi) = bounds.unwrap_or((-1.0, 1.0));
    runmat_plot::core::plot_utils::generate_major_ticks(lo, hi)
}

fn tick_value(data: Vec<f64>) -> Value {
    let len = data.len();
    Value::Tensor(Tensor::new(data, vec![1, len]).expect("tick row vector"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::IntegerStorage;

    #[test]
    fn wide_integer_ticks_compare_exactly_then_reject_graphics_collapse() {
        let base = 1_u64 << 63;
        let value = Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(vec![base, base + 1]), vec![1, 2])
                .expect("wide ticks"),
        );
        let error = ticks_from_value(&value, "xticks").expect_err("graphics collapse");
        assert!(error.message().contains("graphics coordinate domain"));
    }

    #[test]
    fn integer_ticks_reject_native_ordering_failure() {
        let value = Value::Tensor(
            Tensor::new_integer(IntegerStorage::I64(vec![3, 2]), vec![1, 2])
                .expect("ordered ticks"),
        );
        let error = ticks_from_value(&value, "yticks").expect_err("ordering failure");
        assert!(error.message().contains("strictly increasing"));
    }

    #[test]
    fn registered_tick_positions_cover_each_signature_and_reject_invalid_updates() {
        use crate::builtins::plotting::{
            clear_figure, gca, reset_hold_state_for_run, set,
            tests::{ensure_plot_test_env, lock_plot_registry},
        };
        use crate::value_fact::value_fact;
        use futures::executor::block_on;
        use runmat_builtins::{
            builtin_catalog_entry_by_name, infer_catalog_call, semantics::ticks::candidates,
        };
        use runmat_types::{
            CallRequest, LiteralContext, LiteralValue as L, OutputSelection, RequestedOutputCount,
        };
        let _guard = lock_plot_registry();
        ensure_plot_test_env();
        reset_hold_state_for_run();
        let _ = clear_figure(None);
        let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
        let axes = gca::gca_builtin(vec![]).unwrap();
        for (name, property) in [("xticks", "XTick"), ("yticks", "YTick")] {
            let entry = builtin_catalog_entry_by_name(name).unwrap();
            let mut covered = std::collections::BTreeSet::new();
            for explicit in [false, true] {
                let mut compare = |input: Option<(Value, L)>,
                                   action: Option<TickAction>,
                                   expected: Option<Value>| {
                    let mut args = vec![];
                    let mut literals = vec![];
                    if explicit {
                        args.push(axes.clone());
                        literals.push(L::Unknown);
                    }
                    if let Some((value, literal)) = input {
                        args.push(value);
                        literals.push(literal);
                    }
                    for outputs in 0..=2 {
                        let call = CallRequest {
                            arguments: args.iter().map(value_fact).collect(),
                            literals: LiteralContext::new(literals.clone()),
                            outputs: OutputSelection::new(RequestedOutputCount::Exactly(outputs)),
                        };
                        let forms = candidates(entry, &call.arguments, &call.literals)
                            .map(|s| s.label)
                            .collect::<Vec<_>>();
                        if let Some(action) = action {
                            let label = action.signature(entry, explicit).unwrap().label;
                            assert!(forms.contains(&label), "{label} {forms:?}");
                            covered.insert(label);
                        } else {
                            assert!(forms.is_empty(), "{name} {forms:?} {args:?}");
                        }
                        let inferred = infer_catalog_call(entry, &call);
                        let result = block_on(crate::call_builtin_sequence_async_with_outputs(
                            name, &args, outputs,
                        ));
                        let ok = action.is_some() && outputs <= 1;
                        assert_eq!(
                            inferred.diagnostics.is_empty(),
                            ok,
                            "{name} {args:?} {outputs}"
                        );
                        assert_eq!(
                            result.is_ok(),
                            ok,
                            "{name} {args:?} {outputs} {:?}",
                            result.as_ref().err()
                        );
                        if ok && outputs == 1 {
                            let result = result.unwrap();
                            let value = result.value().iter().next().unwrap();
                            assert_eq!(Some(value), expected.as_ref());
                            let fact = value_fact(value);
                            assert_eq!(fact.kind, inferred.outputs[0].kind);
                            if let Some(dims) = inferred.outputs[0].shape.known_dims() {
                                let actual = fact.shape.known_dims().unwrap();
                                assert_eq!(dims.len(), actual.len());
                                for (d, a) in dims.iter().zip(actual.iter()) {
                                    if d.is_some() {
                                        assert_eq!(d, a);
                                    }
                                }
                            }
                        }
                    }
                };
                let text = |s: &str| Some((Value::from(s), L::String(s.into())));
                compare(
                    text("auto"),
                    Some(TickAction::Auto),
                    Some(Value::from("auto")),
                );
                compare(
                    text("mode"),
                    Some(TickAction::ReadMode),
                    Some(Value::from("auto")),
                );
                compare(
                    text("manual"),
                    Some(TickAction::Manual),
                    Some(Value::from("manual")),
                );
                compare(
                    text("mode"),
                    Some(TickAction::ReadMode),
                    Some(Value::from("manual")),
                );
                compare(
                    Some((
                        Value::Tensor(Tensor::new(vec![], vec![0, 0]).unwrap()),
                        L::Empty,
                    )),
                    Some(TickAction::Set),
                    Some(tick_value(vec![])),
                );
                let valid = vec![-1., 0., 2.];
                compare(
                    Some((
                        Value::Tensor(Tensor::new(valid.clone(), vec![3, 1]).unwrap()),
                        L::Vector(valid.iter().copied().map(L::Number).collect()),
                    )),
                    Some(TickAction::Set),
                    Some(tick_value(valid.clone())),
                );
                compare(text("other"), None, None);
                for (data, shape) in [
                    (vec![1., 1.], vec![1, 2]),
                    (vec![2., 1.], vec![2, 1]),
                    (vec![0., f64::INFINITY], vec![1, 2]),
                    (vec![1., 2., 3., 4.], vec![2, 2]),
                ] {
                    let literal = L::Vector(data.iter().copied().map(L::Number).collect());
                    let value = Value::Tensor(Tensor::new(data, shape).unwrap());
                    compare(Some((value.clone(), literal)), None, None);
                    assert!(
                        set::set_builtin(vec![axes.clone(), Value::from(property), value]).is_err()
                    );
                }
                compare(None, Some(TickAction::Read), Some(tick_value(valid)));
            }
            assert_eq!(covered.len(), entry.descriptor.signatures.len());
        }
    }
}
