use super::properties::tick_labels_from_value as labels_from_value;
use runmat_builtins::semantics::ticks::TickAction;
use runmat_value::{CellArray, CharArray, Value};

use super::axis_ticks::TickAxis;
use super::op_common::axes_target::prepare_axes_call;
use super::state::{
    axis_display_bounds_snapshot_for_axes_for_property,
    axis_tick_formats_snapshot_for_axes_for_property,
    axis_tick_labels_snapshot_for_axes_for_property, axis_ticks_snapshot_for_axes_for_property,
    set_axis_tick_labels_for_axes_for_property, set_axis_ticks_for_axes_for_property,
};
use super::{plotting_error, plotting_error_with_source};

use crate::BuiltinResult;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TickLabelMode {
    Auto,
    Manual,
}

pub fn axis_tick_labels_builtin(
    runtime: Option<&crate::context::RuntimeContext>,
    builtin: &'static str,
    axis: TickAxis,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let (target, args) = prepare_axes_call(runtime, builtin, args.view())?;
    let invalid = || {
        plotting_error(
            builtin,
            format!("{builtin}: expected zero or one tick-label argument"),
        )
    };
    let control = args.first();
    let action = match control {
        None => TickAction::Read,
        Some(value) => value_as_string(value)
            .map_err(|source| plotting_error_with_source(builtin, source.to_string(), source))?
            .as_deref()
            .and_then(TickAction::parse)
            .unwrap_or(TickAction::Set),
    };
    let entry =
        runmat_builtins::builtin_catalog_entry_by_name(builtin).expect("registered tick labels");
    let form = action
        .signature(entry, target.is_explicit())
        .ok_or_else(invalid)?;
    if form.inputs.len() != args.len() + usize::from(target.is_explicit()) {
        return Err(invalid());
    }
    match action {
        TickAction::Read => query_labels(builtin, axis, &target.resolve(builtin)?),
        TickAction::ReadMode => query_mode(builtin, axis, &target.resolve(builtin)?),
        TickAction::Auto | TickAction::Manual => {
            super::op_common::axes_output::validate_setter_output(builtin)?;
            let (mode, text) = if action == TickAction::Auto {
                (TickLabelMode::Auto, "auto")
            } else {
                (TickLabelMode::Manual, "manual")
            };
            apply_mode(builtin, axis, &target.resolve(builtin)?, mode)?;
            Ok(Value::String(text.into()))
        }
        TickAction::Set => {
            let labels = labels_from_value(control.ok_or_else(invalid)?, builtin)?;
            super::op_common::axes_output::validate_setter_output(builtin)?;
            Ok(label_value(set_labels(
                builtin,
                axis,
                &target.resolve(builtin)?,
                labels,
            )?))
        }
    }
}

fn query_labels(
    builtin: &'static str,
    axis: TickAxis,
    target: &super::state::ResolvedAxesTarget,
) -> BuiltinResult<Value> {
    Ok(label_value(current_labels(builtin, axis, target)?))
}

fn query_mode(
    builtin: &'static str,
    axis: TickAxis,
    target: &super::state::ResolvedAxesTarget,
) -> BuiltinResult<Value> {
    let manual = {
        let (handle, axes_index) = target.coordinates();
        let property = target.authority();

        let (x_labels, y_labels) = axis_tick_labels_snapshot_for_axes_for_property(
            property, handle, axes_index,
        )
        .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))?;
        match axis {
            TickAxis::X => x_labels.is_some(),
            TickAxis::Y => y_labels.is_some(),
        }
    };
    Ok(Value::String(if manual { "manual" } else { "auto" }.into()))
}

fn apply_mode(
    builtin: &'static str,
    axis: TickAxis,
    target: &super::state::ResolvedAxesTarget,
    mode: TickLabelMode,
) -> BuiltinResult<()> {
    match mode {
        TickLabelMode::Auto => clear_labels(builtin, axis, target),
        TickLabelMode::Manual => {
            let labels = current_labels(builtin, axis, target)?;
            set_labels(builtin, axis, target, labels)?;
            Ok(())
        }
    }
}

fn current_labels(
    builtin: &'static str,
    axis: TickAxis,
    target: &super::state::ResolvedAxesTarget,
) -> BuiltinResult<Vec<String>> {
    let explicit = {
        let (handle, axes_index) = target.coordinates();
        let property = target.authority();

        let (x_labels, y_labels) = axis_tick_labels_snapshot_for_axes_for_property(
            property, handle, axes_index,
        )
        .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))?;
        match axis {
            TickAxis::X => x_labels,
            TickAxis::Y => y_labels,
        }
    };
    if let Some(labels) = explicit {
        return Ok(labels.to_vec());
    }
    let format = current_format(builtin, axis, target)?;
    let formatter = runmat_plot::core::plot_utils::TickLabelFormatter::new(format.as_deref());
    Ok(current_ticks(builtin, axis, target)?
        .into_iter()
        .map(|tick| formatter.format(tick))
        .collect())
}

fn current_format(
    builtin: &'static str,
    axis: TickAxis,
    target: &super::state::ResolvedAxesTarget,
) -> BuiltinResult<Option<String>> {
    let (handle, axes_index) = target.coordinates();
    let formats =
        axis_tick_formats_snapshot_for_axes_for_property(target.authority(), handle, axes_index)
            .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))?;
    Ok(match axis {
        TickAxis::X => formats.0,
        TickAxis::Y => formats.1,
    })
}

fn current_ticks(
    builtin: &'static str,
    axis: TickAxis,
    target: &super::state::ResolvedAxesTarget,
) -> BuiltinResult<Vec<f64>> {
    let (ticks, bounds) = {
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
        (
            axis_ticks(axis, x_ticks, y_ticks),
            axis_bounds(bounds, axis),
        )
    };
    Ok(
        runmat_plot::plots::figure::numeric_ticks_for_readback(ticks.as_deref(), bounds)
            .into_owned(),
    )
}

fn axis_ticks(
    axis: TickAxis,
    x_ticks: Option<runmat_plot::plots::figure::AxisTickValues>,
    y_ticks: Option<runmat_plot::plots::figure::AxisTickValues>,
) -> Option<runmat_plot::plots::figure::AxisTickValues> {
    match axis {
        TickAxis::X => x_ticks,
        TickAxis::Y => y_ticks,
    }
}

fn axis_bounds(bounds: Option<(f64, f64, f64, f64)>, axis: TickAxis) -> Option<(f64, f64)> {
    bounds.map(|(x_min, x_max, y_min, y_max)| match axis {
        TickAxis::X => (x_min, x_max),
        TickAxis::Y => (y_min, y_max),
    })
}

fn set_labels(
    builtin: &'static str,
    axis: TickAxis,
    target: &super::state::ResolvedAxesTarget,
    labels: Vec<String>,
) -> BuiltinResult<Vec<String>> {
    let ticks = current_ticks(builtin, axis, target)?;
    let labels = labels_padded_to_ticks(labels, ticks.len());
    {
        let (handle, axes_index) = target.coordinates();
        let property = target.authority();

        let stored_labels = labels.clone();
        let (x_labels, y_labels) = axis_tick_labels_snapshot_for_axes_for_property(
            property, handle, axes_index,
        )
        .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))?;
        let (x_ticks, y_ticks) = axis_ticks_snapshot_for_axes_for_property(
            property, handle, axes_index,
        )
        .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))?;
        let (labels_x, labels_y) = match axis {
            TickAxis::X => (Some(labels.into()), y_labels),
            TickAxis::Y => (x_labels, Some(labels.into())),
        };
        let (ticks_x, ticks_y) = match axis {
            TickAxis::X => (Some(ticks.into()), y_ticks),
            TickAxis::Y => (x_ticks, Some(ticks.into())),
        };
        set_axis_ticks_for_axes_for_property(property, handle, axes_index, ticks_x, ticks_y)
            .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))?;
        set_axis_tick_labels_for_axes_for_property(
            property, handle, axes_index, labels_x, labels_y,
        )
        .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))?;
        Ok(stored_labels)
    }
}

fn clear_labels(
    builtin: &'static str,
    axis: TickAxis,
    target: &super::state::ResolvedAxesTarget,
) -> BuiltinResult<()> {
    {
        let (handle, axes_index) = target.coordinates();
        let property = target.authority();

        let (x_labels, y_labels) = axis_tick_labels_snapshot_for_axes_for_property(
            property, handle, axes_index,
        )
        .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))?;
        let (x, y) = match axis {
            TickAxis::X => (None, y_labels),
            TickAxis::Y => (x_labels, None),
        };
        set_axis_tick_labels_for_axes_for_property(property, handle, axes_index, x, y)
            .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))
    }
}

fn labels_padded_to_ticks(mut labels: Vec<String>, tick_count: usize) -> Vec<String> {
    if labels.len() < tick_count {
        labels.resize(tick_count, String::new());
    }
    labels
}

fn label_value(labels: Vec<String>) -> Value {
    let values = labels
        .iter()
        .map(|label| Value::CharArray(CharArray::new_row(label)))
        .collect::<Vec<_>>();
    Value::Cell(CellArray::new(values, 1, labels.len()).expect("valid tick-label cell array"))
}

fn value_as_string(value: &Value) -> Result<Option<String>, runmat_value::Utf16DecodeError> {
    Ok(match value {
        Value::String(runmat_value::StringElement::Text(s)) => Some(s.as_str().to_owned()),
        Value::CharArray(chars)
            if chars.rows == 1 && chars.shape().iter().skip(2).all(|&d| d == 1) =>
        {
            Some(runmat_value::decode_utf16_code_units(chars.data())?)
        }
        _ => None,
    })
}

#[cfg(test)]
pub(crate) fn label_cell_texts(value: &Value) -> Vec<String> {
    let Value::Cell(cell) = value else {
        panic!("expected cell labels, got {value:?}");
    };
    cell.data()
        .iter()
        .map(|entry| match entry {
            Value::CharArray(chars) => runmat_value::decode_utf16_code_units(chars.data())
                .expect("fixture label is well-formed UTF-16"),
            other => panic!("expected char label, got {other:?}"),
        })
        .collect()
}

#[cfg(test)]
pub(crate) fn tensor(data: Vec<f64>) -> Value {
    let len = data.len();
    Value::Tensor(runmat_value::Tensor::new(data, vec![1, len]).expect("tick label test row"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::{IntegerStorage, Tensor};

    #[test]
    fn tick_label_parser_accepts_empty_typed_integer_tensor_without_mirror() {
        let empty =
            Tensor::new_integer(IntegerStorage::U16(Vec::new()), vec![0, 0]).expect("empty");

        assert_eq!(
            labels_from_value(&Value::Tensor(empty), "xticklabels").expect("labels"),
            Vec::<String>::new()
        );
    }

    #[test]
    fn tick_labels_bind_all_forms_and_preserve_category_observations() {
        use crate::builtins::plotting::{
            clear_figure, gca, reset_hold_state_for_run, set,
            tests::{ensure_plot_test_env, lock_plot_registry},
        };
        use crate::value_fact::value_fact;
        use futures::executor::block_on;
        use runmat_builtins::{
            builtin_catalog_entry_by_name, infer_catalog_call, semantics::ticks::label_candidates,
        };
        use runmat_types::{
            CallRequest, LiteralContext, LiteralValue as L, OutputSelection, RequestedOutputCount,
            ValueKindFact,
        };
        use runmat_value::{StringArray, StringElement};
        let _guard = lock_plot_registry();
        ensure_plot_test_env();
        reset_hold_state_for_run();
        let _ = clear_figure(None);
        let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
        let axes = gca::gca_builtin(vec![]).unwrap();
        let labels = Value::StringArray(
            StringArray::from_elements_unbounded(
                vec!["B".into(), StringElement::Missing, "A".into(), "B".into()],
                vec![4, 1],
            )
            .unwrap(),
        );
        let categorical = crate::builtins::table::categorical_from_args(
            crate::call::FunctionArgumentView::from_slice(&[labels]),
        )
        .unwrap();
        let values = label_value(["B", "<undefined>", "A", "B"].map(String::from).into());
        for (name, property, tick) in [
            ("xticklabels", "XTickLabel", "XTick"),
            ("yticklabels", "YTickLabel", "YTick"),
        ] {
            set::set_builtin(vec![
                axes.clone(),
                Value::from(tick),
                tensor(vec![0., 1., 2., 3.]),
            ])
            .unwrap();
            let entry = builtin_catalog_entry_by_name(name).unwrap();
            let mut covered = std::collections::BTreeSet::new();
            for explicit in [false, true] {
                let mut check = |control: Option<(Value, L)>,
                                 action: Option<TickAction>,
                                 expected: Option<Value>| {
                    let mut args = vec![];
                    let mut literals = vec![];
                    if explicit {
                        args.push(axes.clone());
                        literals.push(L::Unknown);
                    }
                    if let Some((value, literal)) = control {
                        args.push(value);
                        literals.push(literal);
                    }
                    for outputs in 0..=2 {
                        let call = CallRequest {
                            arguments: args.iter().map(value_fact).collect(),
                            literals: LiteralContext::new(literals.clone()),
                            outputs: OutputSelection::new(RequestedOutputCount::Exactly(outputs)),
                        };
                        let forms = label_candidates(entry, &call.arguments, &call.literals)
                            .map(|s| s.label)
                            .collect::<Vec<_>>();
                        if let Some(action) = action {
                            let signature = action.signature(entry, explicit).unwrap().label;
                            assert!(forms.contains(&signature), "{name} {signature} {forms:?}");
                            covered.insert(signature);
                        } else {
                            assert!(forms.is_empty());
                        }
                        let inferred = infer_catalog_call(entry, &call);
                        let result = block_on(crate::call_builtin_sequence_async_with_outputs(
                            name, &args, outputs,
                        ));
                        let valid = action.is_some() && outputs <= 1;
                        assert_eq!(
                            inferred.diagnostics.is_empty(),
                            valid,
                            "{name} {args:?} {outputs} {:?}",
                            inferred.diagnostics
                        );
                        assert_eq!(
                            result.is_ok(),
                            valid,
                            "{name} {args:?} {outputs} {:?}",
                            result.as_ref().err()
                        );
                        if valid && outputs == 1 {
                            let result = result.unwrap();
                            let value = result.value().iter().next().unwrap();
                            assert_eq!(Some(value), expected.as_ref());
                            let fact = value_fact(value);
                            let output = &inferred.outputs[0];
                            match &fact.kind {
                                ValueKindFact::Cell(_) => {
                                    assert!(matches!(output.kind, ValueKindFact::Cell(_)))
                                }
                                _ => assert_eq!(output.kind, fact.kind),
                            }
                            let dims = output.shape.known_dims().unwrap();
                            let actual = fact.shape.known_dims().unwrap();
                            assert_eq!(dims.len(), actual.len());
                            for (d, a) in dims.iter().zip(actual.iter()) {
                                if d.is_some() {
                                    assert_eq!(d, a);
                                }
                            }
                        }
                    }
                };
                let text = |s: &str| Some((Value::from(s), L::String(s.into())));
                check(
                    text("auto"),
                    Some(TickAction::Auto),
                    Some(Value::from("auto")),
                );
                check(
                    text("mode"),
                    Some(TickAction::ReadMode),
                    Some(Value::from("auto")),
                );
                check(
                    text("manual"),
                    Some(TickAction::Manual),
                    Some(Value::from("manual")),
                );
                check(
                    text("mode"),
                    Some(TickAction::ReadMode),
                    Some(Value::from("manual")),
                );
                check(
                    Some((categorical.clone(), L::Unknown)),
                    Some(TickAction::Set),
                    Some(values.clone()),
                );
                check(Some((Value::Bool(true), L::Bool(true))), None, None);
                check(None, Some(TickAction::Read), Some(values.clone()));
                set::set_builtin(vec![
                    axes.clone(),
                    Value::from(property),
                    categorical.clone(),
                ])
                .unwrap();
                check(None, Some(TickAction::Read), Some(values.clone()));
            }
            assert_eq!(covered.len(), entry.descriptor.signatures.len());
        }
    }
}
