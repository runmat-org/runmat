use runmat_value::Value;

use super::axis_ticks::TickAxis;
use super::state::{
    axes_metadata_snapshot, axes_metadata_snapshot_for_property, decode_axes_handle,
    figure_handle_exists, set_log_modes_for_axes_for_property, FigureHandle,
};
use super::{plotting_error, plotting_error_with_source};
use crate::builtins::common::tensor as tensor_utils;
use crate::builtins::plotting::op_common::handles::numeric_handle_scalar;
use crate::builtins::plotting::style::value_as_string;
use crate::BuiltinResult;

type AxesScaleTarget = Option<(FigureHandle, usize)>;

use runmat_builtins::semantics::ticks::{scale_signature, AxisScaleMode};

pub fn axis_scale_builtin(
    runtime: Option<&crate::context::RuntimeContext>,
    builtin: &'static str,
    axis: TickAxis,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let (target, args) = prepare_scale_call(runtime, builtin, args)?;
    let entry = runmat_builtins::builtin_catalog_entry_by_name(builtin).expect("registered scale");
    let form = scale_signature(entry, target.is_explicit(), !args.is_empty());
    if form.is_none_or(|form| form.inputs.len() != args.len() + usize::from(target.is_explicit())) {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: expected zero or one scale argument"),
        ));
    }
    let Some(value) = args.first() else {
        return query_scale(builtin, axis, &target.resolve(builtin)?);
    };
    let mode = scale_mode_from_value(value, builtin)?;
    super::op_common::axes_output::validate_setter_output(builtin)?;
    set_scale(builtin, axis, &target.resolve(builtin)?, mode)?;
    Ok(Value::String(mode.as_str().into()))
}

pub fn scale_mode_from_value(value: &Value, builtin: &'static str) -> BuiltinResult<AxisScaleMode> {
    let scale = value_as_string(value)
        .map_err(|source| {
            crate::builtins::plotting::plotting_error_with_source(
                builtin,
                source.to_string(),
                source,
            )
        })?
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: scale must be a string")))?;
    AxisScaleMode::parse(&scale).ok_or_else(|| {
        plotting_error(
            builtin,
            format!("{builtin}: scale must be 'linear' or 'log'"),
        )
    })
}

fn prepare_scale_call(
    runtime: Option<&crate::context::RuntimeContext>,
    builtin: &'static str,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<(
    super::op_common::axes_target::PreparedAxesTarget,
    crate::call::BuiltinArguments,
)> {
    use super::op_common::axes_target::{prepare_graphics_target, PreparedAxesTarget};
    if let Some(first) = args
        .first()
        .filter(|value| matches!(value, Value::Object(_) | Value::HandleObject(_)))
    {
        if let Some(prepared) = prepare_graphics_target(runtime, builtin, first)? {
            let target = prepared.into_axes(builtin)?;
            return Ok((
                target,
                args.into_range(1..).expect("nonempty axes arguments"),
            ));
        }
    }
    // Preserve this family's stricter exact numeric-handle grammar/errors.
    let (target, args) = split_optional_axes_target(builtin, args)?;
    let target = target.map_or_else(
        || PreparedAxesTarget::current(runtime),
        |(handle, index)| PreparedAxesTarget::alias(runtime, handle, index),
    );
    Ok((target, args))
}

fn split_optional_axes_target(
    builtin: &'static str,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<(AxesScaleTarget, crate::call::BuiltinArguments)> {
    let Some(first) = args.first() else {
        return Ok((None, args));
    };
    let integer_scalar = tensor_utils::scalar_integer_value(first);
    if let Some(integer) = integer_scalar {
        // Axes handles occupy at most 52 bits (u32 figure id plus 20-bit axes
        // index), so this bounded conversion to f64 remains exact.
        let encoded = integer.try_to_u64().ok_or_else(|| {
            plotting_error(
                builtin,
                format!("{builtin}: expected axes handle followed by optional scale"),
            )
        })?;
        const MAX_AXES_HANDLE: u64 = ((u32::MAX as u64) << 20) | ((1 << 20) - 1);
        if encoded == 0 || encoded > MAX_AXES_HANDLE {
            return Err(plotting_error(
                builtin,
                format!("{builtin}: expected axes handle followed by optional scale"),
            ));
        }
        let scalar = encoded as f64;
        let (handle, axes_index) = decode_axes_handle(scalar).map_err(|_| {
            plotting_error(
                builtin,
                format!("{builtin}: expected axes handle followed by optional scale"),
            )
        })?;
        if !figure_handle_exists(handle) {
            return Err(plotting_error(
                builtin,
                format!("{builtin}: invalid axes handle"),
            ));
        }
        axes_metadata_snapshot(handle, axes_index)
            .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))?;
        return Ok((
            Some((handle, axes_index)),
            args.into_range(1..).expect("nonempty axes arguments"),
        ));
    }
    if let Some(scalar) = numeric_scalar(first) {
        let (handle, axes_index) = decode_axes_handle(scalar).map_err(|_| {
            plotting_error(
                builtin,
                format!("{builtin}: expected axes handle followed by optional scale"),
            )
        })?;
        if !figure_handle_exists(handle) {
            return Err(plotting_error(
                builtin,
                format!("{builtin}: invalid axes handle"),
            ));
        }
        axes_metadata_snapshot(handle, axes_index)
            .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))?;
        return Ok((
            Some((handle, axes_index)),
            args.into_range(1..).expect("nonempty axes arguments"),
        ));
    }
    Ok((None, args))
}

fn numeric_scalar(value: &Value) -> Option<f64> {
    numeric_handle_scalar(value)
}

fn query_scale(
    builtin: &'static str,
    axis: TickAxis,
    target: &super::state::ResolvedAxesTarget,
) -> BuiltinResult<Value> {
    let (handle, axes_index) = target.coordinates();
    let property = target.authority();
    let meta = axes_metadata_snapshot_for_property(property, handle, axes_index)
        .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))?;
    let is_log = match axis {
        TickAxis::X => meta.x_log,
        TickAxis::Y => meta.y_log,
    };
    Ok(Value::String(if is_log { "log" } else { "linear" }.into()))
}

fn set_scale(
    builtin: &'static str,
    axis: TickAxis,
    target: &super::state::ResolvedAxesTarget,
    mode: AxisScaleMode,
) -> BuiltinResult<()> {
    let (handle, axes_index) = target.coordinates();
    let property = target.authority();
    let meta = axes_metadata_snapshot_for_property(property, handle, axes_index)
        .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))?;
    let (x_log, y_log) = match axis {
        TickAxis::X => (mode.is_log(), meta.y_log),
        TickAxis::Y => (meta.x_log, mode.is_log()),
    };
    set_log_modes_for_axes_for_property(property, handle, axes_index, x_log, y_log)
        .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::{IntegerStorage, Tensor};

    #[test]
    fn registered_scales_cover_queries_and_updates_on_both_axes() {
        use crate::builtins::plotting::{
            clear_figure, gca, reset_hold_state_for_run,
            tests::{ensure_plot_test_env, lock_plot_registry},
        };
        use crate::value_fact::value_fact;
        use runmat_builtins::{
            builtin_catalog_entry_by_name, infer_catalog_call, semantics::ticks::scale_candidates,
        };
        use runmat_types::{
            CallRequest, LiteralContext, LiteralValue as L, OutputSelection, RequestedOutputCount,
            ValueKindFact,
        };
        let _guard = lock_plot_registry();
        ensure_plot_test_env();
        reset_hold_state_for_run();
        let _ = clear_figure(None);
        let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
        let axes = gca::gca_builtin(vec![]).unwrap();
        for name in ["xscale", "yscale"] {
            let entry = builtin_catalog_entry_by_name(name).unwrap();
            let mut seen = std::collections::BTreeSet::new();
            for explicit in [false, true] {
                for (mode, expected) in [
                    (Some(" LoG "), Some("log")),
                    (Some("bad"), None),
                    (None, Some("log")),
                    (Some("linear"), Some("linear")),
                    (None, Some("linear")),
                ] {
                    let mut args = vec![];
                    let mut literals = vec![];
                    if explicit {
                        args.push(axes.clone());
                        literals.push(L::Unknown);
                    }
                    if let Some(text) = mode {
                        args.push(Value::from(text));
                        literals.push(L::String(text.into()));
                    }
                    for count in [2, 0, 1] {
                        let request = CallRequest {
                            arguments: args.iter().map(value_fact).collect(),
                            literals: LiteralContext::new(literals.clone()),
                            outputs: OutputSelection::new(RequestedOutputCount::Exactly(count)),
                        };
                        let forms = scale_candidates(entry, &request.arguments, &request.literals)
                            .map(|s| s.label)
                            .collect::<Vec<_>>();
                        if expected.is_some() {
                            let label = scale_signature(entry, explicit, mode.is_some())
                                .unwrap()
                                .label;
                            assert_eq!(forms, [label]);
                            seen.insert(label);
                        } else {
                            assert!(forms.is_empty());
                        }
                        let valid = expected.is_some() && count <= 1;
                        let inferred = infer_catalog_call(entry, &request);
                        assert_eq!(
                            inferred.diagnostics.is_empty(),
                            valid,
                            "{name} {args:?} {count}"
                        );
                        let actual = futures::executor::block_on(
                            crate::call_builtin_sequence_async_with_outputs(name, &args, count),
                        );
                        assert_eq!(
                            actual.is_ok(),
                            valid,
                            "{name} {args:?} {count} {:?}",
                            actual.as_ref().err()
                        );
                        if valid && count == 1 {
                            let result = actual.unwrap();
                            let value = result.value().iter().next().unwrap();
                            assert_eq!(value, &Value::from(expected.unwrap()));
                            assert!(matches!(inferred.outputs[0].kind, ValueKindFact::String));
                            assert_eq!(inferred.outputs[0].shape, value_fact(value).shape);
                        }
                    }
                }
            }
            assert_eq!(seen.len(), entry.descriptor.signatures.len());
        }
    }

    fn poisoned_scalar(storage: IntegerStorage) -> Value {
        let tensor = Tensor::new_integer(storage, vec![1, 1]).unwrap();
        Value::Tensor(tensor)
    }

    #[test]
    fn axis_scale_numeric_scalar_reads_typed_integer_storage_exactly() {
        let tensor = Tensor::new_integer(IntegerStorage::I16(vec![12]), vec![1, 1]).unwrap();

        assert_eq!(numeric_scalar(&Value::Tensor(tensor)), Some(12.0));
    }

    #[test]
    fn axis_scale_handle_parser_reads_all_integer_storages_without_mirrors() {
        let storages = [
            IntegerStorage::I8(vec![1]),
            IntegerStorage::I16(vec![1]),
            IntegerStorage::I32(vec![1]),
            IntegerStorage::I64(vec![1]),
            IntegerStorage::U8(vec![1]),
            IntegerStorage::U16(vec![1]),
            IntegerStorage::U32(vec![1]),
            IntegerStorage::U64(vec![1]),
        ];
        for storage in storages {
            let values = vec![poisoned_scalar(storage)];
            let args = crate::call::BuiltinArguments::from_borrowed(&values, None).unwrap();
            let err = split_optional_axes_target("xscale", args)
                .expect_err("unregistered axes handle must be rejected");
            assert!(err.message().contains("expected axes handle"));
        }
    }
}
