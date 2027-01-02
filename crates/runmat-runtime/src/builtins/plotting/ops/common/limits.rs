use runmat_builtins::semantics::axis_limits::{LimitFamily, LimitToken};
use runmat_plot::plots::figure::{AxisLimitAxis, AxisLimitMethod};
use runmat_value::{NumericScalar, Tensor, Value};

use super::axes_target::{prepare_axes_call, PreparedAxesTarget};
use crate::builtins::plotting::plotting_error;
use crate::builtins::plotting::state::ResolvedAxesTarget;
use crate::BuiltinResult;

pub struct PreparedLimitCall {
    pub target: PreparedAxesTarget,
    pub command: LimitCommand,
}

pub fn limit_state_error(
    builtin: &'static str,
    err: impl std::error::Error + Send + Sync + 'static,
) -> crate::RuntimeError {
    crate::builtins::plotting::plotting_error_with_source(builtin, format!("{builtin}: {err}"), err)
}

pub fn prepare_limit_call(
    runtime: Option<&crate::context::RuntimeContext>,
    builtin: &'static str,
    args: crate::call::FunctionArgumentView<'_>,
    color_limits: bool,
) -> BuiltinResult<PreparedLimitCall> {
    let (target, controls) = prepare_limit_controls(runtime, builtin, args)?;
    let command = parse_limit_command(builtin, controls, color_limits)?;
    Ok(PreparedLimitCall { target, command })
}

/// Select the existing compatibility axes target without reading control data
/// or creating/selecting a graphics scene. Family admission uses these exact
/// borrowed controls before invoking the shared limit parser.
pub fn prepare_limit_controls<'a>(
    runtime: Option<&crate::context::RuntimeContext>,
    builtin: &'static str,
    args: crate::call::FunctionArgumentView<'a>,
) -> BuiltinResult<(PreparedAxesTarget, crate::call::FunctionArgumentView<'a>)> {
    prepare_axes_call(runtime, builtin, args)
}

#[derive(Clone, Debug)]
pub enum LimitCommand {
    Query,
    QueryMode,
    QueryMethod,
    Freeze,
    SetMethod(AxisLimitMethod),
    Set(Option<(f64, f64)>),
}

pub fn parse_limit_command(
    builtin: &'static str,
    args: crate::call::FunctionArgumentView<'_>,
    color_limits: bool,
) -> BuiltinResult<LimitCommand> {
    validate_limit_control_count(builtin, args)?;
    if args.is_empty() {
        return Ok(LimitCommand::Query);
    }
    let family = if color_limits {
        LimitFamily::Color
    } else {
        LimitFamily::Spatial
    };
    let arg = &args[0];
    if let Some(text) =
        crate::builtins::plotting::style::value_as_string(arg).map_err(|source| {
            crate::builtins::plotting::plotting_error_with_source(
                builtin,
                source.to_string(),
                source,
            )
        })?
    {
        return match family.token(&text) {
            Some(LimitToken::Auto) => Ok(LimitCommand::Set(None)),
            Some(LimitToken::Tight) => Ok(LimitCommand::SetMethod(AxisLimitMethod::Tight)),
            Some(LimitToken::Padded) => Ok(LimitCommand::SetMethod(AxisLimitMethod::Padded)),
            Some(LimitToken::TickAligned) => {
                Ok(LimitCommand::SetMethod(AxisLimitMethod::TickAligned))
            }
            Some(LimitToken::Manual) => Ok(LimitCommand::Freeze),
            Some(LimitToken::Mode) => Ok(LimitCommand::QueryMode),
            Some(LimitToken::Method) => Ok(LimitCommand::QueryMethod),
            None => Err(plotting_error(
                builtin,
                format!(
                    "{builtin}: unsupported mode `{}`",
                    text.trim().to_ascii_lowercase()
                ),
            )),
        };
    }
    let limits = decode_limits(arg, builtin, family)?;
    Ok(LimitCommand::Set(Some(limits)))
}

pub fn validate_limit_control_count(
    builtin: &'static str,
    controls: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<()> {
    if controls.len() > 1 {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: expected at most one argument"),
        ));
    }
    Ok(())
}

pub fn query_limit_method(
    builtin: &'static str,
    axis: AxisLimitAxis,
    target: &ResolvedAxesTarget,
) -> BuiltinResult<Value> {
    let (handle, index) = target.coordinates();
    let property = target.authority();
    let method = crate::builtins::plotting::state::axis_limit_method_for_axes_for_property(
        property, handle, index, axis,
    )
    .map_err(|err| limit_state_error(builtin, err))?;
    Ok(Value::String(method.as_str().into()))
}

pub fn set_limit_method(
    builtin: &'static str,
    axis: AxisLimitAxis,
    method: AxisLimitMethod,
    target: &ResolvedAxesTarget,
) -> BuiltinResult<Value> {
    let (handle, index) = target.coordinates();
    let property = target.authority();
    crate::builtins::plotting::state::set_axis_limit_method_for_axes_for_property(
        property, handle, index, axis, method,
    )
    .map_err(|err| limit_state_error(builtin, err))?;
    Ok(Value::String(method.as_str().into()))
}

pub fn limits_from_value(value: &Value, builtin: &'static str) -> BuiltinResult<(f64, f64)> {
    decode_limits(value, builtin, LimitFamily::Color)
}

fn decode_limits(
    value: &Value,
    builtin: &'static str,
    family: LimitFamily,
) -> BuiltinResult<(f64, f64)> {
    let tensor =
        Tensor::try_from(value).map_err(|e| plotting_error(builtin, format!("{builtin}: {e}")))?;
    if tensor.len() != 2 {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: expected a 2-element numeric vector"),
        ));
    }
    let lo_exact = tensor.numeric_value_at(0).expect("validated limit storage");
    let hi_exact = tensor.numeric_value_at(1).expect("validated limit storage");
    let lo = lo_exact.materialize_f64();
    let hi = hi_exact.materialize_f64();
    let valid = family.accepts(Some(lo), Some(hi));
    if (!lo.is_finite() || !hi.is_finite()) && !valid {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid non-finite limits"),
        ));
    }
    if !numeric_scalar_strictly_less(lo_exact, hi_exact) {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: lower limit must be less than upper limit"),
        ));
    }
    if !valid {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: limits must remain distinct in the graphics coordinate domain"),
        ));
    }
    Ok((lo, hi))
}

/// Resolve semiautomatic endpoints against data, ignoring previously stored limits.
pub fn resolve_spatial_limits(
    builtin: &'static str,
    axis: AxisLimitAxis,
    target: &ResolvedAxesTarget,
    limits: Option<(f64, f64)>,
) -> BuiltinResult<Option<(f64, f64)>> {
    let Some((lo, hi)) = limits else {
        return Ok(None);
    };
    if lo.is_finite() && hi.is_finite() {
        return Ok(limits);
    }
    let (handle, index) = target.coordinates();
    let (lower, upper) = crate::builtins::plotting::state::tight_axis_bounds_for_property(
        target.authority(),
        handle,
        index,
        axis,
    )
    .map_err(|err| limit_state_error(builtin, err))?;
    let lo = if lo == f64::NEG_INFINITY { lower } else { lo };
    let hi = if hi == f64::INFINITY { upper } else { hi };
    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: computed limits must be finite and increasing"),
        ));
    }
    Ok(Some((lo, hi)))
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

pub fn limit_value(limits: Option<(f64, f64)>) -> Value {
    let data = match limits {
        Some((lo, hi)) => vec![lo, hi],
        None => vec![f64::NAN, f64::NAN],
    };
    Value::Tensor(Tensor::new(data, vec![1, 2]).expect("limit vector shape"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::IntegerStorage;

    #[test]
    fn limits_read_typed_integer_storage() {
        let value = Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(vec![10, 20]), vec![1, 2]).expect("limits"),
        );

        assert_eq!(
            limits_from_value(&value, "xlim").expect("limits"),
            (10.0, 20.0)
        );
    }
}

#[cfg(test)]
mod spatial_tests {
    use super::*;
    use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
    use crate::builtins::plotting::{clear_figure, gca, reset_hold_state_for_run};
    use futures::executor::block_on;

    fn row(lo: f64, hi: f64) -> Value {
        Value::Tensor(Tensor::new(vec![lo, hi], vec![1, 2]).unwrap())
    }

    #[test]
    fn registered_limits_resolve_tight_bounds_before_writing_axes() {
        let _guard = lock_plot_registry();
        ensure_plot_test_env();
        reset_hold_state_for_run();
        let _ = clear_figure(None);
        let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
        let call = |name: &str, args: &[Value], n| {
            block_on(crate::call_builtin_sequence_async_with_outputs(
                name, args, n,
            ))
        };
        let inf = f64::INFINITY;
        call("plot3", &[row(2., 4.), row(5., 9.), row(10., 18.)], 0).expect("3D line");
        let axes = gca::gca_builtin(vec![]).expect("axes");
        for (name, lo, hi) in [("xlim", 2., 4.), ("ylim", 5., 9.), ("zlim", 10., 18.)] {
            let read = || {
                let result = call(name, &[], 1).unwrap();
                let value = result.value().iter().next().unwrap();
                let Value::Tensor(tensor) = value else {
                    panic!("{name} query")
                };
                assert_eq!(tensor.shape(), &[1, 2]);
                tensor.materialize_f64()
            };
            call(name, &[row(-50., 50.)], 0).expect("previous manual setting");
            assert!(call(name, &[row(-inf, 25.)], 1).is_err());
            assert_eq!(read(), vec![-50., 50.]);
            call(name, &[axes.clone(), row(-inf, 25.)], 0).expect("automatic lower");
            assert_eq!(read(), vec![lo, 25.], "{name}");
            call(name, &[row(0., inf)], 0).expect("automatic upper");
            assert_eq!(read(), vec![0., hi], "{name}");
            call(name, &[row(-inf, inf)], 0).expect("both endpoints");
            assert_eq!(read(), vec![lo, hi], "{name}");
            for invalid in [
                row(inf, 20.),
                row(1., -inf),
                row(f64::NAN, 0.),
                row(hi + 1., inf),
                row(-inf, lo - 1.),
            ] {
                assert!(call(name, &[invalid], 0).is_err());
                assert_eq!(read(), vec![lo, hi], "failed setter mutated {name}");
            }
        }
        for name in ["clim", "caxis"] {
            assert!(call(name, &[row(0., inf)], 0).is_err());
            assert!(call(name, &[Value::String("tight".into())], 0).is_err());
        }
    }
}

#[cfg(test)]
mod call_tests {
    use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
    use crate::builtins::plotting::{
        clear_figure, gca, plot, reset_hold_state_for_run, subplot, xlim,
    };
    use crate::value_fact::value_fact;
    use futures::executor::block_on;
    use runmat_builtins::{builtin_catalog_entry_by_name, infer_catalog_call};
    use runmat_types::{
        CallRequest, LiteralContext, LiteralValue, OutputSelection, RequestedOutputCount,
        ValueKindFact,
    };
    use runmat_value::{Tensor, Value};

    #[test]
    fn explicit_axes_take_only_their_own_tight_endpoint() {
        let _guard = lock_plot_registry();
        ensure_plot_test_env();
        reset_hold_state_for_run();
        let _ = clear_figure(None);
        let pair = |x, y| Value::Tensor(Tensor::new(vec![x, y], vec![1, 2]).unwrap());
        let select = |i| {
            Value::Num(
                subplot::subplot_builtin(Value::Num(1.), Value::Num(2.), Value::Num(i)).unwrap(),
            )
        };
        let left = select(1.);
        block_on(plot::plot_builtin(vec![pair(4., 7.), pair(1., 2.)])).unwrap();
        let right = select(2.);
        block_on(plot::plot_builtin(vec![pair(100., 200.), pair(1., 2.)])).unwrap();
        let before = xlim::xlim_builtin(vec![]).unwrap();
        xlim::xlim_builtin(vec![left.clone(), pair(0., f64::INFINITY)]).unwrap();
        assert_eq!(xlim::xlim_builtin(vec![left]).unwrap(), pair(0., 7.));
        assert_eq!(gca::gca_builtin(vec![]).unwrap(), right);
        assert_eq!(xlim::xlim_builtin(vec![]).unwrap(), before);
    }

    #[test]
    fn registered_limit_queries_and_setters_match_inference_with_extensions() {
        let _guard = lock_plot_registry();
        ensure_plot_test_env();
        reset_hold_state_for_run();
        let _ = clear_figure(None);
        let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
        let axes = gca::gca_builtin(vec![]).expect("axes");
        for name in ["xlim", "ylim", "zlim", "clim", "caxis"] {
            let spatial = matches!(name, "xlim" | "ylim" | "zlim");
            let entry = builtin_catalog_entry_by_name(name).unwrap();
            for explicit in [false, true] {
                for (mode, valid) in [
                    ("", true),
                    ("vector", true),
                    ("Manual", true),
                    ("auto", true),
                    (" mode ", spatial),
                    ("method", spatial),
                    ("tight", spatial),
                    ("padded", spatial),
                    ("tickaligned", spatial),
                    ("invalid", false),
                ] {
                    let mut args = vec![];
                    let mut literals = vec![];
                    if explicit {
                        args.push(axes.clone());
                        literals.push(LiteralValue::Unknown);
                    }
                    match mode {
                        "" => (),
                        "vector" => {
                            args.push(Value::Tensor(
                                Tensor::new(vec![0., 5.], vec![1, 2]).unwrap(),
                            ));
                            literals.push(LiteralValue::Vector(vec![
                                LiteralValue::Number(0.),
                                LiteralValue::Number(5.),
                            ]));
                        }
                        _ => {
                            args.push(Value::String(mode.into()));
                            literals.push(LiteralValue::String(mode.into()));
                        }
                    }
                    for outputs in 0..=2 {
                        let call = CallRequest {
                            arguments: args.iter().map(value_fact).collect(),
                            literals: LiteralContext::new(literals.clone()),
                            outputs: OutputSelection::new(RequestedOutputCount::Exactly(outputs)),
                        };
                        let inferred = infer_catalog_call(entry, &call);
                        let actual = block_on(crate::call_builtin_sequence_async_with_outputs(
                            name, &args, outputs,
                        ));
                        let expected = valid && outputs < 2;
                        assert_eq!(
                            inferred.diagnostics.is_empty(),
                            expected,
                            "{name} {explicit} {mode} {outputs} {:?}",
                            inferred.diagnostics
                        );
                        assert_eq!(
                            actual.is_ok(),
                            expected,
                            "{name} {explicit} {mode} {outputs} {:?}",
                            actual.as_ref().err()
                        );
                        if expected && outputs == 1 {
                            let result = actual.unwrap();
                            let fact = value_fact(result.value().iter().next().unwrap());
                            let inferred = &inferred.outputs[0];
                            assert_eq!(fact.kind, inferred.kind, "{name} {mode}");
                            assert_eq!(
                                fact.shape.known_dims(),
                                inferred.shape.known_dims(),
                                "{name} {mode}"
                            );
                            assert_eq!(
                                matches!(fact.kind, ValueKindFact::String),
                                matches!(
                                    mode.trim(),
                                    "mode" | "method" | "tight" | "padded" | "tickaligned"
                                )
                            );
                        }
                    }
                }
            }
        }
    }
}
