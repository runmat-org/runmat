use super::axes_target::{prepare_graphics_target, PreparedAxesTarget};
use crate::builtins::plotting::{
    plotting_error,
    properties::{resolve_plot_handle, PlotHandle},
    state,
};
use crate::context::RuntimeContext;
use crate::BuiltinResult;
use runmat_builtins::{
    builtin_catalog_entry_by_name, semantics::tick_property::candidates, BuiltinParamType,
};
use runmat_value::Value;

pub(crate) enum TickCall<'a> {
    Query(PreparedAxesTarget),
    Set(Vec<PreparedAxesTarget>, &'a Value),
}

fn targets(
    runtime: Option<&RuntimeContext>,
    name: &'static str,
    value: &Value,
) -> BuiltinResult<Option<Vec<PreparedAxesTarget>>> {
    if matches!(value, Value::Object(_) | Value::HandleObject(_)) {
        if let Some(prepared) = prepare_graphics_target(runtime, name, value)? {
            return Ok(Some(vec![prepared.into_axes(name)?]));
        }
    }
    match resolve_plot_handle(value, name) {
        Ok(PlotHandle::Axes(h, i)) => {
            return Ok(Some(vec![PreparedAxesTarget::alias(runtime, h, i)]))
        }
        Ok(PlotHandle::Root | PlotHandle::Figure(_)) | Err(_) => {}
        Ok(_) => {
            return Err(plotting_error(
                name,
                format!("{name}: expected axes handle"),
            ))
        }
    }
    let Value::Tensor(array) = value else {
        return Ok(None);
    };
    let mut resolved = vec![];
    for x in crate::builtins::common::tensor::tensor_values_f64(array) {
        let Ok((h, i)) = state::decode_axes_handle(x) else {
            return Ok(None);
        };
        if !state::axes_handle_exists(h, i) {
            return Ok(None);
        }
        resolved.push(PreparedAxesTarget::alias(runtime, h, i));
    }
    Ok((!resolved.is_empty()).then_some(resolved))
}

pub(crate) fn bind<'a>(
    runtime: Option<&RuntimeContext>,
    name: &'static str,
    args: &'a crate::call::BuiltinArguments,
) -> BuiltinResult<TickCall<'a>> {
    let entry = builtin_catalog_entry_by_name(name).expect("registered tick property");
    let invalid = || {
        plotting_error(name, format!("{name}: expected an optional axes target and one valid tick setting or a scalar axes query"))
    };
    if args.len() > 2 {
        return Err(invalid());
    }
    let facts: Vec<_> = args.iter().map(crate::value_fact::value_fact).collect();
    let numbers = args
        .iter()
        .map(|value| match value {
            Value::Num(n) => runmat_types::LiteralValue::Number(*n),
            Value::Tensor(t) if t.len() == 1 => runmat_types::LiteralValue::Number(
                crate::builtins::common::tensor::tensor_value_f64(t, 0),
            ),
            _ => runmat_types::LiteralValue::Unknown,
        })
        .collect::<Vec<_>>();
    let mut forms = candidates(entry, &facts, &numbers).peekable();
    if forms.peek().is_none() {
        return Err(invalid());
    }
    let explicit = match args.first() {
        Some(value) => targets(runtime, name, value)?,
        None => None,
    };
    let form = forms
        .find(|form| {
            form.inputs
                .first()
                .is_some_and(|p| p.ty == BuiltinParamType::AxesHandle)
                == explicit.is_some()
        })
        .ok_or_else(invalid)?;
    let control = form
        .inputs
        .iter()
        .position(|p| p.ty != BuiltinParamType::AxesHandle)
        .and_then(|i| args.get(i));
    let mut selected = explicit.unwrap_or_else(|| vec![PreparedAxesTarget::current(runtime)]);
    match control {
        Some(value) => Ok(TickCall::Set(selected, value)),
        None if selected.len() == 1 => Ok(TickCall::Query(selected.pop().unwrap())),
        None => Err(invalid()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtins::plotting::{
        clear_figure, gca, reset_hold_state_for_run,
        tests::{ensure_plot_test_env, lock_plot_registry},
    };
    use crate::value_fact::value_fact;
    use futures::executor::block_on;
    use runmat_types::{
        CallRequest, LiteralContext, LiteralValue, OutputSelection, RequestedOutputCount,
    };
    use runmat_value::{CharArray, StringArray};

    fn compare(name: &'static str, args: &[Value], form: Option<usize>, expected: &Value) {
        let entry = builtin_catalog_entry_by_name(name).unwrap();
        let facts: Vec<_> = args.iter().map(value_fact).collect();
        let literals: Vec<_> = args
            .iter()
            .map(|v| match v {
                Value::Num(x) => LiteralValue::Number(*x),
                _ => LiteralValue::Unknown,
            })
            .collect();
        let options: Vec<_> = candidates(entry, &facts, &literals)
            .map(|s| s.label)
            .collect();
        if let Some(index) = form {
            assert!(
                options.contains(&entry.descriptor.signatures[index].label),
                "{name} {options:?}"
            );
            let bound = crate::builtins::common::test_support::builtin_arguments(args.to_vec());
            let actual = match bind(None, name, &bound).unwrap() {
                TickCall::Query(t) => {
                    if t.is_explicit() {
                        2
                    } else {
                        0
                    }
                }
                TickCall::Set(t, _) => {
                    if t[0].is_explicit() {
                        3
                    } else {
                        1
                    }
                }
            };
            assert_eq!(actual, index, "{name} {args:?}");
        } else {
            assert!(options.is_empty(), "{name} {args:?} {options:?}");
        }
        for outputs in 0..=2 {
            let call = CallRequest {
                arguments: facts.clone(),
                literals: LiteralContext::new(literals.clone()),
                outputs: OutputSelection::new(RequestedOutputCount::Exactly(outputs)),
            };
            let inferred = runmat_builtins::infer_catalog_call(entry, &call);
            let result = block_on(crate::call_builtin_sequence_async_with_outputs(
                name, args, outputs,
            ));
            let valid = form.is_some() && outputs <= 1;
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
                assert_eq!(value, expected, "{name} {args:?}");
                let fact = value_fact(value);
                assert_eq!(inferred.outputs[0].kind, fact.kind);
                assert_eq!(
                    inferred.outputs[0].shape.known_dims(),
                    fact.shape.known_dims()
                );
            }
        }
    }

    #[test]
    fn registered_tick_properties_bind_queries_and_setters_before_mutation() {
        let _guard = lock_plot_registry();
        ensure_plot_test_env();
        reset_hold_state_for_run();
        let _ = clear_figure(None);
        let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
        let ax = gca::gca_builtin(vec![]).unwrap();
        for name in ["xtickformat", "ytickformat", "xtickangle", "ytickangle"] {
            let format = name.ends_with("format");
            assert_eq!(
                builtin_catalog_entry_by_name(name)
                    .unwrap()
                    .descriptor
                    .signatures
                    .len(),
                4
            );
            for explicit in [false, true] {
                let mut args = if explicit { vec![ax.clone()] } else { vec![] };
                let index = if explicit { 2 } else { 0 };
                let (value, expected) = if format {
                    let text = if explicit { "%.2f" } else { "%.1f" };
                    (
                        Value::StringArray(
                            StringArray::new(vec![text.into()], vec![1, 1]).unwrap(),
                        ),
                        Value::String(text.into()),
                    )
                } else {
                    let n = if explicit { 35. } else { 10. };
                    (Value::Num(n), Value::Num(n))
                };
                args.push(value);
                compare(name, &args, Some(index + 1), &expected);
                args.pop();
                for invalid in [
                    Value::Num(f64::NAN),
                    Value::Bool(false),
                    Value::CharArray(
                        CharArray::from_unicode_scalars(vec!['a', 'b'], 2, 1).unwrap(),
                    ),
                ] {
                    args.push(invalid);
                    compare(name, &args, None, &expected);
                    args.pop();
                }
                compare(name, &args, Some(index), &expected);
            }
        }
    }
}
