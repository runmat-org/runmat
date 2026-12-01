//! `pctconfig`: query and set the session's listener settings.
//!
//! [R2026a reference](https://www.mathworks.com/help/releases/R2026a/parallel-computing/pctconfig.html):
//! name-value pairs in any form `set` accepts (pairs, a scalar structure, or
//! a cell array of names with a cell array of values), properties
//! `hostname` and `portrange`, and a structure of the current settings as
//! the output. Every supplied property is validated before any changes.

use crate::builtins::common::shape::effective_rank;
use crate::builtins::common::validation::{value_is_text_scalar, value_text_scalar_string};
use crate::context::RuntimeContext;
use crate::execution::RootedValueSequence;
use crate::{BuiltinResult, RuntimeError};
use runmat_execution::host::{
    ListenerHostname, ListenerPorts, ListenerSettings, ListenerSettingsUpdate,
};
use runmat_macros::runtime_builtin;
use runmat_value::{CharArray, NumericScalar, Tensor, Value};

const NAME: &str = "pctconfig";
const PORT_RANGE: &str = "portrange";
const HOSTNAME: &str = "hostname";

fn error(identifier: &'static str, message: impl Into<String>) -> RuntimeError {
    crate::build_runtime_error(message)
        .with_builtin(NAME)
        .with_identifier(identifier)
        .build()
}

fn invalid_options() -> RuntimeError {
    error(
        "RunMat:pctconfig:InvalidOptions",
        "pctconfig expects name-value pairs, a scalar structure, or a cell array of names with a cell array of values",
    )
}

#[runtime_builtin(
    name = "pctconfig",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    output_sequence = true,
    builtin_path = "crate::builtins::parallel::current"
)]
async fn pctconfig_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValueSequence> {
    if requested_outputs.is_some_and(|count| count > 1) {
        return Err(error(
            "RunMat:pctconfig:TooManyOutputs",
            "pctconfig returns one structure",
        ));
    }
    let runtime = runtime.ok_or_else(|| {
        error(
            "RunMat:pctconfig:RuntimeContextUnavailable",
            "pctconfig: no active runtime session",
        )
    })?;
    let update = parse(&arguments)?;
    if !update.is_empty() && cfg!(target_arch = "wasm32") {
        return Err(error(
            "RunMat:pctconfig:UnavailableInBrowser",
            "pctconfig settings are not yet available in the browser in this release; the browser session opens no listening ports",
        ));
    }
    let selected = runtime.listener_settings().with_update(&update);
    let output = readback(&runtime, &selected)?;
    if !update.is_empty() {
        runtime.replace_listener_settings(selected);
    }
    Ok(output)
}

fn readback(
    runtime: &RuntimeContext,
    settings: &ListenerSettings,
) -> BuiltinResult<RootedValueSequence> {
    let ports = match settings.ports.inclusive_bounds() {
        None => Value::Num(0.0),
        Some((first, last)) => Value::Tensor(
            Tensor::new_2d(vec![f64::from(first), f64::from(last)], 1, 2)
                .map_err(|cause| error("RunMat:pctconfig:Readback", cause))?,
        ),
    };
    let hostname = Value::CharArray(CharArray::new_row(
        settings
            .hostname
            .as_ref()
            .map_or("", ListenerHostname::as_str),
    ));
    let fields = [(PORT_RANGE, &ports), (HOSTNAME, &hostname)];
    crate::execution::construct_struct_from_fields_in_context(runtime, fields.into_iter())?
        .try_into_sequence()
}

fn parse(arguments: &crate::call::BuiltinArguments) -> BuiltinResult<ListenerSettingsUpdate> {
    let mut update = ListenerSettingsUpdate::default();
    let mut index = 0;
    while let Some(argument) = arguments.get(index) {
        match argument {
            Value::Struct(options) => {
                for (name, value) in options.fields.iter() {
                    add(&mut update, name, value)?;
                }
                index += 1;
            }
            Value::Cell(names) => {
                let Some(Value::Cell(values)) = arguments.get(index + 1) else {
                    return Err(invalid_options());
                };
                if names.data().len() != values.data().len()
                    || effective_rank(names.shape()) > 2
                    || effective_rank(values.shape()) > 2
                {
                    return Err(invalid_options());
                }
                for (name, value) in names.data().iter().zip(values.data()) {
                    add(&mut update, &property_name(name)?, value)?;
                }
                index += 2;
            }
            name => {
                let value = arguments.get(index + 1).ok_or_else(invalid_options)?;
                add(&mut update, &property_name(name)?, value)?;
                index += 2;
            }
        }
    }
    Ok(update)
}

fn property_name(value: &Value) -> BuiltinResult<String> {
    value_text_scalar_string(value).ok_or_else(invalid_options)
}

/// Property names match case-insensitively, as `set` does. A later value
/// for the same property replaces an earlier one.
fn add(update: &mut ListenerSettingsUpdate, name: &str, value: &Value) -> BuiltinResult<()> {
    if name.eq_ignore_ascii_case(PORT_RANGE) {
        update.ports = Some(parse_ports(value).ok_or_else(|| {
            error(
                "RunMat:pctconfig:InvalidPortRange",
                "'portrange' must be 0 for ephemeral ports or a two-element vector [minport maxport] of integers with 1 <= minport <= maxport <= 65535",
            )
        })?);
    } else if name.eq_ignore_ascii_case(HOSTNAME) {
        update.hostname = Some(parse_hostname(value)?);
    } else {
        return Err(error(
            "RunMat:pctconfig:UnknownProperty",
            format!("'{name}' is not a pctconfig property; the properties are 'hostname' and 'portrange'"),
        ));
    }
    Ok(())
}

fn parse_hostname(value: &Value) -> BuiltinResult<ListenerHostname> {
    let invalid = || {
        error(
            "RunMat:pctconfig:InvalidHostname",
            "'hostname' must be a character vector or string scalar holding a short or fully qualified host name, or an IP address",
        )
    };
    if !value_is_text_scalar(value) {
        return Err(invalid());
    }
    value_text_scalar_string(value)
        .as_deref()
        .and_then(ListenerHostname::parse)
        .ok_or_else(invalid)
}

fn parse_ports(value: &Value) -> Option<ListenerPorts> {
    let values = match value {
        Value::Num(n) => vec![NumericScalar::F64(*n)],
        Value::Int(n) => vec![n.clone().into()],
        Value::Tensor(tensor) if effective_rank(tensor.shape()) <= 2 => (0..tensor.len())
            .map(|index| tensor.numeric_value_at(index))
            .collect::<Option<Vec<_>>>()?,
        _ => return None,
    };
    match values.as_slice() {
        [zero] => (exact_port(*zero)? == 0).then_some(ListenerPorts::EPHEMERAL),
        [first, last] => ListenerPorts::inclusive(exact_port(*first)?, exact_port(*last)?),
        _ => None,
    }
}

fn exact_port(value: NumericScalar) -> Option<u16> {
    let value = match value {
        NumericScalar::F64(value) => value,
        NumericScalar::F32(value) => f64::from(value),
        integer => return u16::try_from(integer.into_int_value()?.try_to_u64()?).ok(),
    };
    ((0.0..=f64::from(u16::MAX)).contains(&value) && value.fract() == 0.0).then_some(value as u16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::IntValue;

    #[test]
    fn port_ranges_validate() {
        assert_eq!(
            parse_ports(&Value::Num(0.0)),
            Some(ListenerPorts::EPHEMERAL)
        );
        assert_eq!(
            parse_ports(&Value::Int(IntValue::U16(0))),
            Some(ListenerPorts::EPHEMERAL)
        );
        let row = Value::Tensor(Tensor::new_2d(vec![21000.0, 22000.0], 1, 2).unwrap());
        let column = Value::Tensor(Tensor::new_2d(vec![21000.0, 22000.0], 2, 1).unwrap());
        for value in [row, column] {
            assert_eq!(
                parse_ports(&value).unwrap().inclusive_bounds(),
                Some((21000, 22000))
            );
        }
        for value in [
            Value::Num(1.0),
            Value::Num(f64::NAN),
            Value::Tensor(Tensor::new_2d(vec![22000.0, 21000.0], 1, 2).unwrap()),
            Value::Tensor(Tensor::new_2d(vec![0.0, 10.0], 1, 2).unwrap()),
            Value::Tensor(Tensor::new_2d(vec![1.5, 10.0], 1, 2).unwrap()),
            Value::Tensor(Tensor::new_2d(vec![1.0, 70000.0], 1, 2).unwrap()),
            Value::Tensor(Tensor::new_2d(vec![1.0, 2.0, 3.0], 1, 3).unwrap()),
            Value::from("27370"),
        ] {
            assert!(parse_ports(&value).is_none(), "{value:?}");
        }
    }
}
