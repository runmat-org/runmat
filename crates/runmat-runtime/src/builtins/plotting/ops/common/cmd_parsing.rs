use runmat_value::{IntValue, Value};

use crate::builtins::common::tensor;
use crate::builtins::plotting::plotting_error;
use crate::BuiltinResult;

pub fn as_lower_str(val: &Value) -> Result<Option<String>, runmat_value::Utf16DecodeError> {
    Ok(match val {
        Value::String(runmat_value::StringElement::Text(s)) => Some(s.to_ascii_lowercase()),
        Value::CharArray(c)
            if c.rows <= 1 && crate::builtins::common::shape::effective_rank(&c.shape) <= 2 =>
        {
            Some(runmat_value::decode_utf16_code_units(c.data())?.to_ascii_lowercase())
        }
        _ => None,
    })
}

pub fn parse_on_off(
    builtin: &'static str,
    arg: Option<&Value>,
) -> Result<Option<bool>, crate::RuntimeError> {
    let Some(arg) = arg else {
        return Ok(None);
    };
    let Some(s) = as_lower_str(arg).map_err(|source| {
        crate::builtins::plotting::plotting_error_with_source(builtin, source.to_string(), source)
    })?
    else {
        return Err(plotting_error(builtin, "expected string argument"));
    };
    match s.trim() {
        "on" => Ok(Some(true)),
        "off" => Ok(Some(false)),
        other => Err(plotting_error(
            builtin,
            format!("expected 'on' or 'off' (got '{other}')"),
        )),
    }
}

pub fn scalar_from_value(value: &Value, name: &str) -> BuiltinResult<usize> {
    if let Some(integer) = tensor::scalar_integer_value(value) {
        return positive_index_from_integer(&integer, name);
    }
    match value {
        Value::Num(v) => to_positive_index(*v, name),
        Value::Bool(flag) => to_positive_index(if *flag { 1.0 } else { 0.0 }, name),
        Value::Tensor(tensor) => {
            if !tensor::is_scalar_tensor(tensor) {
                return Err(plotting_error(
                    name,
                    format!("{name}: expected scalar input"),
                ));
            }
            to_positive_index(tensor::tensor_values_f64(tensor)[0], name)
        }
        _ => Err(plotting_error(
            name,
            format!("{name}: unsupported argument type"),
        )),
    }
}

fn positive_index_from_integer(value: &IntValue, name: &str) -> BuiltinResult<usize> {
    let Some(index) = value.try_to_usize() else {
        return Err(plotting_error(
            name,
            format!("{name}: value must be a positive platform integer"),
        ));
    };
    if index == 0 {
        return Err(plotting_error(
            name,
            format!("{name}: value must be positive"),
        ));
    }
    Ok(index)
}

pub fn to_positive_index(value: f64, name: &str) -> BuiltinResult<usize> {
    if !value.is_finite() {
        return Err(plotting_error(
            name,
            format!("{name}: value must be finite"),
        ));
    }
    let rounded = value.round();
    if rounded <= 0.0 {
        return Err(plotting_error(
            name,
            format!("{name}: value must be positive"),
        ));
    }
    if (rounded - value).abs() > f64::EPSILON
        || rounded > usize::MAX as f64
        || (usize::BITS == 64 && rounded == usize::MAX as f64)
    {
        return Err(plotting_error(
            name,
            format!("{name}: value must be a positive platform integer"),
        ));
    }
    Ok(rounded as usize)
}

pub fn parse_hold_mode(value: &Value) -> BuiltinResult<crate::builtins::plotting::state::HoldMode> {
    use crate::builtins::plotting::state::HoldMode;
    if let Some(value) = tensor::scalar_integer_value(value) {
        return match value.try_to_i64() {
            Some(0) => Ok(HoldMode::Off),
            Some(1) => Ok(HoldMode::On),
            _ => Err(plotting_error(
                "hold",
                "hold: numeric state must be exactly 0 or 1",
            )),
        };
    }
    match value {
        Value::CharArray(chars) => {
            let text: String =
                runmat_value::decode_utf16_code_units(chars.data()).map_err(|source| {
                    crate::builtins::plotting::plotting_error_with_source(
                        "hold",
                        source.to_string(),
                        source,
                    )
                })?;
            parse_hold_mode_str(text.trim())
        }
        Value::String(runmat_value::StringElement::Text(s)) => parse_hold_mode_str(s.trim()),
        Value::Num(0.0) => Ok(HoldMode::Off),
        Value::Num(1.0) => Ok(HoldMode::On),
        Value::Num(_) => Err(plotting_error(
            "hold",
            "hold: numeric state must be exactly 0 or 1",
        )),
        Value::Bool(b) => Ok(if *b { HoldMode::On } else { HoldMode::Off }),
        Value::Tensor(tensor) => {
            if !tensor::is_scalar_tensor(tensor) {
                return Err(plotting_error("hold", "hold: logical scalar expected"));
            }
            match tensor::tensor_value_f64(tensor, 0) {
                0.0 => Ok(HoldMode::Off),
                1.0 => Ok(HoldMode::On),
                _ => Err(plotting_error(
                    "hold",
                    "hold: numeric state must be exactly 0 or 1",
                )),
            }
        }
        _ => Err(plotting_error("hold", "hold: unsupported argument type")),
    }
}

pub fn parse_hold_mode_str(
    text: &str,
) -> BuiltinResult<crate::builtins::plotting::state::HoldMode> {
    use crate::builtins::plotting::state::HoldMode;
    match text.to_ascii_lowercase().as_str() {
        "on" | "all" => Ok(HoldMode::On),
        "off" => Ok(HoldMode::Off),
        "" => Ok(HoldMode::Toggle),
        _ => Err(plotting_error("hold", "hold: expected 'on' or 'off'")),
    }
}

#[cfg(test)]
mod tests;
