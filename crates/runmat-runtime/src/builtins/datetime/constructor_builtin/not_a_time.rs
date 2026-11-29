//! `NaT`: datetime arrays of Not-a-Time values
//! (www.mathworks.com/help/matlab/ref/nat.html).
//!
//! `NaT`, `NaT(n)`, `NaT(sz1,...,szN)` and `NaT(sz)` with optional `Format`
//! and `TimeZone` name-value arguments. The array is a datetime array built
//! by the datetime constructor from NaN serial dates, so it displays, tests
//! (`isnat`) and combines like any other datetime value.

use super::*;

const NAME: &str = "NaT";

fn nat_error(message: impl Into<String>) -> crate::RuntimeError {
    crate::build_runtime_error(format!("{NAME}: {}", message.into()))
        .with_builtin(NAME)
        .with_identifier("MATLAB:NaT:InvalidInput")
        .build()
}

#[runmat_macros::runtime_builtin(
    name = "NaT",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::datetime"
)]
pub(crate) async fn nat_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    let values: Vec<Value> = (0..args.len()).map(|index| args[index].clone()).collect();
    let mut positional_end = values.len();
    let mut options = Vec::new();
    while positional_end >= 2 {
        let Some(name) = text_scalar(&values[positional_end - 2]) else {
            break;
        };
        let canonical = if name.eq_ignore_ascii_case("Format") {
            "Format"
        } else if name.eq_ignore_ascii_case("TimeZone") {
            "TimeZone"
        } else {
            return Err(nat_error(format!(
                "unknown option '{name}'; expected 'Format' or 'TimeZone'"
            )));
        };
        if text_scalar(&values[positional_end - 1]).is_none() {
            return Err(nat_error(format!(
                "the {canonical} value must be a character vector or string scalar"
            )));
        }
        options.push(Value::string(canonical));
        options.push(values[positional_end - 1].clone());
        positional_end -= 2;
    }
    let shape = nat_shape(&values[..positional_end])?;
    let count = shape
        .iter()
        .try_fold(1usize, |total, &extent| total.checked_mul(extent))
        .ok_or_else(|| nat_error("requested array is too large"))?;
    let serials =
        Tensor::new(vec![f64::NAN; count], shape).map_err(|err| nat_error(err.to_string()))?;
    let mut forwarded = vec![
        Value::Tensor(serials),
        Value::string("ConvertFrom"),
        Value::string("datenum"),
    ];
    forwarded.extend(options);
    let arguments = crate::call::BuiltinArguments::from_borrowed(&forwarded, runtime.as_ref())?;
    datetime_builtin(runtime, arguments).await
}

fn text_scalar(value: &Value) -> Option<String> {
    match value {
        Value::String(_) | Value::CharArray(_) | Value::StringArray(_) => {
            crate::builtins::common::validation::value_text_scalar_string(value)
        }
        _ => None,
    }
}

/// The size forms shared with `zeros`: none (1-by-1), `n` (n-by-n), a size
/// vector, or one extent per dimension. Negative extents are zero.
fn nat_shape(dims: &[Value]) -> crate::BuiltinResult<Vec<usize>> {
    let extent = |value: f64| -> crate::BuiltinResult<usize> {
        if !value.is_finite() || value.fract() != 0.0 {
            return Err(nat_error("size inputs must be integer values"));
        }
        Ok(if value < 0.0 { 0 } else { value as usize })
    };
    let numbers = |value: &Value| -> crate::BuiltinResult<Vec<f64>> {
        match value {
            Value::Num(number) => Ok(vec![*number]),
            Value::Int(number) => Ok(vec![number.to_f64()]),
            Value::Bool(flag) => Ok(vec![f64::from(u8::from(*flag))]),
            Value::Tensor(tensor) => Ok((0..tensor.len())
                .map(|index| {
                    tensor
                        .numeric_value_at(index)
                        .expect("index within tensor")
                        .materialize_f64()
                })
                .collect()),
            _ => Err(nat_error("size inputs must be numeric")),
        }
    };
    match dims {
        [] => Ok(vec![1, 1]),
        [single] => {
            let values = numbers(single)?;
            match values.as_slice() {
                [n] => {
                    let n = extent(*n)?;
                    Ok(vec![n, n])
                }
                [] => Err(nat_error("size vector must have at least two elements")),
                _ => values.into_iter().map(extent).collect(),
            }
        }
        _ => dims
            .iter()
            .map(|value| {
                let values = numbers(value)?;
                match values.as_slice() {
                    [n] => extent(*n),
                    _ => Err(nat_error("each size input must be a scalar")),
                }
            })
            .collect(),
    }
}
