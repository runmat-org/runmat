//! `validatestring`: match text against a list of valid values with MATLAB
//! messages and identifiers (www.mathworks.com/help/matlab/ref/validatestring.html).
//!
//! Matching is case-insensitive and accepts a leading part of a valid value.
//! An exact match wins; several partial matches return the shortest when each
//! contains it, and are ambiguous otherwise. The result is a string scalar
//! when the valid values are a string array and a character vector when they
//! are a cell array of character vectors.
use super::{BuiltinResult, Value};
use runmat_builtins::{
    VALIDATE_STRING_CATALOG_ENTRY, VALIDATE_STRING_ERROR_OUTPUTS, VALIDATE_STRING_ERROR_USAGE,
};
use runmat_value::CharArray;

const NAME: &str = "validatestring";

#[runmat_macros::runtime_builtin(
    name = "validatestring",
    binding_variant = "default",
    builtin_path = "crate::builtins::common::validation::validate_string"
)]
async fn builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    evaluate(args).await
}

fn usage(message: impl Into<String>) -> crate::RuntimeError {
    crate::build_runtime_error(format!("{NAME}: {}", message.into()))
        .with_builtin(NAME)
        .with_identifier(
            VALIDATE_STRING_ERROR_USAGE
                .identifier
                .expect("validatestring usage identifier"),
        )
        .build()
}

#[derive(Default)]
struct Context {
    func_name: Option<String>,
    var_name: Option<String>,
    arg_index: Option<usize>,
}

impl Context {
    fn subject(&self) -> String {
        match (self.arg_index, self.var_name.as_deref()) {
            (None, None) => "input".to_string(),
            (Some(index), None) => format!("input number {index}"),
            (None, Some(name)) => name.to_string(),
            (Some(index), Some(name)) => format!("input number {index}, {name},"),
        }
    }

    fn error(&self, key: &str, message: String) -> crate::RuntimeError {
        let identifier = match self.func_name.as_deref() {
            Some(func) => format!("MATLAB:{func}:{key}"),
            None => format!("MATLAB:{key}"),
        };
        crate::build_runtime_error(message)
            .with_builtin(NAME)
            .with_identifier(identifier)
            .build()
    }
}

/// One text scalar, or `None` for other values.
fn text_scalar(value: &Value) -> Option<String> {
    match value {
        Value::String(_) | Value::CharArray(_) | Value::StringArray(_) => {
            super::value_text_scalar_string(value)
        }
        _ => None,
    }
}

/// `funcName` or `varName`: '' and a missing string are ignored.
fn optional_name(value: &Value, what: &str) -> BuiltinResult<Option<String>> {
    if let Value::String(runmat_value::StringElement::Missing) = value {
        return Ok(None);
    }
    if let Value::CharArray(chars) = value {
        if chars.data().is_empty() {
            return Ok(None);
        }
    }
    let text = text_scalar(value).ok_or_else(|| {
        usage(format!(
            "{what} must be a character vector or string scalar"
        ))
    })?;
    Ok((!text.is_empty()).then_some(text))
}

fn arg_index(value: &Value) -> BuiltinResult<usize> {
    let number = match value {
        Value::Num(number) => *number,
        Value::Int(number) => number.to_f64(),
        Value::Tensor(tensor) if tensor.len() == 1 => tensor
            .numeric_value_at(0)
            .expect("scalar tensor")
            .materialize_f64(),
        _ => f64::NAN,
    };
    if number.is_finite() && number >= 1.0 && number.fract() == 0.0 {
        Ok(number as usize)
    } else {
        Err(usage("argIdx must be a positive integer"))
    }
}

fn parse_context(rest: &[&Value]) -> BuiltinResult<Context> {
    let mut context = Context::default();
    match rest {
        [] => {}
        [single] => {
            if matches!(
                single,
                Value::String(_) | Value::CharArray(_) | Value::StringArray(_)
            ) {
                context.func_name = optional_name(single, "funcName")?;
            } else {
                context.arg_index = Some(arg_index(single)?);
            }
        }
        [func, var] => {
            context.func_name = optional_name(func, "funcName")?;
            context.var_name = optional_name(var, "varName")?;
        }
        [func, var, index] => {
            context.func_name = optional_name(func, "funcName")?;
            context.var_name = optional_name(var, "varName")?;
            context.arg_index = Some(arg_index(index)?);
        }
        _ => return Err(usage("too many input arguments")),
    }
    Ok(context)
}

/// The valid values and whether the result is a string scalar.
fn valid_values(value: &Value) -> BuiltinResult<(Vec<String>, bool)> {
    let invalid =
        || usage("validStrings must be a string array or a cell array of character vectors");
    match value {
        Value::String(runmat_value::StringElement::Text(text)) => {
            Ok((vec![text.to_string()], true))
        }
        Value::StringArray(array) => array
            .data()
            .iter()
            .map(|element| match element {
                runmat_value::StringElement::Text(text) => Ok(text.to_string()),
                runmat_value::StringElement::Missing => Err(invalid()),
            })
            .collect::<BuiltinResult<Vec<_>>>()
            .map(|values| (values, true)),
        Value::Cell(cell) => cell
            .data()
            .iter()
            .map(|element| match element {
                Value::CharArray(chars) if chars.rows <= 1 => {
                    text_scalar(element).ok_or_else(invalid)
                }
                _ => Err(invalid()),
            })
            .collect::<BuiltinResult<Vec<_>>>()
            .map(|values| (values, false)),
        _ => Err(invalid()),
    }
}

pub(super) fn quoted_choice(name: &str) -> String {
    format!("'{}'", name.replace('\'', "''"))
}

/// The matched valid value: exact (ignoring case), the only partial match, or
/// the shortest partial match when every partial match contains it.
fn choose<'v>(text: &str, valid: &'v [String]) -> Result<&'v str, bool> {
    let wanted = text.to_lowercase();
    let candidates: Vec<&String> = if wanted.is_empty() {
        Vec::new()
    } else {
        valid
            .iter()
            .filter(|value| value.to_lowercase().starts_with(&wanted))
            .collect()
    };
    if let Some(exact) = candidates
        .iter()
        .find(|value| value.to_lowercase() == wanted)
    {
        return Ok(exact.as_str());
    }
    match candidates.as_slice() {
        [] => Err(false),
        [only] => Ok(only.as_str()),
        _ => {
            let shortest = candidates
                .iter()
                .min_by_key(|value| value.chars().count())
                .expect("several candidates");
            let needle = shortest.to_lowercase();
            if candidates
                .iter()
                .all(|value| value.to_lowercase().contains(&needle))
            {
                Ok(shortest.as_str())
            } else {
                Err(true)
            }
        }
    }
}

pub(super) async fn evaluate(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    super::admission::inputs(
        &VALIDATE_STRING_CATALOG_ENTRY,
        &VALIDATE_STRING_ERROR_OUTPUTS,
        args.view(),
    )?;
    let view = args.view();
    let inputs: Vec<&Value> = view.iter().collect();
    if inputs.len() < 2 {
        return Err(usage("not enough input arguments"));
    }
    let (valid, string_result) = valid_values(inputs[1])?;
    let context = parse_context(&inputs[2..])?;
    let input = crate::dispatcher::gather_if_needed_async(inputs[0]).await?;
    let text = match &input {
        Value::CharArray(chars) if chars.rows <= 1 => text_scalar(&input),
        Value::String(runmat_value::StringElement::Text(_)) => text_scalar(&input),
        Value::StringArray(array) if array.data().len() == 1 => text_scalar(&input),
        _ => None,
    };
    let Some(text) = text else {
        return Err(context.error(
            "invalidType",
            format!(
                "Expected {} to be one of these types:\n\nchar, string\n\nInstead its type was {}.",
                context.subject(),
                crate::builtins::introspection::class_identity::class_name_for_value(&input)
            ),
        ));
    };
    let shown = if matches!(input, Value::CharArray(_)) {
        quoted_choice(&text)
    } else {
        text.clone()
    };
    let listed = valid
        .iter()
        .map(|name| quoted_choice(name))
        .collect::<Vec<_>>()
        .join(", ");
    match choose(&text, &valid) {
        Ok(matched) => Ok(if string_result {
            Value::string(matched)
        } else {
            Value::CharArray(CharArray::new_row(matched))
        }),
        Err(ambiguous) => {
            let (key, outcome) = if ambiguous {
                ("ambiguousStringChoice", "matched more than one valid value")
            } else {
                (
                    "unrecognizedStringChoice",
                    "did not match any of the valid values",
                )
            };
            Err(context.error(
                key,
                format!(
                    "Expected {} to match one of these values:\n\n{listed}\n\nThe input, {shown}, {outcome}.",
                    context.subject()
                ),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::StringArray;

    fn strings(values: &[&str]) -> Value {
        Value::StringArray(
            StringArray::new(
                values.iter().map(|value| value.to_string()).collect(),
                vec![1, values.len()],
            )
            .unwrap(),
        )
    }

    fn call(args: Vec<Value>) -> BuiltinResult<Value> {
        let args = crate::execution::RootedValues::new(args).unwrap().into();
        futures::executor::block_on(evaluate(args))
    }

    /// The page's "Validate Text" examples.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn page_matching_examples() {
        let valid = strings(&["wind", "wonder", "when"]);
        let matched = call(vec![Value::string("wind"), valid.clone()]).unwrap();
        assert_eq!(matched, Value::string("wind"));
        let matched = call(vec![Value::string("WON"), valid]).unwrap();
        assert_eq!(matched, Value::string("wonder"));
        let error = call(vec![
            Value::string("show"),
            strings(&["showcase", "show up", "showtimes"]),
        ])
        .unwrap_err();
        assert_eq!(
            error.message(),
            "Expected input to match one of these values:\n\n'showcase', 'show up', 'showtimes'\n\nThe input, show, matched more than one valid value."
        );
        assert_eq!(error.identifier(), Some("MATLAB:ambiguousStringChoice"));
        let matched = call(vec![
            Value::string("rig"),
            strings(&["righteously", "right", "righteous"]),
        ])
        .unwrap();
        assert_eq!(matched, Value::string("right"));
    }
}
