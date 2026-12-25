use runmat_builtins::{
    BuiltinErrorDescriptor, INPUTNAME_ERROR_ARGUMENT_EXCEEDS_INPUTS,
    INPUTNAME_ERROR_ARGUMENT_INVALID, INPUTNAME_ERROR_NOT_ENOUGH_INPUTS,
    INPUTNAME_ERROR_TOO_MANY_INPUTS,
};
use runmat_value::CharArray;
use runmat_value::Value;

use crate::builtins::common::tensor;

fn descriptor_error(error: &'static BuiltinErrorDescriptor) -> crate::RuntimeError {
    crate::runtime_descriptor_error("inputname", error)
}

fn numeric_index(value: &Value) -> Option<usize> {
    if let Value::Int(value) = value {
        let index = value.try_to_usize()?;
        return (index >= 1).then_some(index);
    }
    if let Value::Tensor(tensor) = value {
        if !tensor::is_scalar_tensor(tensor) {
            return None;
        }
        if let Some(storage) = tensor.integer_storage() {
            let index = storage.value_at(0)?.try_to_usize()?;
            return (index >= 1).then_some(index);
        }
    }
    let n = match value {
        Value::Num(value) => *value,
        Value::Tensor(tensor) if tensor::is_scalar_tensor(tensor) => {
            tensor::tensor_value_f64(tensor, 0)
        }
        _ => return None,
    };
    if !n.is_finite()
        || n < 1.0
        || n.fract() != 0.0
        || n > usize::MAX as f64
        || (usize::BITS == 64 && n == usize::MAX as f64)
    {
        return None;
    }
    Some(n as usize)
}

fn is_simple_identifier(text: &str) -> bool {
    let mut chars = text.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first == '_' || first.is_ascii_alphabetic()) {
        return false;
    }
    chars.all(|ch| ch == '_' || ch.is_ascii_alphanumeric())
}

fn contains_comma_list_indexing(text: &str) -> bool {
    let chars = text.char_indices().collect::<Vec<_>>();
    let mut quote = None;
    let mut previous_non_whitespace = None;
    let mut index = 0;
    while index < chars.len() {
        let (_, ch) = chars[index];
        if let Some(active_quote) = quote {
            if ch == active_quote {
                if index + 1 < chars.len() && chars[index + 1].1 == active_quote {
                    index += 2;
                    continue;
                }
                quote = None;
            }
            index += 1;
            continue;
        }
        if ch == '\'' || ch == '"' {
            quote = Some(ch);
            index += 1;
            continue;
        }
        if ch == '{'
            && previous_non_whitespace.is_some_and(|previous: char| {
                previous == '_'
                    || previous.is_ascii_alphanumeric()
                    || matches!(previous, ')' | ']' | '}')
            })
        {
            return true;
        }
        if ch == '.' {
            let remaining = chars[index + 1..]
                .iter()
                .map(|(_, ch)| *ch)
                .collect::<Vec<_>>();
            let next = remaining.iter().copied().find(|ch| !ch.is_whitespace());
            if previous_non_whitespace.is_some_and(|previous: char| {
                previous == '_'
                    || previous.is_ascii_alphabetic()
                    || matches!(previous, ')' | ']' | '}')
            }) && next == Some('(')
            {
                return true;
            }
            if previous_non_whitespace.is_some_and(|previous: char| {
                previous == '_'
                    || previous.is_ascii_alphabetic()
                    || matches!(previous, ')' | ']' | '}')
            }) && next.is_some_and(|next| next == '_' || next.is_ascii_alphabetic())
            {
                let after_member = remaining
                    .iter()
                    .skip_while(|ch| ch.is_whitespace())
                    .skip_while(|ch| **ch == '_' || ch.is_ascii_alphanumeric())
                    .copied()
                    .find(|ch| !ch.is_whitespace());
                if after_member != Some('(') {
                    return true;
                }
            }
        }
        if !ch.is_whitespace() {
            previous_non_whitespace = Some(ch);
        }
        index += 1;
    }
    false
}

#[cfg(test)]
pub(crate) fn dispatch_inputname(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    dispatch_inputname_in_context(None, args)
}

#[cfg(test)]
pub(crate) fn dispatch_inputname_in_context(
    runtime: Option<&crate::context::RuntimeContext>,
    args: Vec<Value>,
) -> crate::BuiltinResult<Value> {
    dispatch_inputname_arguments(
        runtime,
        crate::call::FunctionArgumentView::from_slice(&args),
    )
}

fn dispatch_inputname_arguments(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::FunctionArgumentView<'_>,
) -> crate::BuiltinResult<Value> {
    match args.len() {
        0 => return Err(descriptor_error(&INPUTNAME_ERROR_NOT_ENOUGH_INPUTS)),
        1 => {}
        _ => return Err(descriptor_error(&INPUTNAME_ERROR_TOO_MANY_INPUTS)),
    }
    let index = numeric_index(&args[0])
        .ok_or_else(|| descriptor_error(&INPUTNAME_ERROR_ARGUMENT_INVALID))?;
    let callsite = crate::callsite::current_function_input_callsite()
        .ok_or_else(|| descriptor_error(&INPUTNAME_ERROR_ARGUMENT_EXCEEDS_INPUTS))?;
    let actual_inputs = runtime
        .and_then(|runtime| runtime.invocation_arity())
        .and_then(|arity| arity.function_counts())
        .map_or(callsite.arg_spans.len(), |(inputs, _)| inputs);
    if index > actual_inputs {
        return Err(descriptor_error(&INPUTNAME_ERROR_ARGUMENT_EXCEEDS_INPUTS));
    }
    let follows_comma_list = (0..index).any(|arg_index| {
        crate::callsite::function_input_arg_text(arg_index)
            .is_some_and(|text| contains_comma_list_indexing(text.trim()))
    });
    let text = crate::callsite::function_input_arg_text(index - 1)
        .map(|text| text.trim().to_string())
        .filter(|text| !follows_comma_list && is_simple_identifier(text))
        .unwrap_or_default();
    if text.is_empty() {
        Ok(Value::CharArray(
            CharArray::from_code_units(Vec::new(), 0, 0).expect("valid empty character array"),
        ))
    } else {
        Ok(Value::CharArray(CharArray::new_row(&text)))
    }
}

#[runmat_macros::runtime_builtin(
    name = "inputname",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::introspection::inputname"
)]
pub fn inputname_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    dispatch_inputname_arguments(runtime.as_ref(), args.view())
}

#[cfg(test)]
mod tests;
