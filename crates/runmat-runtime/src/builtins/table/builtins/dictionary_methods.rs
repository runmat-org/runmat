//! Dictionary queries called as functions: `keys(d)`, `keys(d, "cell")`,
//! `isKey(d, k)` and `numEntries(d)`
//! (www.mathworks.com/help/matlab/ref/dictionary.keys.html,
//! .../ref/dictionary.iskey.html, .../ref/dictionary.numentries.html).
use super::*;
use crate::builtins::table::containers::{
    dictionary_contains_in_context, dictionary_entry_count, dictionary_keys_in_context,
    into_dictionary_object,
};
use crate::execution::RootedValue;
use runmat_macros::runtime_builtin;

fn rooted(
    runtime: Option<&crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    match runtime {
        Some(runtime) => RootedValue::in_context(value, runtime),
        None => RootedValue::new(value).map_err(|error| error.into_runtime_error()),
    }
}

#[runtime_builtin(
    name = "dictionary.keys",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn dictionary_keys(
    runtime: Option<crate::context::RuntimeContext>,
    dictionary: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let object = into_dictionary_object(dictionary, "keys")?;
    let supplied: Vec<Value> = rest.iter().cloned().collect();
    let as_cell = match supplied.as_slice() {
        [] => false,
        [option] => {
            let text = crate::builtins::table::parsing::scalar_text(option, "keys")?;
            if !text.eq_ignore_ascii_case("cell") {
                return Err(invalid_argument(format!(
                    "keys: the second argument must be \"cell\", got \"{text}\""
                )));
            }
            true
        }
        _ => return Err(invalid_argument("keys: too many input arguments")),
    };
    dictionary_keys_in_context(runtime.as_ref(), &object, as_cell)
}

#[runtime_builtin(
    name = "dictionary.isKey",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn dictionary_is_key(
    runtime: Option<crate::context::RuntimeContext>,
    dictionary: Value,
    keys: Value,
) -> BuiltinResult<RootedValue> {
    let object = into_dictionary_object(dictionary, "isKey")?;
    dictionary_contains_in_context(runtime.as_ref(), &object, &keys)
}

#[runtime_builtin(
    name = "dictionary.numEntries",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn dictionary_num_entries(
    runtime: Option<crate::context::RuntimeContext>,
    dictionary: Value,
) -> BuiltinResult<RootedValue> {
    let object = into_dictionary_object(dictionary, "numEntries")?;
    rooted(
        runtime.as_ref(),
        Value::Num(dictionary_entry_count(&object)? as f64),
    )
}
