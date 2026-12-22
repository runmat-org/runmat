//! Dictionary queries and value-returning edits in insertion order.
use super::*;
use crate::builtins::table::containers::{
    dictionary_cell_column, dictionary_cells, dictionary_column_in_context,
    dictionary_contains_in_context, dictionary_edit, dictionary_entry_count, dictionary_find,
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
    dictionary_column(runtime.as_ref(), dictionary, rest, "keys", "Keys")
}

fn dictionary_column(
    runtime: Option<&crate::context::RuntimeContext>,
    dictionary: Value,
    rest: crate::call::BuiltinArguments,
    name: &str,
    field: &str,
) -> BuiltinResult<RootedValue> {
    let object = into_dictionary_object(dictionary, name)?;
    let as_cell = match rest.len() {
        0 => false,
        1 if crate::builtins::table::parsing::scalar_text(&rest[0], name)?
            .eq_ignore_ascii_case("cell") =>
        {
            true
        }
        _ => {
            return Err(invalid_argument(format!(
                "{name}: expected an optional cell format"
            )))
        }
    };
    dictionary_column_in_context(runtime, &object, field, as_cell)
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

fn dictionary_option<'a>(
    rest: &'a crate::call::BuiltinArguments,
    name: &str,
    key: &str,
) -> BuiltinResult<Option<&'a Value>> {
    if rest.is_empty() {
        return Ok(None);
    }
    if rest.len() != 2
        || !crate::builtins::table::parsing::scalar_text(&rest[0], name)?.eq_ignore_ascii_case(key)
    {
        return Err(invalid_argument(format!(
            "{name}: expected {key} and a value"
        )));
    }
    Ok(rest.get(1))
}

#[runtime_builtin(
    name = "dictionary.values",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn dictionary_values(
    runtime: Option<crate::context::RuntimeContext>,
    dictionary: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let runtime = runtime.as_ref();
    dictionary_column(runtime, dictionary, rest, "values", "Values")
}

#[runtime_builtin(
    name = "dictionary.lookup",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn dictionary_lookup_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    dictionary: Value,
    keys: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let runtime = runtime.as_ref();
    let object = into_dictionary_object(dictionary, "lookup")?;
    let fallback = dictionary_option(&rest, "lookup", "FallbackValue")?;
    dictionary_find(runtime, &object, &keys, fallback)
}

#[runtime_builtin(
    name = "dictionary.remove",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn dictionary_remove(
    runtime: Option<crate::context::RuntimeContext>,
    dictionary: Value,
    keys: Value,
) -> BuiltinResult<RootedValue> {
    let runtime = runtime.as_ref();
    let object = into_dictionary_object(dictionary, "remove")?;
    let empty = runmat_value::Tensor::new(Vec::new(), vec![0, 0]).map_err(invalid_variable)?;
    dictionary_edit(runtime, object, &keys, Value::Tensor(empty), true)
}

#[runtime_builtin(
    name = "dictionary.insert",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn dictionary_insert(
    runtime: Option<crate::context::RuntimeContext>,
    dictionary: Value,
    keys: Value,
    values: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let runtime = runtime.as_ref();
    let object = into_dictionary_object(dictionary, "insert")?;
    let overwrite = dictionary_option(&rest, "insert", "Overwrite")?
        .map(|v| crate::builtins::table::parsing::zero_one_bool_scalar(v, "insert"))
        .transpose()?
        .unwrap_or(true);
    if crate::builtins::table::parsing::option_value_is_empty(&values) {
        return Err(invalid_argument("insert: a value is required for each key"));
    }
    dictionary_edit(runtime, object, &keys, values, overwrite)
}

#[runtime_builtin(
    name = "dictionary.entries",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn dictionary_entries(
    runtime: Option<crate::context::RuntimeContext>,
    dictionary: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let runtime = runtime.as_ref();
    let object = into_dictionary_object(dictionary, "entries")?;
    let format = match rest.len() {
        0 => "table".to_owned(),
        1 => {
            crate::builtins::table::parsing::scalar_text(&rest[0], "entries")?.to_ascii_lowercase()
        }
        _ => return Err(invalid_argument("entries: expected one optional format")),
    };
    let keys = dictionary_cells(&object, "Keys")?.data();
    let values = dictionary_cells(&object, "Values")?.data();
    let n = keys.len();
    if values.len() != n {
        return Err(invalid_variable("entries: inconsistent dictionary columns"));
    }
    let result = match format.as_str() {
        "table" => {
            let keys = dictionary_column_in_context(runtime, &object, "Keys", false)?;
            let values = dictionary_column_in_context(runtime, &object, "Values", false)?;
            crate::builtins::table::table_from_columns(
                vec!["Key".into(), "Value".into()],
                vec![keys.value().clone(), values.value().clone()],
            )?
        }
        "cell" => Value::Cell(
            runmat_value::CellArray::new(keys.iter().chain(values.iter()).cloned().collect(), n, 2)
                .map_err(invalid_variable)?,
        ),
        "struct" => {
            let rows = keys.iter().zip(values.iter()).map(|(k, v)| {
                let mut row = runmat_value::UnboundedStructValueBuilder::new();
                row.insert("Key", k.clone());
                row.insert("Value", v.clone());
                row.finish()
            });
            if n == 1 {
                Value::Struct(rows.into_iter().next().unwrap())
            } else {
                Value::StructArray(
                    if n == 0 {
                        runmat_value::StructArray::empty(
                            vec!["Key".into(), "Value".into()],
                            vec![0, 1],
                        )
                    } else {
                        runmat_value::StructArray::new(rows.collect(), vec![n, 1])
                    }
                    .map_err(invalid_variable)?,
                )
            }
        }
        _ => return Err(invalid_argument("entries: expected table, struct or cell")),
    };
    rooted(runtime, result)
}

#[runtime_builtin(
    name = "configureDictionary",
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn configure_dictionary(key: Value, value: Value) -> BuiltinResult<Value> {
    use crate::builtins::table::parsing::scalar_text;
    let k = scalar_text(&key, "configureDictionary")?;
    let v = scalar_text(&value, "configureDictionary")?;
    crate::builtins::table::ensure_table_class_registered();
    crate::builtins::table::containers::configured_dictionary(&k, &v)
}

#[runtime_builtin(
    name = "dictionary.isConfigured",
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn dictionary_is_configured(dictionary: Value) -> BuiltinResult<Value> {
    let object = into_dictionary_object(dictionary, "isConfigured")?;
    Ok(Value::Bool(
        object.property("KeyPrototype").is_some() || dictionary_entry_count(&object)? != 0,
    ))
}

#[runtime_builtin(
    name = "dictionary.types",
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn dictionary_types(dictionary: Value) -> BuiltinResult<Value> {
    let object = into_dictionary_object(dictionary, "types")?;
    let class = |field: &str, prop: &str| -> BuiltinResult<Value> {
        if dictionary_cell_column(&object, field) {
            return Ok(Value::String("cell".into()));
        }
        Ok(Value::String(
            match dictionary_cells(&object, field)?
                .data()
                .first()
                .or_else(|| object.property(prop))
            {
                Some(v) => {
                    crate::builtins::introspection::class_identity::class_name_for_value(v).into()
                }
                None => runmat_value::StringElement::Missing,
            },
        ))
    };
    let key = class("Keys", "KeyPrototype")?;
    match crate::output_count::current_output_count().unwrap_or(1) {
        0 => Ok(Value::output_list(vec![])),
        1 => Ok(key),
        2 => Ok(Value::output_list(vec![
            key,
            class("Values", "ValuePrototype")?,
        ])),
        _ => Err(invalid_argument("types: expected at most two outputs")),
    }
}
