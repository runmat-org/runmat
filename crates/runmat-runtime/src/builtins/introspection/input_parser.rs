//! MATLAB-compatible `inputParser` positional and name-value parsing.

use runmat_builtins::BuiltinErrorDescriptor;
use runmat_macros::runtime_builtin;
use runmat_value::{CellArray, CharArray, HandleRef, StructValue, Value};

use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const CLASS_IDENTITY: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("inputParser");
const INPUT_PARSER_NAME: &str = "inputParser";
const ADD_PARAMETER_NAME: &str = "addParameter";
const PARSE_NAME: &str = "parse";
const ARGUMENT_NAMES: &str = "Parameters";
const USING_DEFAULTS: &str = "UsingDefaults";
const RESULTS_PROPERTY: &str = "Results";
const VALIDATORS_PROPERTY: &str = "__runmat_inputParser_validators";
const OPTIONAL_PROPERTY: &str = "__runmat_inputParser_optional";
const REQUIRED_PROPERTY: &str = "__runmat_inputParser_required";
const PARAMETERS_PROPERTY: &str = "__runmat_inputParser_parameters";

use runmat_builtins::{
    INPUT_PARSER_ERROR_DUPLICATE_PARAMETER, INPUT_PARSER_ERROR_INVALID_PARSER,
    INPUT_PARSER_ERROR_NAME_VALUE_PAIRS, INPUT_PARSER_ERROR_PARAMETER_NAME,
    INPUT_PARSER_ERROR_UNKNOWN_PARAMETER, INPUT_PARSER_ERROR_VALIDATION,
};

fn input_parser_error(
    builtin: &'static str,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    input_parser_error_with_detail(builtin, error, "")
}

fn input_parser_error_with_detail(
    builtin: &'static str,
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    let detail = detail.as_ref().trim();
    let message = if detail.is_empty() {
        error.message.to_string()
    } else {
        format!("{}: {detail}", error.message)
    };
    parser_diagnostic(builtin, error, message)
}

fn parser_diagnostic(
    builtin: &'static str,
    error: &'static BuiltinErrorDescriptor,
    message: String,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(builtin);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn text_scalar<'a>(
    value: &'a Value,
    builtin: &'static str,
) -> BuiltinResult<std::borrow::Cow<'a, str>> {
    match value {
        Value::String(runmat_value::StringElement::Text(text)) => {
            Ok(std::borrow::Cow::Borrowed(text.as_str()))
        }
        Value::StringArray(strings)
            if strings.data().len() == 1 && !strings.data()[0].is_missing() =>
        {
            Ok(std::borrow::Cow::Borrowed(
                strings.data()[0]
                    .text_ref()
                    .expect("checked nonmissing scalar string")
                    .as_str(),
            ))
        }
        Value::CharArray(chars) if chars.rows == 1 => Ok(std::borrow::Cow::Owned(
            super::text::decode_utf16_with_error(chars.data(), || {
                input_parser_error(builtin, &INPUT_PARSER_ERROR_PARAMETER_NAME)
            })?,
        )),
        _ => Err(input_parser_error(
            builtin,
            &INPUT_PARSER_ERROR_PARAMETER_NAME,
        )),
    }
}

fn validate_parameter_name(value: &Value) -> BuiltinResult<()> {
    match value {
        Value::String(runmat_value::StringElement::Text(_)) => Ok(()),
        Value::StringArray(strings)
            if strings.data().len() == 1 && !strings.data()[0].is_missing() =>
        {
            Ok(())
        }
        Value::CharArray(chars) if chars.rows == 1 => {
            super::text::decode_utf16_with_error(chars.data(), || {
                input_parser_error(PARSE_NAME, &INPUT_PARSER_ERROR_PARAMETER_NAME)
            })?;
            Ok(())
        }
        _ => Err(input_parser_error(
            PARSE_NAME,
            &INPUT_PARSER_ERROR_PARAMETER_NAME,
        )),
    }
}

const UNMATCHED: &str = "Unmatched";
const FLAGS: [(&str, bool); 4] = [
    ("CaseSensitive", false),
    ("PartialMatching", true),
    ("KeepUnmatched", false),
    ("StructExpand", true),
];

pub(crate) fn is_setting(obj: &runmat_value::ObjectInstance, field: &str) -> bool {
    obj.class_name().is(CLASS_IDENTITY)
        && obj.property(PARAMETERS_PROPERTY).is_some()
        && FLAGS.iter().any(|(key, _)| *key == field)
}

pub(crate) fn setting_value(value: &Value) -> BuiltinResult<Value> {
    match crate::builtins::common::tensor::scalar_f64_from_host_value(value)
        .ok()
        .flatten()
    {
        Some(0.) => Ok(Value::Bool(false)),
        Some(1.) => Ok(Value::Bool(true)),
        _ => Err(input_parser_error_with_detail(
            INPUT_PARSER_NAME,
            &INPUT_PARSER_ERROR_VALIDATION,
            "expected a logical scalar or 0 or 1",
        )),
    }
}

fn flag(obj: &runmat_value::ObjectInstance, field: &str) -> bool {
    matches!(obj.property(field), Some(Value::Bool(true)))
}

fn same_name(a: &str, b: &str, sensitive: bool) -> bool {
    a == b || (!sensitive && a.eq_ignore_ascii_case(b))
}

/// Exact names take precedence over every abbreviation. A non-unique
/// prefix follows the same KeepUnmatched policy as an unknown name.
fn resolve_name<'a>(
    keys: &'a [String],
    name: &str,
    sensitive: bool,
    partial: bool,
) -> Option<&'a str> {
    if let Some(key) = keys.iter().find(|k| same_name(k, name, sensitive)) {
        return Some(key);
    }
    if !partial || name.is_empty() {
        return None;
    }
    let mut candidates = keys.iter().filter(|k| {
        k.get(..name.len())
            .is_some_and(|prefix| same_name(prefix, name, sensitive))
    });
    let first = candidates.next()?;
    candidates.next().is_none().then_some(first.as_str())
}

fn parser_handle(value: &Value, builtin: &'static str) -> BuiltinResult<HandleRef> {
    match value {
        Value::HandleObject(handle) if handle.class_name.is(CLASS_IDENTITY) => {
            if crate::is_handle_valid(handle) {
                Ok(handle.clone())
            } else {
                Err(input_parser_error(
                    builtin,
                    &INPUT_PARSER_ERROR_INVALID_PARSER,
                ))
            }
        }
        _ => Err(input_parser_error(
            builtin,
            &INPUT_PARSER_ERROR_INVALID_PARSER,
        )),
    }
}

fn with_parser_object_mut<R>(
    parser: &Value,
    builtin: &'static str,
    f: impl FnOnce(&mut runmat_value::ObjectInstance) -> BuiltinResult<R>,
) -> BuiltinResult<R> {
    let handle = parser_handle(parser, builtin)?;
    runmat_gc::gc_with_value_mut(&handle.target, |target| -> BuiltinResult<R> {
        let Value::Object(obj) = target else {
            return Err(input_parser_error(
                builtin,
                &INPUT_PARSER_ERROR_INVALID_PARSER,
            ));
        };
        if !obj.class_name().is(CLASS_IDENTITY) {
            return Err(input_parser_error(
                builtin,
                &INPUT_PARSER_ERROR_INVALID_PARSER,
            ));
        }
        let result = f(obj);
        for key in [
            VALIDATORS_PROPERTY,
            PARAMETERS_PROPERTY,
            RESULTS_PROPERTY,
            UNMATCHED,
            USING_DEFAULTS,
        ] {
            if let Some(value) = obj.property(key) {
                runmat_gc::gc_record_handle_write(&handle.target, value);
            }
        }
        result
    })
    .map_err(|err| {
        input_parser_error_with_detail(
            builtin,
            &INPUT_PARSER_ERROR_INVALID_PARSER,
            format!("invalid handle target: {err}"),
        )
    })?
}

fn parameters(
    obj: &runmat_value::ObjectInstance,
    builtin: &'static str,
) -> BuiltinResult<StructValue> {
    match obj.property(PARAMETERS_PROPERTY) {
        Some(Value::Struct(parameters)) => Ok(parameters.clone()),
        _ => Err(input_parser_error_with_detail(
            builtin,
            &INPUT_PARSER_ERROR_INVALID_PARSER,
            "parser storage is corrupted",
        )),
    }
}

pub(crate) fn is_read_only_property(obj: &runmat_value::ObjectInstance, field: &str) -> bool {
    obj.class_name().is(CLASS_IDENTITY)
        && obj.property(PARAMETERS_PROPERTY).is_some()
        && matches!(
            field,
            ARGUMENT_NAMES | RESULTS_PROPERTY | USING_DEFAULTS | UNMATCHED
        )
}

fn default_names(names: Vec<Value>) -> BuiltinResult<Value> {
    let count = names.len();
    CellArray::new(names, usize::from(count != 0), count)
        .map(Value::Cell)
        .map_err(|message| {
            build_runtime_error(message)
                .with_builtin(INPUT_PARSER_NAME)
                .build()
        })
}

#[runtime_builtin(
    name = "inputParser",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::introspection::input_parser"
)]
async fn input_parser_builtin(
    runtime: Option<crate::context::RuntimeContext>,
) -> BuiltinResult<crate::execution::RootedValue> {
    let fields = [
        (RESULTS_PROPERTY, Value::Struct(StructValue::new())),
        (UNMATCHED, Value::Struct(StructValue::new())),
        (USING_DEFAULTS, default_names(Vec::new())?),
        (ARGUMENT_NAMES, default_names(Vec::new())?),
        (REQUIRED_PROPERTY, default_names(Vec::new())?),
        (OPTIONAL_PROPERTY, default_names(Vec::new())?),
        (PARAMETERS_PROPERTY, Value::Struct(StructValue::new())),
        (VALIDATORS_PROPERTY, Value::Struct(StructValue::new())),
    ];
    let flags = FLAGS.map(|(k, v)| (k, Value::Bool(v)));
    let object = crate::execution::object::construct_object_from_borrowed_fields(
        runtime.as_ref(),
        CLASS_IDENTITY.display_name(),
        fields
            .iter()
            .chain(flags.iter())
            .map(|(name, value)| (*name, value)),
    )?;
    let Value::Object(instance) = object.value() else {
        unreachable!("constructed parser object")
    };
    let class_name = instance.class_name_owner().clone();
    object.with_owned(|value| {
        let target = runmat_gc::gc_allocate_rooted(value).map_err(|err| {
            input_parser_error_with_detail(
                INPUT_PARSER_NAME,
                &INPUT_PARSER_ERROR_INVALID_PARSER,
                err.to_string(),
            )
        })?;
        crate::execution::RootedValue::in_optional_context(
            Value::HandleObject(HandleRef {
                class_name,
                target: target.handle(),
                valid: true,
            }),
            runtime.as_ref(),
        )
    })
}

#[runtime_builtin(
    name = "addParamValue",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::introspection::input_parser"
)]
async fn add_param_value_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    parser: Value,
    name: Value,
    default: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    add_parameter_builtin(runtime, parser, name, default, rest).await
}

#[runtime_builtin(
    name = "addParameter",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::introspection::input_parser"
)]
async fn add_parameter_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    parser: Value,
    name: Value,
    default: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    register(
        runtime,
        parser,
        name,
        Some(default),
        rest,
        ADD_PARAMETER_NAME,
    )
}

#[runtime_builtin(
    name = "addRequired",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::introspection::input_parser"
)]
async fn add_required_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    parser: Value,
    name: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    register(runtime, parser, name, None, rest, "addRequired")
}

#[runtime_builtin(
    name = "addOptional",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::introspection::input_parser"
)]
async fn add_optional_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    parser: Value,
    name: Value,
    default: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    register(runtime, parser, name, Some(default), rest, "addOptional")
}

fn positional_names<'a>(
    obj: &'a runmat_value::ObjectInstance,
    property: &str,
) -> BuiltinResult<&'a CellArray> {
    match obj.property(property) {
        Some(Value::Cell(names)) => Ok(names),
        _ => Err(input_parser_error(
            PARSE_NAME,
            &INPUT_PARSER_ERROR_INVALID_PARSER,
        )),
    }
}

fn register(
    runtime: Option<crate::context::RuntimeContext>,
    parser: Value,
    name: Value,
    default: Option<Value>,
    rest: crate::call::BuiltinArguments,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    if rest.len() > 1 || rest.get(0).is_some_and(|v| !v.is_function_handle()) {
        return Err(input_parser_error(builtin, &INPUT_PARSER_ERROR_VALIDATION));
    }
    let name = text_scalar(&name, builtin)?;
    with_parser_object_mut(&parser, builtin, |obj| {
        let parameters = parameters(obj, builtin)?;
        let sensitive = flag(obj, "CaseSensitive");
        if parameters
            .field_names()
            .any(|key| same_name(key, &name, sensitive))
            || positional_names(obj, REQUIRED_PROPERTY)?
                .data()
                .iter()
                .any(|key| text_scalar(key, builtin).is_ok_and(|k| same_name(&k, &name, sensitive)))
        {
            return Err(input_parser_error_with_detail(
                builtin,
                &INPUT_PARSER_ERROR_DUPLICATE_PARAMETER,
                format!("'{name}'"),
            ));
        }
        let argument = Value::CharArray(CharArray::new_row(name.as_ref()));
        let mut names = positional_names(obj, ARGUMENT_NAMES)?.data().to_vec();
        names.push(argument.clone());
        let argument_names = default_names(names)?;
        let position = match builtin {
            "addOptional" => Some(OPTIONAL_PROPERTY),
            "addRequired" => Some(REQUIRED_PROPERTY),
            _ => None,
        };
        let positional = if let Some(property) = position {
            let mut names = positional_names(obj, property)?.data().to_vec();
            names.push(argument);
            Some((property, default_names(names)?))
        } else {
            None
        };

        let prepared =
            crate::execution::structure::construct_struct_from_fields_in_optional_context(
                runtime.as_ref(),
                parameters
                    .fields
                    .iter()
                    .chain(default.iter().map(|v| (name.as_ref(), v))),
            )?;
        let validators = if let Some(callback) = rest.get(0) {
            let Some(Value::Struct(existing)) = obj.property(VALIDATORS_PROPERTY) else {
                return Err(input_parser_error(
                    builtin,
                    &INPUT_PARSER_ERROR_INVALID_PARSER,
                ));
            };
            Some(
                crate::execution::structure::construct_struct_from_fields_in_optional_context(
                    runtime.as_ref(),
                    existing
                        .fields
                        .iter()
                        .chain(std::iter::once((name.as_ref(), callback))),
                )?,
            )
        } else {
            None
        };
        let fields = [
            (PARAMETERS_PROPERTY, prepared.value()),
            (ARGUMENT_NAMES, &argument_names),
            (RESULTS_PROPERTY, prepared.value()),
        ];
        publish_parser_fields(
            runtime.as_ref(),
            obj,
            fields
                .into_iter()
                .chain(positional.iter().map(|(property, v)| (*property, v)))
                .chain(validators.iter().map(|v| (VALIDATORS_PROPERTY, v.value()))),
            builtin,
        )?;
        Ok(())
    })?;
    Ok(parser)
}

fn rejected_value(name: &str, callback: &Value) -> RuntimeError {
    let Ok(function) = super::function_handle_text::function_handle_text(callback) else {
        return input_parser_error_with_detail(PARSE_NAME, &INPUT_PARSER_ERROR_VALIDATION, name);
    };
    parser_diagnostic(
        PARSE_NAME,
        &INPUT_PARSER_ERROR_VALIDATION,
        format!("The value of '{name}' is invalid. It must satisfy the function: {function}."),
    )
}

async fn accepts(
    runtime: Option<&crate::context::RuntimeContext>,
    callback: &Value,
    value: &Value,
) -> BuiltinResult<bool> {
    let result = match runtime {
        Some(rt) => {
            crate::call_feval_async_with_outputs_in_context(
                rt,
                callback.clone(),
                std::slice::from_ref(value),
                1,
            )
            .await?
        }
        None => {
            crate::call_feval_async_with_outputs(callback.clone(), std::slice::from_ref(value), 1)
                .await?
        }
    };
    crate::condition::logical_truth_from_value(result.value(), PARSE_NAME).await
}

#[runtime_builtin(
    name = "parse",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::introspection::input_parser"
)]
async fn parse_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    parser: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    // Release the GC borrow before invoking any user callback.
    let (validators, required, optional, keys, [sensitive, partial, keep, expand]) =
        with_parser_object_mut(&parser, PARSE_NAME, |obj| {
            let Some(Value::Struct(validators)) = obj.property(VALIDATORS_PROPERTY) else {
                return Err(input_parser_error(
                    PARSE_NAME,
                    &INPUT_PARSER_ERROR_INVALID_PARSER,
                ));
            };
            Ok((
                validators.clone(),
                positional_names(obj, REQUIRED_PROPERTY)?.clone(),
                positional_names(obj, OPTIONAL_PROPERTY)?.clone(),
                parameters(obj, PARSE_NAME)?
                    .field_names()
                    .map(str::to_owned)
                    .collect::<Vec<_>>(),
                FLAGS.map(|(key, _)| flag(obj, key)),
            ))
        })?;
    let names = required
        .data()
        .iter()
        .map(|v| text_scalar(v, PARSE_NAME))
        .collect::<BuiltinResult<Vec<_>>>()?;
    let count = names.len();
    if let Some(missing) = required.data().get(rest.len()) {
        return Err(input_parser_error_with_detail(
            PARSE_NAME,
            &runmat_builtins::INPUT_PARSER_ERROR_MISSING_REQUIRED,
            text_scalar(missing, PARSE_NAME)?,
        ));
    }
    let validate = async |name: &str, value: &Value| -> BuiltinResult<()> {
        if let Some(callback) = validators.fields.get(name) {
            if !accepts(runtime.as_ref(), callback, value).await? {
                return Err(rejected_value(name, callback));
            }
        }
        Ok(())
    };
    for (name, value) in names.iter().zip(rest.iter()) {
        validate(name, value).await?;
    }
    // A text argument rejected by the next optional validator starts the
    // name-value list. Evaluate each supplied optional value only once.
    let mut supplied = Vec::new();
    for (key, value) in optional.data().iter().zip(rest.iter().skip(count)) {
        let name = text_scalar(key, PARSE_NAME)?;
        let text = matches!(
            value,
            Value::String(_) | Value::StringArray(_) | Value::CharArray(_)
        );
        if let Some(callback) = validators.fields.get(name.as_ref()) {
            if !accepts(runtime.as_ref(), callback, value).await? {
                if text {
                    break;
                }
                return Err(rejected_value(name.as_ref(), callback));
            }
        } else if text || (expand && matches!(value, Value::Struct(_))) {
            break;
        }
        supplied.push((name, value));
    }
    let keys =
        keys.into_iter()
            .filter(|key| {
                !optional.data().iter().any(|v| {
                    text_scalar(v, PARSE_NAME).is_ok_and(|s| same_name(&s, key, sensitive))
                })
            })
            .collect::<Vec<_>>();
    let mut named = std::collections::BTreeMap::new();
    let mut unmatched = std::collections::BTreeMap::new();
    let mut args = rest.iter().skip(count + supplied.len());
    let mut pairs = Vec::new();
    while let Some(arg) = args.next() {
        if let Value::Struct(fields) = arg {
            if expand {
                pairs.extend(
                    fields
                        .fields
                        .iter()
                        .map(|(key, value)| (key.to_owned(), value, false)),
                );
                continue;
            }
        }
        validate_parameter_name(arg)?;
        let value = args
            .next()
            .ok_or_else(|| input_parser_error(PARSE_NAME, &INPUT_PARSER_ERROR_NAME_VALUE_PAIRS))?;
        pairs.push((text_scalar(arg, PARSE_NAME)?.into_owned(), value, partial));
    }
    for (name, value, allow_partial) in pairs {
        if let Some(key) = resolve_name(&keys, &name, sensitive, allow_partial) {
            validate(key, value).await?;
            named.insert(key, value);
        } else if keep {
            unmatched.insert(name, value);
        } else {
            return Err(input_parser_error_with_detail(
                PARSE_NAME,
                &INPUT_PARSER_ERROR_UNKNOWN_PARAMETER,
                format!("'{name}'"),
            ));
        }
    }
    let extras = crate::execution::structure::construct_struct_from_fields_in_optional_context(
        runtime.as_ref(),
        unmatched.iter().map(|(key, value)| (key.as_str(), *value)),
    )?;
    with_parser_object_mut(&parser, PARSE_NAME, |obj| {
        let parameters = parameters(obj, PARSE_NAME)?;
        // Presence matters even when a supplied value equals its default.
        let defaults = default_names(
            parameters
                .field_names()
                .filter(|name| {
                    !supplied.iter().any(|(key, _)| key.as_ref() == *name)
                        && !named.contains_key(*name)
                })
                .map(|name| Value::CharArray(CharArray::new_row(name)))
                .collect(),
        )?;
        let fields =
            names
                .iter()
                .map(|n| n.as_ref())
                .zip(rest.iter())
                .chain(parameters.fields.iter().map(|(name, default)| {
                    let value = supplied
                        .iter()
                        .find_map(|(key, value)| (key.as_ref() == name).then_some(*value))
                        .or_else(|| named.get(name).copied())
                        .unwrap_or(default);
                    (name, value)
                }));
        let results =
            crate::execution::structure::construct_struct_from_fields_in_optional_context(
                runtime.as_ref(),
                fields,
            )?;
        publish_parser_fields(
            runtime.as_ref(),
            obj,
            [
                (RESULTS_PROPERTY, results.value()),
                (UNMATCHED, extras.value()),
                (USING_DEFAULTS, &defaults),
            ]
            .into_iter(),
            PARSE_NAME,
        )?;
        Ok(())
    })?;
    Ok(parser)
}

fn publish_parser_fields<'a>(
    runtime: Option<&crate::context::RuntimeContext>,
    object: &mut runmat_value::ObjectInstance,
    fields: impl Iterator<Item = (&'a str, &'a Value)> + Clone,
    builtin: &'static str,
) -> BuiltinResult<()> {
    crate::execution::object::replacement::replace_properties(
        runtime,
        object,
        fields,
        |message, source| {
            crate::context::host_allocation::host_allocation_runtime_error(
                runtime,
                "RunMat:inputParser:Allocation",
                message,
                source,
            )
        },
        |message| {
            input_parser_error_with_detail(builtin, &INPUT_PARSER_ERROR_INVALID_PARSER, message)
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::executor::block_on;

    fn parser_with_root() -> (Value, runmat_gc::ExplicitRoot) {
        let parser = block_on(input_parser_builtin(None)).expect("inputParser");
        let parser_value = parser.value().clone();
        let Value::HandleObject(handle) = &parser_value else {
            panic!("expected inputParser handle, got {parser:?}");
        };
        let root = runmat_gc::gc_root(handle.target).expect("root inputParser handle");
        (parser_value, root)
    }

    fn property(value: &Value, name: &str) -> Value {
        let Value::HandleObject(handle) = value else {
            panic!("expected inputParser handle, got {value:?}");
        };
        runmat_gc::gc_with_value(&handle.target, |target| match target {
            Value::Object(obj) => obj.property(name).cloned().unwrap(),
            other => panic!("expected object target, got {other:?}"),
        })
        .expect("read target")
    }

    fn result_number(parser: &Value, name: &str) -> f64 {
        let Value::Struct(results) = property(parser, RESULTS_PROPERTY) else {
            panic!("expected Results struct");
        };
        let Some(Value::Num(value)) = results.fields.get(name) else {
            panic!("expected numeric result {name}, got {results:?}");
        };
        *value
    }

    fn run_add_parameter(parser: Value, name: Value, default: Value) -> BuiltinResult<Value> {
        block_on(add_parameter_builtin(
            None,
            parser,
            name,
            default,
            crate::execution::RootedValues::new(Vec::new())
                .map_err(|error| error.into_runtime_error())?
                .into(),
        ))
    }

    fn run_parse(parser: Value, rest: Vec<Value>) -> BuiltinResult<Value> {
        block_on(parse_builtin(
            None,
            parser,
            crate::execution::RootedValues::new(rest)
                .map_err(|error| error.into_runtime_error())?
                .into(),
        ))
    }

    #[test]
    fn input_parser_returns_valid_handle_with_empty_results() {
        let (parser, _root) = parser_with_root();
        let Value::HandleObject(handle) = &parser else {
            panic!("expected handle");
        };
        assert!(handle.class_name.is(CLASS_IDENTITY));
        assert!(crate::is_handle_valid(handle));
        let Value::Struct(results) = property(&parser, RESULTS_PROPERTY) else {
            panic!("expected Results struct");
        };
        assert!(results.fields.is_empty());
    }

    #[test]
    fn add_parameter_stores_defaults_and_rejects_duplicates() {
        let (parser, _root) = parser_with_root();
        run_add_parameter(parser.clone(), Value::from("scale"), Value::Num(2.0))
            .expect("addParameter");
        assert_eq!(result_number(&parser, "scale"), 2.0);

        let err =
            run_add_parameter(parser.clone(), Value::from("scale"), Value::Num(3.0)).unwrap_err();
        let Value::Cell(names) = property(&parser, ARGUMENT_NAMES) else {
            panic!("expected argument names")
        };
        assert_eq!(
            names.data(),
            &[Value::CharArray(CharArray::new_row("scale"))]
        );
        assert_eq!(
            err.identifier(),
            Some("RunMat:inputParser:DuplicateParameter")
        );
    }

    #[test]
    fn parse_applies_overrides_preserves_defaults_and_resets_between_parses() {
        let (parser, _root) = parser_with_root();
        run_add_parameter(parser.clone(), Value::from("scale"), Value::Num(2.0))
            .expect("add scale");
        run_add_parameter(parser.clone(), Value::from("offset"), Value::Num(10.0))
            .expect("add offset");

        run_parse(parser.clone(), vec![Value::from("ScA"), Value::Num(4.0)])
            .expect("parse override");
        assert_eq!(result_number(&parser, "scale"), 4.0);
        assert_eq!(result_number(&parser, "offset"), 10.0);

        let names = || {
            let Value::Cell(cell) = property(&parser, USING_DEFAULTS) else {
                panic!("expected default names")
            };
            (0..cell.cols)
                .map(|i| cell.get(0, i).unwrap())
                .collect::<Vec<_>>()
        };
        let offset = Value::CharArray(CharArray::new_row("offset"));
        assert_eq!(names(), vec![offset.clone()]);
        run_parse(parser.clone(), vec![Value::from("bad"), Value::Num(1.0)])
            .expect_err("unknown parameter");
        assert_eq!(names(), vec![offset.clone()]);
        run_parse(
            parser.clone(),
            vec![
                Value::from("scale"),
                Value::Num(2.0),
                Value::from("offset"),
                Value::Num(10.0),
            ],
        )
        .unwrap();
        assert!(names().is_empty());
        run_parse(parser.clone(), Vec::new()).expect("parse defaults");
        assert_eq!(
            names(),
            vec![Value::CharArray(CharArray::new_row("scale")), offset]
        );
        assert_eq!(result_number(&parser, "scale"), 2.0);
        assert_eq!(result_number(&parser, "offset"), 10.0);
    }

    #[test]
    fn parse_accepts_char_name_values() {
        let (parser, _root) = parser_with_root();
        run_add_parameter(
            parser.clone(),
            Value::CharArray(CharArray::new_row("scale")),
            Value::Num(2.0),
        )
        .expect("add char parameter");
        run_parse(
            parser.clone(),
            vec![
                Value::CharArray(CharArray::new_row("scale")),
                Value::Num(4.0),
            ],
        )
        .expect("parse char name");
        assert_eq!(result_number(&parser, "scale"), 4.0);
    }

    #[test]
    fn invalid_parser_name_arity_and_unknown_parameter_have_stable_identifiers() {
        let rejected = rejected_value("label", &Value::function_handle("ischar".into()));
        assert_eq!(
            rejected.identifier(),
            INPUT_PARSER_ERROR_VALIDATION.identifier
        );
        assert_eq!(
            rejected.message(),
            "The value of 'label' is invalid. It must satisfy the function: ischar."
        );

        let err =
            run_add_parameter(Value::Num(1.0), Value::from("x"), Value::Num(0.0)).unwrap_err();
        assert_eq!(err.identifier(), Some("RunMat:inputParser:InvalidParser"));

        let (parser, _root) = parser_with_root();
        let err = run_add_parameter(parser.clone(), Value::Num(1.0), Value::Num(0.0)).unwrap_err();
        assert_eq!(
            err.identifier(),
            Some("RunMat:inputParser:InvalidParameterName")
        );

        let err = run_parse(parser.clone(), vec![Value::from("x")]).unwrap_err();
        assert_eq!(err.identifier(), Some("RunMat:inputParser:NameValuePairs"));

        let err = run_parse(parser, vec![Value::from("x"), Value::Num(1.0)]).unwrap_err();
        assert_eq!(
            err.identifier(),
            Some("RunMat:inputParser:UnknownParameter")
        );
    }
}
