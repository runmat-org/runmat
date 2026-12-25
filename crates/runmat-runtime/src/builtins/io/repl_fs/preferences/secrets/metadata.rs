//! Secret metadata: a dictionary from string to cell in MATLAB
//! (getsecretmetadata.html, setsecretmetadata.html,
//! removesecretmetadata.html), stored by the vault as tagged JSON. Values may
//! be text, double or logical arrays.

use super::*;
use crate::context::{SecretListing, SecretMetadata};
use runmat_value::{CellArray, CharArray, LogicalArray, StringArray, Tensor};
use serde_json::{json, Value as Json};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum WriteMode {
    Add,
    Merge,
    Replace,
}

fn unsupported(builtin: &'static str) -> RuntimeError {
    error(
        builtin,
        "UnsupportedValue",
        format!(
            "{builtin}: metadata values must be text, double or logical arrays; nest them in a cell"
        ),
    )
}

fn number_json(value: f64) -> Json {
    if value.is_nan() {
        json!("NaN")
    } else if value.is_infinite() {
        json!(if value > 0.0 { "Inf" } else { "-Inf" })
    } else {
        json!(value)
    }
}

fn json_number(value: &Json) -> Option<f64> {
    match value {
        Json::Number(number) => number.as_f64(),
        Json::String(text) if text == "NaN" => Some(f64::NAN),
        Json::String(text) if text == "Inf" => Some(f64::INFINITY),
        Json::String(text) if text == "-Inf" => Some(f64::NEG_INFINITY),
        _ => None,
    }
}

/// Encode one metadata value (the content of a dictionary cell).
pub(super) fn encode(value: &Value, builtin: &'static str) -> BuiltinResult<Json> {
    Ok(match value {
        Value::Cell(cell) if cell.data().len() == 1 => return encode(&cell.data()[0], builtin),
        Value::String(text) => json!({"type": "string", "size": [1, 1], "data": [text.as_str()]}),
        Value::StringArray(array) => json!({
            "type": "string",
            "size": array.shape(),
            "data": array.data().iter().map(|element| element.as_str()).collect::<Vec<_>>(),
        }),
        Value::CharArray(chars) if chars.rows <= 1 => json!({
            "type": "char",
            "size": chars.shape(),
            "data": runmat_value::decode_utf16_code_units(chars.data())
                .map_err(|_| unsupported(builtin))?,
        }),
        Value::Num(number) => {
            json!({"type": "double", "size": [1, 1], "data": [number_json(*number)]})
        }
        Value::Tensor(tensor) => {
            let data = tensor.as_f64_slice().ok_or_else(|| unsupported(builtin))?;
            json!({
                "type": "double",
                "size": tensor.shape(),
                "data": data.iter().copied().map(number_json).collect::<Vec<_>>(),
            })
        }
        Value::Bool(flag) => json!({"type": "logical", "size": [1, 1], "data": [flag]}),
        Value::LogicalArray(array) => json!({
            "type": "logical",
            "size": array.shape.as_slice(),
            "data": array.data.as_slice().iter().map(|bit| *bit != 0).collect::<Vec<_>>(),
        }),
        _ => return Err(unsupported(builtin)),
    })
}

/// Decode one stored value; `None` for a record this release cannot read.
pub(super) fn decode(value: &Json) -> Option<Value> {
    let size: Vec<usize> = value
        .get("size")?
        .as_array()?
        .iter()
        .map(|extent| {
            extent
                .as_u64()
                .and_then(|extent| usize::try_from(extent).ok())
        })
        .collect::<Option<_>>()?;
    let data = value.get("data")?;
    match value.get("type")?.as_str()? {
        "char" => {
            let text = data.as_str()?;
            Some(Value::CharArray(if size == [0, 0] {
                CharArray::literal(text)
            } else {
                CharArray::new_row(text)
            }))
        }
        "string" => {
            let items: Vec<String> = data
                .as_array()?
                .iter()
                .map(|item| item.as_str().map(str::to_owned))
                .collect::<Option<_>>()?;
            if size == [1, 1] && items.len() == 1 {
                return Some(Value::string(items.into_iter().next()?));
            }
            StringArray::new(items, size).ok().map(Value::StringArray)
        }
        "double" => {
            let items: Vec<f64> = data
                .as_array()?
                .iter()
                .map(json_number)
                .collect::<Option<_>>()?;
            if size == [1, 1] && items.len() == 1 {
                return Some(Value::Num(items[0]));
            }
            Tensor::new(items, size).ok().map(Value::Tensor)
        }
        "logical" => {
            let items: Vec<u8> = data
                .as_array()?
                .iter()
                .map(|item| item.as_bool().map(u8::from))
                .collect::<Option<_>>()?;
            if size == [1, 1] && items.len() == 1 {
                return Some(Value::Bool(items[0] != 0));
            }
            LogicalArray::new(items, size).ok().map(Value::LogicalArray)
        }
        _ => None,
    }
}

/// A dictionary from string to cell holding `metadata`.
pub(super) fn dictionary(metadata: &SecretMetadata) -> BuiltinResult<Value> {
    let keys = metadata.iter().map(|(key, _)| key.clone()).collect();
    let values = metadata
        .iter()
        .map(|(_, value)| {
            let value = decode(value).unwrap_or_else(|| Value::Tensor(Tensor::zeros(vec![0, 0])));
            CellArray::new(vec![value], 1, 1).map(Value::Cell)
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(|cause| error("getSecretMetadata", "Internal", cause))?;
    crate::builtins::table::string_cell_dictionary(keys, values)
}

/// Read the keys and values of a dictionary with string keys.
fn dictionary_metadata(value: &Value, builtin: &'static str) -> BuiltinResult<SecretMetadata> {
    let (keys, values) = crate::builtins::table::dictionary_entries(value).ok_or_else(|| {
        error(
            builtin,
            "InvalidMetadata",
            format!("{builtin}: metadata must be a dictionary with string keys and cell values"),
        )
    })?;
    keys.iter()
        .zip(&values)
        .map(|(key, value)| {
            let key = text_scalar(key).ok_or_else(|| {
                error(
                    builtin,
                    "InvalidMetadata",
                    format!("{builtin}: metadata keys must be strings"),
                )
            })?;
            Ok((key, encode(value, builtin)?))
        })
        .collect()
}

pub(super) fn listing_table(list: Vec<SecretListing>) -> BuiltinResult<Value> {
    let count = list.len();
    let mut names = Vec::with_capacity(count);
    let mut metadata = Vec::with_capacity(count);
    for entry in list {
        names.push(entry.name.as_str().to_owned());
        metadata.push(dictionary(&entry.metadata)?);
    }
    let names = StringArray::new(names, vec![count, 1])
        .map_err(|cause| error("listSecrets", "Internal", cause))?;
    let metadata = CellArray::new(metadata, count, 1)
        .map_err(|cause| error("listSecrets", "Internal", cause))?;
    crate::builtins::table::table_from_columns_with_properties(
        vec!["SecretName".into(), "SecretMetadata".into()],
        vec![Value::StringArray(names), Value::Cell(metadata)],
        None,
    )
}

async fn read_metadata(
    runtime: &RuntimeContext,
    builtin: &'static str,
    name: &SecretName,
) -> BuiltinResult<SecretMetadata> {
    match send(
        runtime,
        builtin,
        Some(name),
        SecretVaultRequest::ReadMetadata(name.clone()),
    )
    .await?
    {
        SecretVaultReply::Metadata(metadata) => Ok(metadata),
        _ => Err(invalid_reply(builtin)),
    }
}

async fn write_metadata(
    runtime: &RuntimeContext,
    builtin: &'static str,
    name: &SecretName,
    metadata: SecretMetadata,
) -> BuiltinResult<()> {
    send(
        runtime,
        builtin,
        Some(name),
        SecretVaultRequest::WriteMetadata {
            name: name.clone(),
            metadata,
        },
    )
    .await
    .map(drop)
}

#[runtime_builtin(
    name = "getSecretMetadata",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::secrets::metadata"
)]
pub(crate) async fn get_secret_metadata_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    too_many_outputs(
        &runmat_builtins::GETSECRETMETADATA_CATALOG_ENTRY,
        runtime.as_ref(),
    )?;
    let supplied = super::supplied_values(&args);
    let [name] = supplied.as_slice() else {
        return Err(error(
            "getSecretMetadata",
            "InvalidArguments",
            "getSecretMetadata: expected one secret name",
        ));
    };
    let name = secret_name(name, "getSecretMetadata")?;
    let runtime = required(runtime, "getSecretMetadata")?;
    let metadata = read_metadata(&runtime, "getSecretMetadata", &name).await?;
    dictionary(&metadata)
}

/// Apply a WriteMode to stored metadata (setsecretmetadata.html).
pub(crate) fn merge(
    builtin: &'static str,
    mut stored: SecretMetadata,
    incoming: SecretMetadata,
    mode: WriteMode,
) -> BuiltinResult<SecretMetadata> {
    match mode {
        WriteMode::Replace => Ok(incoming),
        WriteMode::Add | WriteMode::Merge => {
            for (key, value) in incoming {
                match stored.iter_mut().find(|(existing, _)| *existing == key) {
                    Some(_) if mode == WriteMode::Add => {
                        return Err(error(
                            builtin,
                            "KeyExists",
                            format!(
                                "{builtin}: metadata key '{key}' already exists; use WriteMode=\"merge\" or \"replace\""
                            ),
                        ))
                    }
                    Some(slot) => slot.1 = value,
                    None => stored.push((key, value)),
                }
            }
            Ok(stored)
        }
    }
}

#[runtime_builtin(
    name = "setSecretMetadata",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::secrets::metadata"
)]
pub(crate) async fn set_secret_metadata_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const BUILTIN: &str = "setSecretMetadata";
    too_many_outputs(
        &runmat_builtins::SETSECRETMETADATA_CATALOG_ENTRY,
        runtime.as_ref(),
    )?;
    let supplied = super::supplied_values(&args);
    let [name, metadata, rest @ ..] = supplied.as_slice() else {
        return Err(error(
            BUILTIN,
            "InvalidArguments",
            "setSecretMetadata: expected a secret name and a metadata dictionary",
        ));
    };
    let name = secret_name(name, BUILTIN)?;
    let incoming = dictionary_metadata(metadata, BUILTIN)?;
    let mut mode = WriteMode::Add;
    for (_, value) in options(rest, &runmat_builtins::SETSECRETMETADATA_CATALOG_ENTRY)? {
        mode = match text_scalar(value)
            .map(|text| text.to_ascii_lowercase())
            .as_deref()
        {
            Some("add") => WriteMode::Add,
            Some("merge") => WriteMode::Merge,
            Some("replace") => WriteMode::Replace,
            _ => {
                return Err(error(
                    BUILTIN,
                    "InvalidOption",
                    "setSecretMetadata: WriteMode must be \"add\", \"merge\" or \"replace\"",
                ))
            }
        };
    }
    let runtime = required(runtime, BUILTIN)?;
    let stored = read_metadata(&runtime, BUILTIN, &name).await?;
    let metadata = merge(BUILTIN, stored, incoming, mode)?;
    write_metadata(&runtime, BUILTIN, &name, metadata).await?;
    Ok(no_outputs())
}

#[runtime_builtin(
    name = "removeSecretMetadata",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::secrets::metadata"
)]
pub(crate) async fn remove_secret_metadata_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const BUILTIN: &str = "removeSecretMetadata";
    too_many_outputs(
        &runmat_builtins::REMOVESECRETMETADATA_CATALOG_ENTRY,
        runtime.as_ref(),
    )?;
    let supplied = super::supplied_values(&args);
    let [name, rest @ ..] = supplied.as_slice() else {
        return Err(error(
            BUILTIN,
            "InvalidArguments",
            "removeSecretMetadata: expected a secret name",
        ));
    };
    let name = secret_name(name, BUILTIN)?;
    let mut keys = None;
    for (_, value) in options(rest, &runmat_builtins::REMOVESECRETMETADATA_CATALOG_ENTRY)? {
        keys = Some(key_list(value).ok_or_else(|| {
            error(
                BUILTIN,
                "InvalidOption",
                "removeSecretMetadata: Keys must be a string array or a cell array of character vectors",
            )
        })?);
    }
    let runtime = required(runtime, BUILTIN)?;
    let mut stored = read_metadata(&runtime, BUILTIN, &name).await?;
    match keys {
        None => stored.clear(),
        Some(keys) => {
            for key in keys {
                let index = stored
                    .iter()
                    .position(|(existing, _)| *existing == key)
                    .ok_or_else(|| {
                        error(
                            BUILTIN,
                            "KeyNotFound",
                            format!(
                                "removeSecretMetadata: metadata key '{key}' does not exist for secret '{}'",
                                name.as_str()
                            ),
                        )
                    })?;
                stored.remove(index);
            }
        }
    }
    write_metadata(&runtime, BUILTIN, &name, stored).await?;
    Ok(no_outputs())
}

fn key_list(value: &Value) -> Option<Vec<String>> {
    match value {
        Value::StringArray(array) => array
            .data()
            .iter()
            .map(|element| element.as_str().map(str::to_owned))
            .collect(),
        Value::Cell(cell) => cell.data().iter().map(text_scalar).collect(),
        other => text_scalar(other).map(|key| vec![key]),
    }
}
