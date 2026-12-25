//! The getSecret family over the session secret vault
//! (www.mathworks.com/help/matlab/ref/getsecret.html and its nine siblings).
//! Values never enter error text, displays or traces; names and metadata do.

pub(crate) mod import;
pub(crate) mod metadata;
#[cfg(test)]
mod tests;

use crate::context::{
    RuntimeContext, SecretName, SecretValue, SecretVaultError, SecretVaultReply, SecretVaultRequest,
};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

/// The supplied inputs as one owned list, so call forms can be matched as slice patterns.
fn supplied_values(args: &crate::call::BuiltinArguments) -> Vec<Value> {
    args.iter().cloned().collect()
}

fn error(builtin: &'static str, kind: &str, message: impl Into<String>) -> RuntimeError {
    build_runtime_error(message.into())
        .with_builtin(builtin)
        .with_identifier(format!("RunMat:{builtin}:{kind}"))
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn required(
    runtime: Option<RuntimeContext>,
    builtin: &'static str,
) -> BuiltinResult<RuntimeContext> {
    runtime.ok_or_else(|| SecretVaultError::Unavailable.into_runtime_error(builtin, None))
}

fn too_many_outputs(
    entry: &'static runmat_builtins::BuiltinCatalogEntry,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<()> {
    let builtin = entry.identity.name;
    let Some(limit) = entry.descriptor.output_limit(None) else {
        return Ok(());
    };
    match crate::output_count::current_output_count_in(runtime) {
        Some(count) if count > limit => Err(error(
            builtin,
            "TooManyOutputs",
            format!("{builtin}: too many output arguments"),
        )),
        _ => Ok(()),
    }
}

/// Text of a string scalar or character row vector.
pub(super) fn text_scalar(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => text.as_str().map(str::to_owned),
        Value::StringArray(array) if array.data().len() == 1 => {
            array.data()[0].as_str().map(str::to_owned)
        }
        Value::CharArray(chars) if chars.rows <= 1 => {
            runmat_value::decode_utf16_code_units(chars.data()).ok()
        }
        _ => None,
    }
}

pub(super) fn secret_name(value: &Value, builtin: &'static str) -> BuiltinResult<SecretName> {
    let text = text_scalar(value).ok_or_else(|| {
        error(
            builtin,
            "InvalidName",
            format!("{builtin}: secret name must be a string scalar or character vector"),
        )
    })?;
    SecretName::parse(&text).map_err(|cause| cause.into_runtime_error(builtin, None))
}

pub(super) fn options<'a>(
    args: &'a [Value],
    entry: &'static runmat_builtins::BuiltinCatalogEntry,
) -> BuiltinResult<Vec<(&'static str, &'a Value)>> {
    let builtin = entry.identity.name;
    let form = runmat_builtins::secret_option_form(entry)
        .ok_or_else(|| error(builtin, "InvalidOption", "No options declared"))?;
    let offsets = entry
        .descriptor
        .option_offsets(form.prefix, args.len())
        .ok_or_else(|| {
            error(
                builtin,
                "InvalidOption",
                format!("{builtin}: name-value arguments must come in pairs"),
            )
        })?;
    offsets
        .map(|index| {
            let name = text_scalar(&args[index]).unwrap_or_default();
            form.resolve(&name)
                .map(|key| (key, &args[index + 1]))
                .ok_or_else(|| {
                    error(
                        builtin,
                        "InvalidOption",
                        format!("{builtin}: expected one of {}", form.names.join(", ")),
                    )
                })
        })
        .collect()
}

pub(super) fn logical_option(
    value: &Value,
    builtin: &'static str,
    option: &str,
) -> BuiltinResult<bool> {
    match value {
        Value::Bool(flag) => Ok(*flag),
        Value::Num(number) if *number == 0.0 || *number == 1.0 => Ok(*number == 1.0),
        Value::Int(number) if number.to_f64() == 0.0 || number.to_f64() == 1.0 => {
            Ok(number.to_f64() == 1.0)
        }
        Value::LogicalArray(array) if array.data.len() == 1 => Ok(array.data.as_slice()[0] != 0),
        _ => Err(error(
            builtin,
            "InvalidOption",
            format!("{builtin}: {option} must be a logical scalar"),
        )),
    }
}

pub(super) async fn send(
    runtime: &RuntimeContext,
    builtin: &'static str,
    name: Option<&SecretName>,
    request: SecretVaultRequest,
) -> BuiltinResult<SecretVaultReply> {
    runtime
        .secret_vault_request(builtin, name.map(SecretName::as_str), request)
        .await
}

/// The empty result of a builtin with no outputs.
fn no_outputs() -> Value {
    Value::Tensor(runmat_value::Tensor::zeros(vec![0, 0]))
}

fn invalid_reply(builtin: &'static str) -> RuntimeError {
    SecretVaultError::InvalidResponse.into_runtime_error(builtin, None)
}

/// Read one value as a string scalar. Shared with the VM's masked
/// statement form of getSecret.
pub async fn read_secret(runtime: &RuntimeContext, name: &Value) -> BuiltinResult<Value> {
    let name = secret_name(name, "getSecret")?;
    match send(
        runtime,
        "getSecret",
        Some(&name),
        SecretVaultRequest::Read(name.clone()),
    )
    .await?
    {
        SecretVaultReply::Value(value) => Ok(Value::string(value.into_revealed_text())),
        _ => Err(invalid_reply("getSecret")),
    }
}

/// Check that a secret exists without reading its value (the masked echo of
/// a bare `getSecret(name)` statement).
pub async fn probe_secret(runtime: &RuntimeContext, name: &Value) -> BuiltinResult<()> {
    let name = secret_name(name, "getSecret")?;
    match send(
        runtime,
        "getSecret",
        Some(&name),
        SecretVaultRequest::Exists(name.clone()),
    )
    .await?
    {
        SecretVaultReply::Exists(true) => Ok(()),
        SecretVaultReply::Exists(false) => {
            Err(SecretVaultError::NotFound.into_runtime_error("getSecret", Some(name.as_str())))
        }
        _ => Err(invalid_reply("getSecret")),
    }
}

#[runtime_builtin(
    name = "getSecret",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::secrets"
)]
pub(crate) async fn get_secret_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    too_many_outputs(&runmat_builtins::GETSECRET_CATALOG_ENTRY, runtime.as_ref())?;
    let supplied = supplied_values(&args);
    let [name] = supplied.as_slice() else {
        return Err(error(
            "getSecret",
            "InvalidArguments",
            "getSecret: expected one secret name",
        ));
    };
    let runtime = required(runtime, "getSecret")?;
    read_secret(&runtime, name).await
}

#[runtime_builtin(
    name = "isSecret",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::secrets"
)]
pub(crate) async fn is_secret_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    too_many_outputs(&runmat_builtins::ISSECRET_CATALOG_ENTRY, runtime.as_ref())?;
    let supplied = supplied_values(&args);
    let [name] = supplied.as_slice() else {
        return Err(error(
            "isSecret",
            "InvalidArguments",
            "isSecret: expected one secret name",
        ));
    };
    let name = secret_name(name, "isSecret")?;
    let runtime = required(runtime, "isSecret")?;
    match send(
        &runtime,
        "isSecret",
        Some(&name),
        SecretVaultRequest::Exists(name.clone()),
    )
    .await?
    {
        SecretVaultReply::Exists(found) => Ok(Value::Bool(found)),
        _ => Err(invalid_reply("isSecret")),
    }
}

/// Ask the user for a value: a masked input dialog where the host has one,
/// otherwise a terminal line read without echo.
async fn prompt_value(runtime: &RuntimeContext, name: &SecretName) -> BuiltinResult<SecretValue> {
    use crate::context::{
        InputDialogField, InputDialogRequest, InputDialogResponse, InputDialogWindowStyle,
        QuestionDialogInterpreter,
    };
    let prompt = format!("Enter the value for secret \"{}\"", name.as_str());
    let request = std::rc::Rc::new(InputDialogRequest {
        title: "Secret Prompt".into(),
        fields: vec![InputDialogField {
            prompt: prompt.clone(),
            rows: 1,
            columns: None,
            default_value: String::new(),
            masked: true,
        }],
        defaults_provided: false,
        resize: false,
        window_style: InputDialogWindowStyle::Modal,
        interpreter: QuestionDialogInterpreter::Plain,
    });
    let text = match crate::context::request_input(runtime, request).await {
        Ok(InputDialogResponse::Submitted { mut values }) if values.len() == 1 => {
            values.pop().unwrap_or_default()
        }
        Ok(InputDialogResponse::Submitted { .. }) => return Err(invalid_reply("setSecret")),
        Ok(InputDialogResponse::Default | InputDialogResponse::Dismissed) => {
            return Err(error(
                "setSecret",
                "Canceled",
                "setSecret: the secret prompt was canceled",
            ))
        }
        Err(cause) if cause.identifier() == Some("RunMat:host:InputDialogUnavailable") => {
            crate::interaction::request_line_async(&format!("{prompt}: "), false).await?
        }
        Err(cause) => return Err(cause),
    };
    SecretValue::new(text).map_err(|cause| cause.into_runtime_error("setSecret", None))
}

#[runtime_builtin(
    name = "setSecret",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::secrets"
)]
pub(crate) async fn set_secret_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    too_many_outputs(&runmat_builtins::SETSECRET_CATALOG_ENTRY, runtime.as_ref())?;
    let supplied = supplied_values(&args);
    let Some((name, rest)) = supplied.as_slice().split_first() else {
        return Err(error(
            "setSecret",
            "InvalidArguments",
            "setSecret: expected a secret name",
        ));
    };
    let name = secret_name(name, "setSecret")?;
    let mut overwrite = false;
    for (option, value) in options(rest, &runmat_builtins::SETSECRET_CATALOG_ENTRY)? {
        overwrite = logical_option(value, "setSecret", option)?;
    }
    let runtime = required(runtime, "setSecret")?;
    if !overwrite {
        if let SecretVaultReply::Exists(true) = send(
            &runtime,
            "setSecret",
            Some(&name),
            SecretVaultRequest::Exists(name.clone()),
        )
        .await?
        {
            return Err(SecretVaultError::AlreadyExists
                .into_runtime_error("setSecret", Some(name.as_str())));
        }
    }
    let value = prompt_value(&runtime, &name).await?;
    send(
        &runtime,
        "setSecret",
        Some(&name),
        SecretVaultRequest::Write {
            name: name.clone(),
            value,
            overwrite,
        },
    )
    .await?;
    Ok(no_outputs())
}

#[runtime_builtin(
    name = "removeSecret",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::secrets"
)]
pub(crate) async fn remove_secret_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    too_many_outputs(
        &runmat_builtins::REMOVESECRET_CATALOG_ENTRY,
        runtime.as_ref(),
    )?;
    let supplied = supplied_values(&args);
    let [name] = supplied.as_slice() else {
        return Err(error(
            "removeSecret",
            "InvalidArguments",
            "removeSecret: expected one secret name",
        ));
    };
    let name = secret_name(name, "removeSecret")?;
    let runtime = required(runtime, "removeSecret")?;
    send(
        &runtime,
        "removeSecret",
        Some(&name),
        SecretVaultRequest::Remove(name.clone()),
    )
    .await?;
    Ok(no_outputs())
}

#[runtime_builtin(
    name = "renameSecret",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::secrets"
)]
pub(crate) async fn rename_secret_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    too_many_outputs(
        &runmat_builtins::RENAMESECRET_CATALOG_ENTRY,
        runtime.as_ref(),
    )?;
    let supplied = supplied_values(&args);
    let [from, to] = supplied.as_slice() else {
        return Err(error(
            "renameSecret",
            "InvalidArguments",
            "renameSecret: expected the current and the new secret name",
        ));
    };
    let from = secret_name(from, "renameSecret")?;
    let to = secret_name(to, "renameSecret")?;
    let runtime = required(runtime, "renameSecret")?;
    match runtime
        .secret_vault_request(
            "renameSecret",
            None,
            SecretVaultRequest::Rename {
                from: from.clone(),
                to: to.clone(),
            },
        )
        .await
    {
        Ok(_) => Ok(no_outputs()),
        Err(cause) if cause.identifier() == Some("RunMat:renameSecret:NotFound") => {
            Err(SecretVaultError::NotFound.into_runtime_error("renameSecret", Some(from.as_str())))
        }
        Err(cause) if cause.identifier() == Some("RunMat:renameSecret:AlreadyExists") => {
            Err(error(
                "renameSecret",
                "AlreadyExists",
                format!("renameSecret: secret '{}' already exists", to.as_str()),
            ))
        }
        Err(cause) => Err(cause),
    }
}

#[runtime_builtin(
    name = "listSecrets",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::secrets"
)]
pub(crate) async fn list_secrets_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    too_many_outputs(
        &runmat_builtins::LISTSECRETS_CATALOG_ENTRY,
        runtime.as_ref(),
    )?;
    if !args.is_empty() {
        return Err(error(
            "listSecrets",
            "InvalidArguments",
            "listSecrets: too many input arguments",
        ));
    }
    let runtime = required(runtime, "listSecrets")?;
    let SecretVaultReply::List(list) =
        send(&runtime, "listSecrets", None, SecretVaultRequest::List).await?
    else {
        return Err(invalid_reply("listSecrets"));
    };
    metadata::listing_table(list)
}
