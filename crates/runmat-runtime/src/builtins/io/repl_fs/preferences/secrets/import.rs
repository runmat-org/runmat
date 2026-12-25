//! importSecrets (importsecrets.html): read KEY=value lines from a .env file
//! into the vault.

use super::*;
use std::collections::BTreeMap;

const BUILTIN: &str = "importSecrets";

/// Parse .env text into name/value pairs in first-definition order; a later
/// duplicate replaces the earlier value. `${VAR}` and `${VAR:-default}`
/// expand from earlier keys, then from `environment`.
pub(crate) fn parse_env(
    text: &str,
    expand: bool,
    environment: &dyn Fn(&str) -> Option<String>,
) -> Result<Vec<(String, String)>, String> {
    let mut order: Vec<String> = Vec::new();
    let mut values: BTreeMap<String, String> = BTreeMap::new();
    for (number, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line
            .strip_prefix("export ")
            .map(str::trim_start)
            .unwrap_or(line);
        let (key, rest) = line
            .split_once('=')
            .ok_or_else(|| format!("line {} is not KEY=value", number + 1))?;
        let key = key.trim();
        if key.is_empty() {
            return Err(format!("line {} has an empty name", number + 1));
        }
        let rest = rest.trim();
        let (body, quoted, literal) = match rest.chars().next() {
            Some(quote @ ('"' | '\'')) => {
                let inner = &rest[1..];
                let end = inner
                    .rfind(quote)
                    .ok_or_else(|| format!("line {} has an unterminated quote", number + 1))?;
                (&inner[..end], true, quote == '\'')
            }
            _ => (
                rest.split_once(" #")
                    .map(|(value, _)| value)
                    .unwrap_or(rest)
                    .trim_end(),
                false,
                false,
            ),
        };
        let mut value = if quoted && !literal {
            body.replace("\\n", "\n").replace("\\\"", "\"")
        } else {
            body.to_owned()
        };
        if expand && !literal {
            value = expand_references(&value, &values, environment);
        }
        if !values.contains_key(key) {
            order.push(key.to_owned());
        }
        values.insert(key.to_owned(), value);
    }
    Ok(order
        .into_iter()
        .map(|key| {
            let value = values.remove(&key).unwrap_or_default();
            (key, value)
        })
        .collect())
}

fn expand_references(
    value: &str,
    known: &BTreeMap<String, String>,
    environment: &dyn Fn(&str) -> Option<String>,
) -> String {
    let mut out = String::with_capacity(value.len());
    let mut rest = value;
    while let Some(start) = rest.find("${") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let Some(end) = after.find('}') else {
            out.push_str(&rest[start..]);
            return out;
        };
        let reference = &after[..end];
        let (name, default) = match reference.split_once(":-") {
            Some((name, default)) => (name, Some(default)),
            None => (reference, None),
        };
        let resolved = known
            .get(name)
            .cloned()
            .or_else(|| environment(name))
            .filter(|text| !(default.is_some() && text.is_empty()));
        out.push_str(&resolved.unwrap_or_else(|| default.unwrap_or_default().to_owned()));
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    out
}

fn environment_variable(name: &str) -> Option<String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::env::var(name).ok()
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = name;
        None
    }
}

#[runtime_builtin(
    name = "importSecrets",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::secrets::import"
)]
pub(crate) async fn import_secrets_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    too_many_outputs(
        &runmat_builtins::IMPORTSECRETS_CATALOG_ENTRY,
        runtime.as_ref(),
    )?;
    let supplied = super::supplied_values(&args);
    let [file, rest @ ..] = supplied.as_slice() else {
        return Err(error(
            BUILTIN,
            "InvalidArguments",
            "importSecrets: expected a file name",
        ));
    };
    let path = text_scalar(file).ok_or_else(|| {
        error(
            BUILTIN,
            "InvalidArguments",
            "importSecrets: the file name must be a string scalar or character vector",
        )
    })?;
    let mut overwrite = false;
    let mut expand = true;
    let mut file_type = String::from("auto");
    for (option, value) in options(rest, &runmat_builtins::IMPORTSECRETS_CATALOG_ENTRY)? {
        match option {
            "Overwrite" => overwrite = logical_option(value, BUILTIN, option)?,
            "ExpandVariables" => expand = logical_option(value, BUILTIN, option)?,
            "FileType" => {
                file_type = text_scalar(value).unwrap_or_default().to_ascii_lowercase();
            }
            _ => {
                let encoding = text_scalar(value).unwrap_or_default().to_ascii_lowercase();
                if !matches!(encoding.as_str(), "utf-8" | "utf8" | "us-ascii" | "system") {
                    return Err(error(
                        BUILTIN,
                        "InvalidOption",
                        format!(
                            "importSecrets: encoding '{encoding}' is not supported; use \"UTF-8\""
                        ),
                    ));
                }
            }
        }
    }
    let is_env = match file_type.as_str() {
        "env" => true,
        "auto" => std::path::Path::new(&path)
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name == ".env" || name.ends_with(".env")),
        _ => false,
    };
    if !is_env {
        return Err(error(
            BUILTIN,
            "UnsupportedFileType",
            "importSecrets: only .env files are supported; use FileType=\"env\" for another extension",
        ));
    }
    let runtime = required(runtime, BUILTIN)?;
    let bytes = runmat_filesystem::read_async(std::path::Path::new(&path))
        .await
        .map_err(|cause| {
            error(
                BUILTIN,
                "FileNotFound",
                format!("importSecrets: unable to read '{path}': {cause}"),
            )
        })?;
    let text = String::from_utf8(bytes).map_err(|_| {
        error(
            BUILTIN,
            "InvalidFile",
            "importSecrets: the file is not valid UTF-8",
        )
    })?;
    // Parse errors name the line, never its value.
    let entries = parse_env(&text, expand, &environment_variable)
        .map_err(|detail| error(BUILTIN, "InvalidFile", format!("importSecrets: {detail}")))?;
    let mut prepared = Vec::with_capacity(entries.len());
    for (key, value) in entries {
        let name =
            SecretName::parse(&key).map_err(|cause| cause.into_runtime_error(BUILTIN, None))?;
        let value =
            SecretValue::new(value).map_err(|cause| cause.into_runtime_error(BUILTIN, None))?;
        prepared.push((name, value));
    }
    if !overwrite {
        for (name, _) in &prepared {
            if let SecretVaultReply::Exists(true) = send(
                &runtime,
                BUILTIN,
                Some(name),
                SecretVaultRequest::Exists(name.clone()),
            )
            .await?
            {
                return Err(SecretVaultError::AlreadyExists
                    .into_runtime_error(BUILTIN, Some(name.as_str())));
            }
        }
    }
    for (name, value) in prepared {
        send(
            &runtime,
            BUILTIN,
            Some(&name),
            SecretVaultRequest::Write {
                name: name.clone(),
                value,
                overwrite,
            },
        )
        .await?;
    }
    Ok(no_outputs())
}
