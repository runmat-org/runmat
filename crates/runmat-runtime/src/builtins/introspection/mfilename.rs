use runmat_builtins::MFILENAME_ERROR_TOO_MANY_INPUTS;
use runmat_value::Value;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MfilenameMode {
    Name,
    Fullpath,
    Class,
}

fn text_value(value: &Value) -> crate::BuiltinResult<Option<String>> {
    match value {
        Value::String(runmat_value::StringElement::Text(text)) => {
            Ok(Some(text.as_str().to_owned()))
        }
        Value::StringArray(array) if array.data().len() == 1 && !array.data()[0].is_missing() => {
            Ok(Some(
                array.data()[0]
                    .text_ref()
                    .expect("checked nonmissing scalar string")
                    .as_str()
                    .to_owned(),
            ))
        }
        Value::CharArray(array) if array.rows == 1 => {
            super::text::decode_utf16_with_error(array.data(), || {
                crate::build_runtime_error("mfilename: option is not valid UTF-16 text")
                    .with_builtin("mfilename")
                    .build()
            })
            .map(Some)
        }
        _ => Ok(None),
    }
}

fn mode_from_args(
    args: crate::call::FunctionArgumentView<'_>,
) -> crate::BuiltinResult<MfilenameMode> {
    if args.len() > 1 {
        return Err(crate::runtime_descriptor_error(
            "mfilename",
            &MFILENAME_ERROR_TOO_MANY_INPUTS,
        ));
    }
    let Some(option) = args.first().map(text_value).transpose()?.flatten() else {
        return Ok(MfilenameMode::Name);
    };
    match option.trim().to_ascii_lowercase().as_str() {
        "fullpath" => Ok(MfilenameMode::Fullpath),
        "class" => Ok(MfilenameMode::Class),
        _ => Ok(MfilenameMode::Name),
    }
}

fn path_without_extension(name: &str) -> String {
    if name.is_empty() {
        return String::new();
    }
    let mut path = Path::new(name).to_path_buf();
    path.set_extension("");
    path_to_display_string(&path)
}

fn path_to_display_string(path: &Path) -> String {
    runmat_filesystem::ordinary_host_path(path)
        .to_string_lossy()
        .into_owned()
}

fn file_stem_without_extension(name: &str) -> String {
    Path::new(name)
        .file_stem()
        .map(|stem| stem.to_string_lossy().to_string())
        .unwrap_or_else(|| path_without_extension(name))
}

#[cfg(test)]
pub(crate) fn dispatch_mfilename(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    dispatch_mfilename_arguments(crate::call::FunctionArgumentView::from_slice(&args))
}

fn dispatch_mfilename_arguments(
    args: crate::call::FunctionArgumentView<'_>,
) -> crate::BuiltinResult<Value> {
    let mode = mode_from_args(args)?;
    let result = match mode {
        MfilenameMode::Name => crate::source_context::current_source_info()
            .map(|source| file_stem_without_extension(source.lexical_file_name()))
            .unwrap_or_default(),
        MfilenameMode::Fullpath => crate::source_context::current_source_info()
            .map(|source| {
                let path = source
                    .lexical_file_fullpath_name()
                    .unwrap_or_else(|| source.lexical_file_name());
                path_without_extension(path)
            })
            .unwrap_or_default(),
        MfilenameMode::Class => crate::class_access_context()
            .map(|identity| identity.display_name().to_owned())
            .unwrap_or_default(),
    };
    Ok(Value::CharArray(runmat_value::CharArray::literal(&result)))
}

#[runmat_macros::runtime_builtin(
    name = "mfilename",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::mfilename"
)]
pub fn mfilename_builtin_registered(
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    dispatch_mfilename_arguments(args.view())
}

#[cfg(test)]
mod tests;
