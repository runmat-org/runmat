use super::*;

pub(super) struct UnzipRequest {
    pub(super) archive: runmat_builtins::UnzipSourceRoute,
    pub(super) output_folder: Option<String>,
}

pub(super) fn parse_arguments(
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<UnzipRequest> {
    match args.len() {
        1 => Ok(UnzipRequest {
            archive: runmat_builtins::UnzipSourceRoute::parse(value_to_string_scalar(
                &args[0],
                &UNZIP_ERROR_FILENAME,
            )?),
            output_folder: None,
        }),
        2 => Ok(UnzipRequest {
            archive: runmat_builtins::UnzipSourceRoute::parse(value_to_string_scalar(
                &args[0],
                &UNZIP_ERROR_FILENAME,
            )?),
            output_folder: Some(value_to_string_scalar(
                &args[1],
                &UNZIP_ERROR_OUTPUT_FOLDER,
            )?),
        }),
        0 => Err(unzip_error_with(
            &UNZIP_ERROR_INVALID_ARGUMENT,
            "unzip: ZIP filename is required",
        )),
        _ => Err(unzip_error_with(
            &UNZIP_ERROR_INVALID_ARGUMENT,
            "unzip: expected ZIP filename and optional output folder",
        )),
    }
}

fn value_to_string_scalar(
    value: &Value,
    descriptor: &'static BuiltinErrorDescriptor,
) -> BuiltinResult<String> {
    crate::builtins::common::validation::value_text_scalar_string(value)
        .ok_or_else(|| {
            unzip_error_with(
                descriptor,
                "unzip: expected a string scalar or character vector",
            )
        })
        .and_then(|text| {
            if text.trim().is_empty() {
                Err(unzip_error_with(
                    descriptor,
                    "unzip: path arguments must not be empty",
                ))
            } else {
                Ok(text)
            }
        })
}

#[cfg(test)]
mod tests;
