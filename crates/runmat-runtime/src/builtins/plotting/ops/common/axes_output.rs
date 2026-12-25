use runmat_builtins::AXES_CONTROL_SETTER_OUTPUT_EXTENSION;

pub fn validate_setter_output(builtin: &'static str) -> crate::BuiltinResult<()> {
    if crate::output_count::current_output_count() == Some(1) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &AXES_CONTROL_SETTER_OUTPUT_EXTENSION,
            builtin,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
