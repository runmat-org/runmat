pub(crate) fn map_control_flow_with_builtin(
    mut error: crate::RuntimeError,
    builtin: &str,
) -> crate::RuntimeError {
    if error.context.builtin.is_none() {
        error.context = error.context.with_builtin(builtin);
    }
    if error.identifier.is_none() {
        let identifier_segment = builtin
            .chars()
            .map(|character| {
                if character.is_ascii_alphanumeric() || character == '_' {
                    character
                } else {
                    '_'
                }
            })
            .collect::<String>();
        error.identifier = Some(format!("RunMat:{identifier_segment}:Error"));
    }
    error
}

#[cfg(test)]
mod tests;
