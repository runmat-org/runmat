//! Fixed-output bounds derived from the owning builtin's semantic descriptor.

use runmat_builtins::{
    BuiltinDescriptor, BuiltinErrorDescriptor, BuiltinOutputMode, BuiltinParamArity,
};

/// Check the fixed upper bound before the caller performs effects or provider work.
///
/// This does not select overloads or validate dynamic output counts. Those remain
/// with the identity that knows the arguments and requested-output semantics.
pub(crate) fn validate_fixed_outputs(
    descriptor: &'static BuiltinDescriptor,
    error: &'static BuiltinErrorDescriptor,
    builtin: &str,
) -> crate::BuiltinResult<()> {
    if descriptor.output_mode != BuiltinOutputMode::Fixed {
        return Ok(());
    }
    validate_bounded_outputs(descriptor, error, builtin)
}

/// Opt-in bound for a descriptor whose advertised fixed signatures enumerate
/// every output prefix. Other requested-count owners may have unbounded output.
pub(crate) fn validate_bounded_outputs(
    descriptor: &'static BuiltinDescriptor,
    error: &'static BuiltinErrorDescriptor,
    builtin: &str,
) -> crate::BuiltinResult<()> {
    validate_bounded_count(descriptor, error, builtin, super::current_output_count())
}

/// Same descriptor bound under an explicitly selected invocation authority.
pub(crate) fn validate_bounded_outputs_in(
    descriptor: &'static BuiltinDescriptor,
    error: &'static BuiltinErrorDescriptor,
    builtin: &str,
    runtime: Option<&crate::context::RuntimeContext>,
) -> crate::BuiltinResult<()> {
    validate_bounded_count(
        descriptor,
        error,
        builtin,
        super::current_output_count_in(runtime),
    )
}

pub(crate) fn validate_bounded_count(
    descriptor: &'static BuiltinDescriptor,
    error: &'static BuiltinErrorDescriptor,
    builtin: &str,
    requested: Option<usize>,
) -> crate::BuiltinResult<()> {
    let Some(requested) = requested else {
        return Ok(());
    };
    if descriptor.signatures.iter().any(|signature| {
        signature
            .outputs
            .iter()
            .any(|output| output.arity == BuiltinParamArity::Variadic)
    }) {
        return Ok(());
    }
    let Some(maximum) = descriptor
        .signatures
        .iter()
        .map(|signature| signature.outputs.len())
        .max()
    else {
        return Ok(());
    };
    if requested <= maximum {
        return Ok(());
    }
    // Gathering inputs cannot change an output-arity contract.
    let mut builder = crate::build_runtime_error(error.message)
        .with_builtin(builtin)
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    Err(builder.build())
}

/// Validate the selected fixed-arity form against the canonical descriptor.
/// A context-free Rust embedding call has no requested-output authority.
pub(crate) fn validate_fixed_form_outputs(
    descriptor: &'static BuiltinDescriptor,
    error: &'static BuiltinErrorDescriptor,
    builtin: &str,
    input_count: usize,
    requested_outputs: Option<usize>,
) -> crate::BuiltinResult<()> {
    let Some(requested) = requested_outputs else {
        return Ok(());
    };
    if descriptor.output_mode != BuiltinOutputMode::Fixed {
        return Ok(());
    }
    let matching = descriptor
        .signatures
        .iter()
        .filter(|signature| signature.inputs.len() == input_count);
    if matching.clone().any(|signature| {
        signature
            .outputs
            .iter()
            .any(|output| output.arity == BuiltinParamArity::Variadic)
    }) {
        return Ok(());
    }
    let Some(maximum) = matching.map(|signature| signature.outputs.len()).max() else {
        return Ok(());
    };
    if requested <= maximum {
        return Ok(());
    }
    let mut builder = crate::build_runtime_error(error.message)
        .with_builtin(builtin)
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    Err(builder.build())
}

#[cfg(test)]
mod tests;
