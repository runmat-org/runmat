use super::*;
use crate::builtins::math::signal::common::{
    preflight_iir_operands, IirAdmissionFault, IirFaultKind, IirForm, IirOperand,
};

pub(super) fn operands(
    numerator: &Value,
    denominator: &Value,
    signal: &Value,
    initial: Option<&Value>,
) -> BuiltinResult<crate::builtins::math::signal::common::IirAdmittedGeometry> {
    preflight_iir_operands(IirForm::Causal, numerator, denominator, signal, initial)
        .map_err(own_error)
}

pub(super) fn resident_owners(
    numerator: &Value,
    denominator: &Value,
    signal: &Value,
    initial: Option<&Value>,
    dimension: Option<&Value>,
) -> BuiltinResult<()> {
    let roles = [
        (Some(numerator), &FILTER_ERROR_INVALID_COEFFICIENTS),
        (Some(denominator), &FILTER_ERROR_INVALID_COEFFICIENTS),
        (Some(signal), &FILTER_ERROR_INVALID_SIGNAL),
        (initial, &FILTER_ERROR_INVALID_INITIAL_STATE),
        (dimension, &FILTER_ERROR_INVALID_DIMENSION),
    ];
    // Validate ALL exact sources before evaluating compute policy for any
    // role. A later stale/foreign source must dominate an earlier policy-only
    // decline, with the domain's original per-role diagnostic intact.
    for (value, descriptor) in roles {
        if let Some(value @ Value::GpuTensor(handle)) = value {
            crate::builtins::common::validation::validate_resident_metadata(value).map_err(
                |source| {
                    let mut error = filter_error_with_source(
                        descriptor,
                        "resident operand metadata is invalid",
                        source,
                    );
                    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
                    error
                },
            )?;
            handle
                .view()
                .validate(handle.physical())
                .map_err(|source| {
                    let mut error = filter_error(descriptor);
                    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
                    crate::runtime_error::with_provider_execution_source(
                        error,
                        runmat_accelerate_api::ProviderExecutionError::from_source(source),
                    )
                })?;
        }
    }
    for (value, descriptor) in roles {
        if let Some(Value::GpuTensor(handle)) = value {
            gpu_helpers::require_resident_compute_owner(handle, || filter_error(descriptor))?;
        }
    }
    Ok(())
}

fn own_error(fault: IirAdmissionFault) -> RuntimeError {
    let descriptor = match (fault.operand, fault.kind) {
        (IirOperand::Numerator, IirFaultKind::Empty) => &FILTER_ERROR_EMPTY_NUMERATOR,
        (IirOperand::Denominator, IirFaultKind::Empty) => &FILTER_ERROR_EMPTY_DENOMINATOR,
        (_, IirFaultKind::LeadingDenominatorZero) => &FILTER_ERROR_DENOMINATOR_A1_ZERO,
        (IirOperand::Numerator | IirOperand::Denominator, _) => &FILTER_ERROR_INVALID_COEFFICIENTS,
        (IirOperand::Signal, _) => &FILTER_ERROR_INVALID_SIGNAL,
        (IirOperand::InitialState, _) => &FILTER_ERROR_INVALID_INITIAL_STATE,
    };
    filter_error_with_detail(descriptor, format!("{:?}: {:?}", fault.operand, fault.kind))
}

#[cfg(test)]
mod tests;
