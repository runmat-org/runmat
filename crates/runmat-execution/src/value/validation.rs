use super::{ValueLimits, ValuePayload, ValueRef, ValueTransportContext};
use crate::ContractError;
use std::num::NonZeroUsize;

mod cursor;
pub use cursor::{ValuePayloadValidationCursor, ValueValidationProgress};

pub(super) fn validate(value: &ValuePayload, limits: ValueLimits) -> Result<(), ContractError> {
    drain(ValuePayloadValidationCursor::new(
        std::slice::from_ref(value),
        limits,
    ))
}
pub(super) fn validate_reference(
    reference: &ValueRef,
    limits: ValueLimits,
) -> Result<(), ContractError> {
    validate(&ValuePayload::Object(Box::new(reference.clone())), limits)
}
pub(super) fn validate_all(
    values: &[ValuePayload],
    limits: ValueLimits,
) -> Result<(), ContractError> {
    drain(ValuePayloadValidationCursor::new(values, limits))
}
pub(super) fn inline_bytes(values: &[ValuePayload]) -> Result<u64, ContractError> {
    let limits = ValueLimits {
        max_nodes: u64::MAX,
        max_inline_bytes: u64::MAX,
        max_elements: u64::MAX,
        max_fields: u32::MAX,
        max_text_bytes: u64::MAX,
        ..ValueLimits::default()
    };
    let mut cursor = ValuePayloadValidationCursor::new(values, limits);
    while let ValueValidationProgress::Pending { .. } = cursor.advance(NonZeroUsize::MAX)? {}
    let remaining = cursor.remaining();
    Ok((limits.max_inline_bytes - remaining.max_inline_bytes)
        .saturating_add(limits.max_text_bytes - remaining.max_text_bytes))
}
pub(super) fn validate_graph_leaves<'a>(
    leaves: &[(&'a ValuePayload, u16)],
    limits: ValueLimits,
    sources: Option<&'a crate::ExecutableSourceMapV2>,
) -> Result<(), ContractError> {
    drain(ValuePayloadValidationCursor::for_graph_leaves(
        leaves, limits, sources,
    ))
}
pub(super) fn validate_for_program_sources<'a>(
    value: &'a ValuePayload,
    limits: ValueLimits,
    sources: Option<&'a crate::ExecutableSourceMapV2>,
) -> Result<(), ContractError> {
    drain(ValuePayloadValidationCursor::for_program_sources(
        std::slice::from_ref(value),
        limits,
        sources,
    ))
}
pub(super) fn validate_for_graph_sources<'a>(
    value: &'a ValuePayload,
    limits: ValueLimits,
    sources: Option<&'a crate::ExecutableSourceMapV2>,
) -> Result<(), ContractError> {
    drain(ValuePayloadValidationCursor::for_graph_sources(
        std::slice::from_ref(value),
        limits,
        sources,
    ))
}
pub(super) fn validate_for_durable_storage(
    value: &ValuePayload,
    limits: ValueLimits,
) -> Result<(), ContractError> {
    drain(ValuePayloadValidationCursor::for_durable_storage(
        std::slice::from_ref(value),
        limits,
    ))
}
pub(super) fn validate_all_for_durable_storage(
    values: &[ValuePayload],
    limits: ValueLimits,
) -> Result<(), ContractError> {
    drain(ValuePayloadValidationCursor::for_durable_storage(
        values, limits,
    ))
}
pub(super) fn validate_for_transport<'a>(
    value: &'a ValuePayload,
    limits: ValueLimits,
    context: ValueTransportContext<'a>,
) -> Result<(), ContractError> {
    drain(ValuePayloadValidationCursor::for_transport(
        std::slice::from_ref(value),
        limits,
        context,
    ))
}
fn drain(mut cursor: ValuePayloadValidationCursor<'_>) -> Result<(), ContractError> {
    let maximum = NonZeroUsize::new(usize::MAX).expect("usize::MAX is nonzero");
    loop {
        match cursor.advance(maximum)? {
            ValueValidationProgress::Pending { .. } => {}
            ValueValidationProgress::Complete { .. } => return Ok(()),
        }
    }
}
