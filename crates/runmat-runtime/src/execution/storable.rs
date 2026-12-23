use runmat_value::Value;

use crate::{runtime_error::semantic_error, RuntimeError};

/// Reject executor-only value sequences before they enter durable aggregate or
/// workspace state. Callers retain ownership, so rejection is transactional.
pub fn validate_storable_value(value: &Value) -> Result<(), RuntimeError> {
    runmat_value::validate_no_transient_sequence(value).map_err(|_| {
        semantic_error(
            "TransientSequenceNotStorable",
            "transient output sequences cannot be stored as language values",
        )
    })
}

#[cfg(test)]
mod tests;
