//! Portable diagnostics for an already authenticated native test receipt.
use runmat_execution::value::{ExceptionValue, InlineValue, ValueLimits, ValuePayload};
use runmat_value::Value;

use crate::context::RuntimeContext;
use crate::execution::value_codec::{decode_inline_value_owned, encode_test_diagnostic_exception};
use crate::runtime_error::RuntimeErrorOwner;

pub fn encode_observed_test_exception(
    original: RuntimeErrorOwner,
) -> Result<ExceptionValue, String> {
    encode_test_diagnostic_exception(original).map_err(|error| error.to_string())
}

pub fn decode_observed_test_exception(
    runtime: &RuntimeContext,
    exception: ExceptionValue,
) -> Result<RuntimeErrorOwner, String> {
    let payload = ValuePayload::Inline(Box::new(InlineValue::Exception(exception)));
    payload
        .validate_for_graph_sources(ValueLimits::default(), None)
        .map_err(|error| error.to_string())?;
    crate::context::with_original_scope(Some(runtime), || {
        let decoded = decode_inline_value_owned(&payload).map_err(|error| error.to_string())?;
        let Value::MException(value) = decoded.value() else {
            return Err("observed diagnostic is not an exception".into());
        };
        value
            .original()
            .cloned()
            .ok_or_else(|| "observed diagnostic has no original error metadata".into())
    })
}
