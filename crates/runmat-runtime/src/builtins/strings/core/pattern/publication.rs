//! Pattern text, object storage, and roots share the original output authority.

use super::decimal::{MAXIMUM, MINIMUM, PREFIX, SUFFIX};
use crate::call::argument_text;
use crate::context::{
    host_allocation::{host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError},
    RuntimeContext,
};
use crate::execution::RootedValue;
use crate::BuiltinResult;
use runmat_types::standard::PATTERN;
use runmat_value::{IntValue, Utf16CodeUnit, Utf8Text, Value};

pub(super) struct PatternPublication<'a> {
    runtime: Option<&'a RuntimeContext>,
    captured: Option<CapturedHostAllocation>,
}

impl<'a> PatternPublication<'a> {
    pub(super) fn capture(runtime: Option<&'a RuntimeContext>) -> BuiltinResult<Self> {
        let captured = runtime
            .map(CapturedHostAllocation::capture)
            .transpose()
            .map_err(|cause| allocation(runtime, cause))?;
        Ok(Self { runtime, captured })
    }

    pub(super) fn check(&self) -> BuiltinResult<()> {
        if let (Some(runtime), Some(captured)) = (self.runtime, &self.captured) {
            captured
                .check(runtime)
                .map_err(|cause| allocation(self.runtime, cause))?;
        }
        Ok(())
    }

    pub(super) fn parts(&self, parts: &[&str]) -> BuiltinResult<Utf8Text> {
        if let (Some(runtime), Some(captured)) = (self.runtime, &self.captured) {
            argument_text::copy_parts_captured(parts, runtime, captured)
        } else {
            argument_text::copy_parts(parts, None)
        }
    }

    pub(super) fn characters(&self, units: &[Utf16CodeUnit]) -> BuiltinResult<Utf8Text> {
        if let (Some(runtime), Some(captured)) = (self.runtime, &self.captured) {
            argument_text::copy_chars_captured(units, runtime, captured)
        } else {
            argument_text::copy_chars(units, None)
        }
    }

    pub(super) fn single(&self, name: &'static str, text: Utf8Text) -> BuiltinResult<RootedValue> {
        let value = Value::String(text.into());
        self.object(std::iter::once((name, &value)))
    }

    pub(super) fn decimal(
        &self,
        prefix: Utf8Text,
        suffix: Utf8Text,
        minimum: u64,
        maximum: Option<u64>,
    ) -> BuiltinResult<RootedValue> {
        debug_assert!(maximum.is_none_or(|maximum| maximum >= minimum));
        let fields = [
            (PREFIX, Value::String(prefix.into())),
            (SUFFIX, Value::String(suffix.into())),
            (MINIMUM, Value::Int(IntValue::U64(minimum))),
        ];
        let maximum = maximum.map(|count| (MAXIMUM, Value::Int(IntValue::U64(count))));
        self.object(
            fields
                .iter()
                .chain(maximum.iter())
                .map(|(name, value)| (*name, value)),
        )
    }

    fn object<'b>(
        &self,
        fields: impl Iterator<Item = (&'b str, &'b Value)> + Clone,
    ) -> BuiltinResult<RootedValue> {
        use crate::execution::object::{
            construct_object_from_borrowed_fields,
            construct_object_with_metadata_in_captured_context,
        };
        let class = PATTERN.display_name();
        if let (Some(runtime), Some(captured)) = (self.runtime, &self.captured) {
            // These fields own their text and inline counts, so no GC handles
            // are borrowed across allocation or root publication.
            construct_object_with_metadata_in_captured_context(
                runtime, captured, class, fields, None, None,
            )
        } else {
            construct_object_from_borrowed_fields(None, class, fields)
        }
    }
}

fn allocation(runtime: Option<&RuntimeContext>, cause: HostAllocationError) -> crate::RuntimeError {
    host_allocation_runtime_error(
        runtime,
        "RunMat:pattern:AllocationFailed",
        "pattern: could not publish under the original output authority",
        cause,
    )
}
