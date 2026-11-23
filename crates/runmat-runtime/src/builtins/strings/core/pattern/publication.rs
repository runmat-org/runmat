//! Pattern text, object storage, and roots share the original output authority.

use super::decimal::{MAXIMUM, MINIMUM, PREFIX, SUFFIX};
use super::regexp::{RegexpOptions, EXPRESSION, OPTIONS};
use crate::call::argument_text;
use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError,
        HostAllocationPlan, HostAllocationReceipt,
    },
    RuntimeContext,
};
use crate::execution::{CpuCooperationBudget, RootedValue};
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

    pub(super) fn root(&self, value: &Value) -> BuiltinResult<RootedValue> {
        match self.runtime.zip(self.captured.as_ref()) {
            Some((runtime, captured)) => {
                RootedValue::in_captured_context(value.clone(), runtime, captured)
            }
            None => RootedValue::in_optional_context(value.clone(), None),
        }
    }

    pub(super) fn cooperation(&self) -> Option<CpuCooperationBudget> {
        let (runtime, captured) = self.runtime.zip(self.captured.as_ref())?;
        Some(CpuCooperationBudget::new(
            runtime.execution().clone(),
            captured.cancellation_token(),
        ))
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

    /// Admit transient parse scratch for lowering one typed operand of
    /// `source_bytes`. The receipt must live until the lowering finishes.
    pub(super) fn scratch(
        &self,
        source_bytes: usize,
    ) -> BuiltinResult<Option<HostAllocationReceipt>> {
        let (Some(runtime), Some(captured)) = (self.runtime, &self.captured) else {
            return Ok(None);
        };
        let fail = |cause| allocation(self.runtime, cause);
        let bytes =
            crate::builtins::strings::common::admitted_regex::parse_scratch_bytes(source_bytes)
                .map_err(fail)?;
        captured
            .admit(runtime, HostAllocationPlan::new(bytes, 0).map_err(fail)?)
            .map_err(fail)
    }

    pub(super) fn generated_text(
        &self,
        length: usize,
        write: impl FnOnce(&mut Vec<u8>) -> BuiltinResult<()>,
    ) -> BuiltinResult<Utf8Text> {
        let fail = |cause| allocation(self.runtime, cause);
        self.check()?;
        let receipt = if let (Some(runtime), Some(captured)) = (self.runtime, &self.captured) {
            let physical = Utf8Text::requested_bytes_for_capacity(length)
                .map_err(|cause| fail(cause.into()))?;
            let physical =
                u64::try_from(physical).map_err(|_| fail(HostAllocationError::Overflow))?;
            let retained =
                HostAllocationPlan::retained_exact_output_bytes(physical, usize::from(length != 0))
                    .map_err(fail)?;
            captured
                .admit(runtime, HostAllocationPlan::new(0, retained).map_err(fail)?)
                .map_err(fail)?
        } else {
            None
        };
        let mut bytes =
            runmat_value::exact_capacity_vec(length).map_err(|cause| fail(cause.into()))?;
        write(&mut bytes)?;
        if bytes.len() != length {
            return Err(fail(HostAllocationError::Overflow));
        }
        let text =
            String::from_utf8(bytes).map_err(|_| super::invalid_composition("pattern.or"))?;
        let text = Utf8Text::new(text);
        let result = if let (Some(runtime), Some(receipt)) = (self.runtime, receipt) {
            let permit = receipt.output_permit(runtime).map_err(fail)?;
            let result = text
                .try_admit_exact(&permit)
                .map_err(|cause| fail(cause.source().into()))?;
            receipt.checkpoint(runtime).map_err(fail)?;
            result
        } else {
            text
        };
        self.check()?;
        Ok(result)
    }

    pub(super) fn single(&self, name: &'static str, text: Utf8Text) -> BuiltinResult<RootedValue> {
        let value = Value::String(text.into());
        self.object(std::iter::once((name, &value)))
    }

    pub(super) fn regexp(
        &self,
        expression: Utf8Text,
        options: RegexpOptions,
    ) -> BuiltinResult<RootedValue> {
        let fields = [
            (EXPRESSION, Value::String(expression.into())),
            (OPTIONS, options.to_value()),
        ];
        self.object(fields.iter().map(|(name, value)| (*name, value)))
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
