//! Bounded known-field projection, explicitly not a complete MATLAB report.
use super::*;
use crate::execution::RootedValue;
use runmat_value::Value;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProfilerKnownFieldAvailability {
    pub file_name: bool,
    pub total_time: bool,
}
pub struct ProfilerKnownFunctionProjection {
    fields: RootedValue,
    pub availability: ProfilerKnownFieldAvailability,
    pub collection_fault: Option<ProfilerFault>,
    pub complete_call_coverage: bool,
}
impl ProfilerKnownFunctionProjection {
    pub fn fields(&self) -> &RootedValue {
        &self.fields
    }
    /// Move only the known scalar-row fields, never a full FunctionTable/info.
    pub fn into_fields(self) -> RootedValue {
        self.fields
    }
}
impl ProfilerInfoProjection {
    pub fn project_known_function_fields(
        &self,
        runtime: &RuntimeContext,
        index: usize,
    ) -> Result<ProfilerKnownFunctionProjection, crate::RuntimeError> {
        self.snapshot()
            .project_known_function_fields(runtime, index)
    }
}
impl ProfilerSnapshot {
    /// R2026a NumCalls and completed inclusive TotalTime (nonrecursive-call sum
    /// for direct recursion), plus FileName only when a real fullpath is retained.
    /// Unknown fields are omitted. Full report publication stays separately fenced.
    pub fn project_known_function_fields(
        &self,
        runtime: &RuntimeContext,
        index: usize,
    ) -> Result<ProfilerKnownFunctionProjection, crate::RuntimeError> {
        if self.context != runtime.local_identity() {
            return Err(crate::execution::ExecutionServiceError::ForeignScope
                .into_runtime_error_in_context(Some(runtime)));
        }
        let row = self
            .functions()
            .get(index)
            .ok_or_else(|| language::invalid("function row exceeds the retained snapshot"))?;
        if row.calls as u128 > (1u128 << 53) {
            return Err(language::invalid("NumCalls has no exact double projection"));
        }
        let owner = HostControlAllocationOwner::capture(runtime)
            .map_err(|cause| language::allocation(runtime, cause))?;
        let cancellation = runtime.cancellation();
        let source = row.source_facts();
        let file_name = source
            .as_ref()
            .and_then(|source| source.fullpath_name())
            .map(|path| language::character(runtime, path))
            .transpose()?;
        let calls = Value::Num(row.calls as f64);
        // An abandoned or unsettled call has no observed exit. Do not publish
        // the completed prefix as though it were the total for all recorded calls.
        let total_time = (row.calls == row.completed && !self.has_indirect_recursion())
            .then(|| Value::Num(row.nonrecursive_elapsed.as_secs_f64()));
        let fields = [
            ("FileName", file_name.as_ref()),
            ("NumCalls", Some(&calls)),
            ("TotalTime", total_time.as_ref()),
        ];
        let fields = crate::execution::structure::construct_struct_from_fields_in_context(
            runtime,
            fields
                .iter()
                .filter_map(|(name, value)| value.map(|value| (*name, value))),
        )?;
        if cancellation.is_cancelled() {
            return Err(crate::execution::ExecutionServiceError::Cancelled
                .into_runtime_error_in_context(Some(runtime)));
        }
        if let Some(owner) = &owner {
            owner
                .checkpoint(runtime)
                .map_err(|cause| language::allocation(runtime, cause))?;
        }
        Ok(ProfilerKnownFunctionProjection {
            fields,
            availability: ProfilerKnownFieldAvailability {
                file_name: file_name.is_some(),
                total_time: total_time.is_some(),
            },
            collection_fault: self.status.fault,
            complete_call_coverage: self.complete_call_coverage(),
        })
    }
}
