//! Bounded known-field projection, explicitly not a complete MATLAB report.
use super::*;
use crate::execution::RootedValue;
use runmat_value::Value;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProfilerKnownFieldAvailability {
    pub function_name: bool,
    pub file_name: bool,
    pub total_time: bool,
    pub recursion: bool,
}
/// Facts about the retained rows, without allocating language output or
/// claiming the remaining MATLAB FunctionTable schema.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ProfilerKnownFunctionTableEvidence {
    pub rows: usize,
    pub missing_function_names: usize,
    pub missing_file_names: usize,
    pub missing_total_times: usize,
    pub missing_recursion_rows: usize,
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
    /// Read the exact same availability policy used by field publication.
    /// Snapshot ownership already retains the immutable name/source facts.
    pub fn known_function_table_evidence(&self) -> ProfilerKnownFunctionTableEvidence {
        let mut evidence = ProfilerKnownFunctionTableEvidence::default();
        for row in self.functions() {
            let known = self.known_function_field_availability(row);
            evidence.rows += 1;
            evidence.missing_function_names += usize::from(!known.function_name);
            evidence.missing_file_names += usize::from(!known.file_name);
            evidence.missing_total_times += usize::from(!known.total_time);
            evidence.missing_recursion_rows += usize::from(!known.recursion);
        }
        evidence
    }

    fn known_function_field_availability(
        &self,
        row: &ProfilerFunctionTotals,
    ) -> ProfilerKnownFieldAvailability {
        ProfilerKnownFieldAvailability {
            function_name: function_name_parts(row).is_some(),
            file_name: row
                .source_facts()
                .is_some_and(|source| source.fullpath_name().is_some()),
            total_time: row.calls == row.completed && !self.has_indirect_recursion(),
            // A retained cycle is affirmative evidence. An incomplete
            // collector cannot prove that an unobserved cycle is absent.
            recursion: row.observed_recursion,
        }
    }

    /// Supported retained FunctionName forms, R2026a NumCalls and completed
    /// inclusive TotalTime (nonrecursive-call sum for direct recursion), plus
    /// FileName only when a real fullpath is retained.
    /// Unknown fields are omitted. Full report publication stays separately fenced.
    pub fn project_known_function_fields(
        &self,
        runtime: &RuntimeContext,
        index: usize,
    ) -> Result<ProfilerKnownFunctionProjection, crate::RuntimeError> {
        self.known_function_row(runtime, index)?;
        let captured = super::super::host_allocation::CapturedHostAllocation::capture(runtime)
            .map_err(|cause| language::allocation(runtime, cause))?;
        self.project_known_function_fields_captured(runtime, index, &captured)
    }

    fn known_function_row(
        &self,
        runtime: &RuntimeContext,
        index: usize,
    ) -> Result<&ProfilerFunctionTotals, crate::RuntimeError> {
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
        Ok(row)
    }

    pub(super) fn project_known_function_fields_captured(
        &self,
        runtime: &RuntimeContext,
        index: usize,
        captured: &super::super::host_allocation::CapturedHostAllocation,
    ) -> Result<ProfilerKnownFunctionProjection, crate::RuntimeError> {
        let row = self.known_function_row(runtime, index)?;
        captured
            .check(runtime)
            .map_err(|cause| language::allocation(runtime, cause))?;
        let availability = self.known_function_field_availability(row);
        let source = row.source_facts();
        let function_name = function_name_parts(row)
            .map(|parts| language::character_parts_captured(runtime, captured, &parts))
            .transpose()?;
        let file_name = source
            .as_ref()
            .and_then(|source| source.fullpath_name())
            .map(|path| language::character_parts_captured(runtime, captured, &[path]))
            .transpose()?;
        let calls = Value::Num(row.calls as f64);
        // An abandoned or unsettled call has no observed exit. Do not publish
        // the completed prefix as though it were the total for all recorded calls.
        let total_time = availability
            .total_time
            .then(|| Value::Num(row.nonrecursive_elapsed.as_secs_f64()));
        let is_recursive = availability.recursion.then_some(Value::Bool(true));
        let fields = [
            ("FunctionName", function_name.as_ref()),
            ("FileName", file_name.as_ref()),
            ("NumCalls", Some(&calls)),
            ("TotalTime", total_time.as_ref()),
            ("IsRecursive", is_recursive.as_ref()),
        ];
        let fields = crate::execution::structure::construct_struct_from_fields_in_captured_context(
            runtime,
            captured,
            fields
                .iter()
                .filter_map(|(name, value)| value.map(|value| (*name, value))),
        )?;
        captured
            .check(runtime)
            .map_err(|cause| language::allocation(runtime, cause))?;
        Ok(ProfilerKnownFunctionProjection {
            fields,
            availability,
            collection_fault: self.status.fault,
            complete_call_coverage: self.complete_call_coverage(),
        })
    }
}

/// Only plain declaration labels and the source-primary local form evidenced
/// by the pinned profile example. Path, package, method and nested spelling
/// require their own oracle; display strings do not supply that information.
fn function_name_parts(row: &ProfilerFunctionTotals) -> Option<[&str; 3]> {
    use runmat_types::FunctionSourceRole;
    use runmat_value::FunctionObservationNameOwnerKind;
    let metadata = row.definition_metadata()?;
    if metadata.class_owner().is_some() {
        return None;
    }
    let plain = |name: &str| {
        let mut bytes = name.bytes();
        bytes.next().is_some_and(|byte| byte.is_ascii_alphabetic())
            && bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
    };
    match metadata.source_role() {
        FunctionSourceRole::Primary => {
            let name = metadata.qualified_binding_name()?;
            (name == metadata.display_name() && plain(name)).then_some([name, "", ""])
        }
        FunctionSourceRole::Local => {
            let name = metadata.local_name()?;
            let owner = metadata.name_owner()?;
            (name == metadata.display_name()
                && plain(name)
                && plain(owner.display_name())
                && owner.kind() == FunctionObservationNameOwnerKind::SourcePrimary
                && owner.source_role() == FunctionSourceRole::Primary)
                .then_some([owner.display_name(), ">", name])
        }
        _ => None,
    }
}
