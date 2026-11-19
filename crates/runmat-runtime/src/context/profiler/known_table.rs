//! Common known fields in retained row order; no complete MATLAB report.
use super::*;
use crate::execution::RootedValue;
use runmat_value::Value;

pub struct ProfilerKnownFunctionTableProjection {
    table: RootedValue,
    row_availability: HostControlVec<ProfilerKnownFieldAvailability>,
    /// Only fields available for every retained row enter the structure array.
    pub common_availability: ProfilerKnownFieldAvailability,
    pub collection_fault: Option<ProfilerFault>,
    pub complete_call_coverage: bool,
}
impl ProfilerKnownFunctionTableProjection {
    pub fn table(&self) -> &RootedValue {
        &self.table
    }
    /// Index i refers to snapshot.functions()[i] and table row i. A missing
    /// column does not erase the fact that some individual rows knew it.
    pub fn row_availability(&self) -> &[ProfilerKnownFieldAvailability] {
        &self.row_availability
    }
    pub(super) fn into_row_availability(self) -> HostControlVec<ProfilerKnownFieldAvailability> {
        self.row_availability
    }
}
impl ProfilerInfoProjection {
    pub fn project_known_function_table(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<ProfilerKnownFunctionTableProjection, crate::RuntimeError> {
        self.snapshot().project_known_function_table(runtime)
    }
}
impl ProfilerSnapshot {
    /// Nonempty N-by-1 internal table, using canonical scalar representation
    /// for N=1. Uniform fields are the intersection of the known scalar rows.
    /// Empty geometry and the complete MATLAB field set remain unqualified.
    pub fn project_known_function_table(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<ProfilerKnownFunctionTableProjection, crate::RuntimeError> {
        if self.context != runtime.local_identity() {
            return Err(crate::execution::ExecutionServiceError::ForeignScope
                .into_runtime_error_in_context(Some(runtime)));
        }
        let count = self.functions().len();
        if count == 0 {
            return Err(language::invalid(
                "empty FunctionTable geometry is unqualified",
            ));
        }
        let owner = HostControlAllocationOwner::capture(runtime)
            .map_err(|cause| language::allocation(runtime, cause))?;
        let cancellation = runtime.cancellation();
        let check = || {
            if cancellation.is_cancelled() {
                return Err(crate::execution::ExecutionServiceError::Cancelled
                    .into_runtime_error_in_context(Some(runtime)));
            }
            if let Some(owner) = &owner {
                owner
                    .checkpoint(runtime)
                    .map_err(|cause| language::allocation(runtime, cause))?;
            }
            Ok(())
        };
        check()?;
        let mut rows = HostControlVec::with_capacity(count, owner.as_ref())
            .map_err(|cause| language::allocation(runtime, cause))?;
        let mut row_availability = HostControlVec::with_capacity(count, owner.as_ref())
            .map_err(|cause| language::allocation(runtime, cause))?;
        let mut common = ProfilerKnownFieldAvailability {
            function_name: true,
            file_name: true,
            total_time: true,
        };
        for index in 0..count {
            check()?;
            let row = self.project_known_function_fields(runtime, index)?;
            common.function_name &= row.availability.function_name;
            common.file_name &= row.availability.file_name;
            common.total_time &= row.availability.total_time;
            row_availability.try_push(row.availability).map_err(|_| {
                language::invalid("FunctionTable availability backing exceeded its admission")
            })?;
            rows.try_push(row).map_err(|_| {
                language::invalid("FunctionTable row backing exceeded its admission")
            })?;
        }
        let columns = [
            ("FunctionName", common.function_name),
            ("FileName", common.file_name),
            ("NumCalls", true),
            ("TotalTime", common.total_time),
        ];
        // The existing output constructor admits final keys, map, shape and
        // slots. Original scalar roots remain alive until publication; final
        // children retain their physical character/numeric owners afterward.
        let table = crate::execution::structure::construct_generated_structure(
            Some(runtime),
            columns
                .iter()
                .filter_map(|(name, present)| present.then_some(*name)),
            &[count, 1],
            |name, index| {
                let Value::Struct(row) = rows[index].fields().value() else {
                    return Err(language::invalid(
                        "known profiler row is not a scalar structure",
                    ));
                };
                row.fields.get(name).ok_or_else(|| {
                    language::invalid("known profiler column differs from its availability")
                })
            },
        )?;
        check()?;
        Ok(ProfilerKnownFunctionTableProjection {
            table,
            row_availability,
            common_availability: common,
            collection_fault: self.status.fault,
            complete_call_coverage: self.complete_call_coverage(),
        })
    }
}
