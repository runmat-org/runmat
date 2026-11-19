//! Paired known fields from one frozen row/index owner, never a full info report.
use super::*;
use crate::execution::RootedValue;

pub struct ProfilerKnownReportProjection {
    fields: RootedValue,
    row_availability: HostControlVec<ProfilerKnownFieldAvailability>,
    pub common_availability: ProfilerKnownFieldAvailability,
    pub prerequisites: ProfilerReportPrerequisites,
    pub history_truncated: bool,
}
impl ProfilerKnownReportProjection {
    /// Only FunctionTable and FunctionHistory are present. FunctionTable keeps
    /// its known column intersection; this value cannot replace full info.
    pub fn fields(&self) -> &RootedValue {
        &self.fields
    }
    pub fn row_availability(&self) -> &[ProfilerKnownFieldAvailability] {
        &self.row_availability
    }
}
impl ProfilerInfoProjection {
    pub async fn project_known_report_fields(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<ProfilerKnownReportProjection, crate::RuntimeError> {
        self.snapshot().project_known_report_fields(runtime).await
    }
}
impl ProfilerSnapshot {
    /// Pair the existing nonempty N-by-1 known table with its own recorded
    /// double history, preserving exact one-based row indices. No clock fields
    /// or unqualified disabled-history/empty-table representation is substituted.
    pub async fn project_known_report_fields(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<ProfilerKnownReportProjection, crate::RuntimeError> {
        if self.context != runtime.local_identity() {
            return Err(crate::execution::ExecutionServiceError::ForeignScope
                .into_runtime_error_in_context(Some(runtime)));
        }
        let cancellation = runtime.cancellation();
        if cancellation.is_cancelled() {
            return Err(crate::execution::ExecutionServiceError::Cancelled
                .into_runtime_error_in_context(Some(runtime)));
        }
        if self.history_mode == ProfilerHistoryMode::None {
            return Err(language::invalid(
                "disabled FunctionHistory geometry is unqualified",
            ));
        }
        let owner = HostControlAllocationOwner::capture(runtime)
            .map_err(|cause| language::allocation(runtime, cause))?;
        let check = || {
            if cancellation.is_cancelled() {
                return Err(crate::execution::ExecutionServiceError::Cancelled
                    .into_runtime_error_in_context(Some(runtime)));
            }
            if !cancellation.same_generation(&runtime.cancellation()) {
                return Err(language::allocation(
                    runtime,
                    HostAllocationError::StaleAuthority,
                ));
            }
            if let Some(owner) = &owner {
                owner
                    .checkpoint(runtime)
                    .map_err(|cause| language::allocation(runtime, cause))?;
                owner
                    .check_current()
                    .map_err(|cause| language::allocation(runtime, cause))?;
            } else {
                super::super::host_allocation::require_unbounded_workspace(
                    Some(runtime),
                    "profile",
                    "host allocation policy changed during report projection",
                )?;
            }
            if cancellation.is_cancelled() {
                return Err(crate::execution::ExecutionServiceError::Cancelled
                    .into_runtime_error_in_context(Some(runtime)));
            }
            if !cancellation.same_generation(&runtime.cancellation()) {
                return Err(language::allocation(
                    runtime,
                    HostAllocationError::StaleAuthority,
                ));
            }
            Ok(())
        };
        check()?;
        let table = self.project_known_function_table(runtime)?;
        let history = self
            .project_recorded_function_history(runtime)
            .await?
            .ok_or_else(|| language::invalid("recorded FunctionHistory is unavailable"))?;
        check()?;
        // Both original roots survive construction of the exact final ordered
        // structure. The final children retain their physical payload owners.
        let fields = crate::execution::structure::construct_struct_from_fields_in_context(
            runtime,
            [
                ("FunctionTable", table.table().value()),
                ("FunctionHistory", history.value()),
            ]
            .into_iter(),
        )?;
        check()?;
        let common_availability = table.common_availability;
        let row_availability = table.into_row_availability();
        Ok(ProfilerKnownReportProjection {
            fields,
            row_availability,
            common_availability,
            prerequisites: self.report_prerequisites(),
            history_truncated: self.status.history_truncated,
        })
    }
}
