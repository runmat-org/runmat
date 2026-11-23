//! Paired known fields from one frozen row/index owner, never a full info report.
use super::*;
use crate::execution::RootedValue;
use runmat_value::Value;

pub struct ProfilerKnownReportProjection {
    fields: RootedValue,
    row_availability: HostControlVec<ProfilerKnownFieldAvailability>,
    pub common_availability: ProfilerKnownFieldAvailability,
    pub prerequisites: ProfilerReportPrerequisites,
    pub history_truncated: bool,
}
impl ProfilerKnownReportProjection {
    /// FunctionTable keeps its known column intersection. Name identifies the
    /// actual profiler; ClockPrecision is present only when reported by the
    /// selected clock owner. This value cannot replace full info.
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
    /// double history, preserving exact one-based row indices. Unqualified
    /// clock or disabled-history/empty-table values are never substituted.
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
        let captured = super::super::host_allocation::CapturedHostAllocation::capture(runtime)
            .map_err(|cause| language::allocation(runtime, cause))?;
        self.project_known_report_fields_captured(runtime, &captured)
            .await
    }

    pub(super) async fn project_known_report_fields_captured(
        &self,
        runtime: &RuntimeContext,
        captured: &super::super::host_allocation::CapturedHostAllocation,
    ) -> Result<ProfilerKnownReportProjection, crate::RuntimeError> {
        if self.context != runtime.local_identity() {
            return Err(crate::execution::ExecutionServiceError::ForeignScope
                .into_runtime_error_in_context(Some(runtime)));
        }
        if self.history_mode == ProfilerHistoryMode::None {
            return Err(language::invalid(
                "disabled FunctionHistory geometry is unqualified",
            ));
        }
        let check = || {
            captured
                .check(runtime)
                .map_err(|cause| language::allocation(runtime, cause))
        };
        check()?;
        let table = self.project_known_function_table_captured(runtime, captured)?;
        let history = self
            .project_recorded_function_history_captured(runtime, captured)
            .await?
            .ok_or_else(|| language::invalid("recorded FunctionHistory is unavailable"))?;
        check()?;
        // Both original roots survive construction of the exact final ordered
        // structure. The final children retain their physical payload owners.
        let precision = self
            .clock_precision()
            .map(|value| Value::Num(value.as_secs_f64()));
        let speed = self.clock_speed_hz().map(Value::Num);
        let name = language::character_parts_captured(runtime, captured, &["RunMat"])?;
        let fields = crate::execution::structure::construct_struct_from_fields_in_captured_context(
            runtime,
            captured,
            [
                ("FunctionTable", Some(table.table().value())),
                ("FunctionHistory", Some(history.value())),
                ("ClockPrecision", precision.as_ref()),
                ("ClockSpeed", speed.as_ref()),
                ("Name", Some(&name)),
            ]
            .into_iter()
            .filter_map(|(name, value)| value.map(|value| (name, value))),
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
