//! Column-major projection of the frozen profiler history.

use super::*;
use crate::context::host_allocation::{
    CapturedHostAllocation, HostAllocationPlan, HostAllocationReceipt,
};
use crate::execution::RootedValue;
use runmat_value::{NumericDType, Tensor, Value};

impl ProfilerSnapshot {
    /// Project the recorded prefix using this snapshot's one-based function row
    /// indices. `None` means history was disabled, not an empty recorded sequence.
    /// The caller still needs to qualify and publish the referenced FunctionTable.
    pub async fn project_recorded_function_history(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<Option<RootedValue>, crate::RuntimeError> {
        if self.context != runtime.local_identity() {
            return Err(crate::execution::ExecutionServiceError::ForeignScope
                .into_runtime_error_in_context(Some(runtime)));
        }
        if runtime.cancellation().is_cancelled() {
            return Err(crate::execution::ExecutionServiceError::Cancelled
                .into_runtime_error_in_context(Some(runtime)));
        }
        if self.history_mode == ProfilerHistoryMode::None {
            return Ok(None);
        }
        let captured = CapturedHostAllocation::capture(runtime)
            .map_err(|cause| language::allocation(runtime, cause))?;
        self.project_recorded_function_history_captured(runtime, &captured)
            .await
    }

    pub(super) async fn project_recorded_function_history_captured(
        &self,
        runtime: &RuntimeContext,
        captured: &CapturedHostAllocation,
    ) -> Result<Option<RootedValue>, crate::RuntimeError> {
        if self.context != runtime.local_identity() {
            return Err(crate::execution::ExecutionServiceError::ForeignScope
                .into_runtime_error_in_context(Some(runtime)));
        }
        captured
            .check(runtime)
            .map_err(|cause| language::allocation(runtime, cause))?;
        let rows = match self.history_mode {
            ProfilerHistoryMode::None => return Ok(None),
            ProfilerHistoryMode::Sequence => 2,
            ProfilerHistoryMode::Timestamp => 4,
        };
        let shape = [rows, self.history().len()];
        let retained = HostAllocationPlan::retained_tensor_bytes(NumericDType::F64, &shape)
            .map_err(|cause| language::allocation(runtime, cause))?;
        let plan = HostAllocationPlan::new(0, retained)
            .map_err(|cause| language::allocation(runtime, cause))?;
        let receipt = captured
            .admit(runtime, plan)
            .map_err(|cause| language::allocation(runtime, cause))?;
        let tensor = if let Some(receipt) = receipt {
            let mut output = receipt
                .exact_output_tensor(runtime, NumericDType::F64, &shape)
                .map_err(|cause| language::allocation(runtime, cause))?;
            self.fill_recorded_history(
                runtime,
                rows,
                output.as_f64_slice_mut().expect("history output is double"),
                Some(&receipt),
            )
            .await?;
            receipt
                .checkpoint(runtime)
                .map_err(|cause| language::allocation(runtime, cause))?;
            output
                .into_tensor()
                .map_err(|cause| language::allocation(runtime, cause.into()))?
        } else {
            let len = rows
                .checked_mul(self.history().len())
                .ok_or_else(|| language::allocation(runtime, HostAllocationError::Overflow))?;
            let mut output = runmat_value::exact_capacity_vec(len)
                .map_err(|cause| language::allocation(runtime, cause.into()))?;
            output.resize(len, 0.0);
            self.fill_recorded_history(runtime, rows, &mut output, None)
                .await?;
            captured
                .check(runtime)
                .map_err(|cause| language::allocation(runtime, cause))?;
            Tensor::new_2d(output, rows, shape[1]).map_err(language::invalid)?
        };
        captured
            .check(runtime)
            .map_err(|cause| language::allocation(runtime, cause))?;
        RootedValue::in_captured_context(Value::Tensor(tensor), runtime, captured).map(Some)
    }

    async fn fill_recorded_history(
        &self,
        runtime: &RuntimeContext,
        rows: usize,
        output: &mut [f64],
        receipt: Option<&HostAllocationReceipt>,
    ) -> Result<(), crate::RuntimeError> {
        let mut cooperation = runtime.cpu_cooperation();
        for (column, event) in output.chunks_exact_mut(rows).zip(self.history()) {
            cooperation
                .checkpoint(1)
                .await
                .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))?;
            if let Some(receipt) = receipt {
                receipt
                    .checkpoint(runtime)
                    .map_err(|cause| language::allocation(runtime, cause))?;
            }
            let function = event
                .function
                .filter(|&index| index < self.functions().len())
                .and_then(|index| index.checked_add(1))
                .filter(|&index| (index as u128) <= (1u128 << 53))
                .ok_or_else(|| incomplete("a recorded event has no exact FunctionTable index"))?;
            column[0] = if event.exit { 1.0 } else { 0.0 };
            column[1] = function as f64;
            if rows == 4 {
                let epoch = event
                    .timestamp
                    .as_ref()
                    .filter(|stamp| stamp.domain() == &self.clock_domain)
                    .map(RuntimePhysicalClockObservation::epoch_since_unix)
                    .filter(|stamp| stamp.as_secs() <= (1u64 << 53))
                    .ok_or_else(|| incomplete("a recorded event has no exact clock timestamp"))?;
                column[2] = epoch.as_secs() as f64;
                column[3] = f64::from(epoch.subsec_micros());
            }
        }
        Ok(())
    }
}

fn incomplete(reason: &str) -> crate::RuntimeError {
    crate::build_runtime_error(format!("profile: {reason}"))
        .with_builtin("profile")
        .with_identifier("RunMat:Profiler:IncompleteReport")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}
