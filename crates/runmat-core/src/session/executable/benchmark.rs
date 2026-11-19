//! Reuse immutable executable admission for one benchmark workload.

use crate::{ExecutableUnit, InvocationControl, ProcedureInvocation, RunError, RunMatSession};
use runmat_runtime::{context::measure_selected_workload_column, execution::RootedValue};
use std::num::NonZeroUsize;

impl RunMatSession {
    /// Root host entry for one compiled workload measurement. Measure this
    /// immutable entrypoint repeatedly, including normal procedure admission
    /// and cleanup. The program must complete its observable work before
    /// returning. The caller supplies the workload; no release/reference
    /// workload is inferred from a filename or package name.
    pub async fn measure_compiled_workload(
        &mut self,
        unit: &ExecutableUnit,
        repetitions: NonZeroUsize,
        control: &InvocationControl,
    ) -> Result<RootedValue, RunError> {
        if runmat_runtime::context::legacy::active().is_some() {
            return Err(runmat_runtime::build_runtime_error(
                "compiled benchmark measurement requires a root host call",
            )
            .with_identifier("RunMat:bench:RootHostRequired")
            .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
            .build()
            .into());
        }
        let admission = self.admit_execution(control.cancellation().as_ref());
        let runtime = self
            .runtime_context
            .clone()
            .with_cancellation_token(admission.token());
        // Nested invocations inherit the outer admission, including the
        // caller's cancellation and deadline, rather than starting a new root.
        let nested = InvocationControl::default();
        let result = measure_selected_workload_column(&runtime, repetitions, async || {
            self.invoke_executable(unit, ProcedureInvocation::entrypoint(), &nested)
                .await?;
            Ok::<(), RunError>(())
        })
        .await;
        drop(admission);
        result
    }
}
