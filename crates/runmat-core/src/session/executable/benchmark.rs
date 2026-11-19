//! Reuse immutable executable admission for one benchmark workload.

use crate::{ExecutableUnit, InvocationControl, ProcedureInvocation, RunError, RunMatSession};
use runmat_runtime::{
    context::{measure_selected_workload_column, RuntimeContext},
    execution::RootedValue,
};
use std::{num::NonZeroUsize, ops::AsyncFnMut};

impl RunMatSession {
    /// Root host entry for one compiled workload measurement. Measure this
    /// immutable entrypoint repeatedly, including normal procedure admission
    /// and cleanup, and then await the caller's completion boundary in the
    /// same sample. A synchronous CPU workload can confirm completion at
    /// return. GPU submissions and queued navigation or graphics work need
    /// the owning host's actual completion receipt; if none is available,
    /// the callback must fail the sample. There is no default completion
    /// policy and no release/reference recipe inferred from the filename.
    pub async fn measure_compiled_workload(
        &mut self,
        unit: &ExecutableUnit,
        repetitions: NonZeroUsize,
        control: &InvocationControl,
        mut await_workload_completion: impl AsyncFnMut(&RuntimeContext) -> Result<(), RunError>,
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
        let nested = control.inherit_admitted_cancellation();
        let result = measure_selected_workload_column(&runtime, repetitions, async || {
            self.invoke_executable(unit, ProcedureInvocation::entrypoint(), &nested)
                .await?;
            await_workload_completion(&runtime).await
        })
        .await;
        drop(admission);
        result
    }
}
