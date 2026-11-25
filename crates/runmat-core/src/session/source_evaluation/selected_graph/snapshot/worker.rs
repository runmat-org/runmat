//! A job worker's own selected program, issued from the job's admitted code.

use super::*;
use runmat_runtime::context::RuntimeContext;

impl SelectedGraphSnapshot {
    /// Import a job's admitted code into this worker session, as a restored
    /// callable is imported, and issue unit 0 as the selected program through
    /// the same snapshot owner the client uses. The capture check runs here,
    /// so a code mismatch fails before the job body starts.
    pub(in crate::session) fn admitted_worker_program(
        evaluator: &Rc<SessionSourceEvaluator>,
        runtime: &RuntimeContext,
        code: &runmat_vm::RestoredSelectedGraph,
    ) -> Result<DeferredGraphProgram, RuntimeError> {
        super::restored::import_selected_code(evaluator, runtime, code)?;
        let primary = SelectedGraphPrimary::admitted_worker_unit(code.primary_unit()?)
            .map_err(worker_unavailable)?;
        SelectedGraphUnits::new(&primary).map_err(|error| worker_unavailable(error.to_string()))?;
        Ok(Self::program(Rc::new(primary), evaluator))
    }
}

impl crate::RunMatSession {
    /// The selected program for a job this worker runs: parfor, spmd and
    /// parfeval inside the job submit their work from the job's own code.
    pub fn admitted_graph_program(
        &self,
        runtime: &RuntimeContext,
        code: &runmat_vm::RestoredSelectedGraph,
    ) -> Result<DeferredGraphProgram, RuntimeError> {
        SelectedGraphSnapshot::admitted_worker_program(&self.source_evaluator, runtime, code)
    }
}

fn worker_unavailable(message: impl Into<String>) -> RuntimeError {
    runmat_runtime::build_runtime_error(message)
        .with_identifier("RunMat:Execution:SelectedCallableUnavailable")
        .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
        .build()
}
