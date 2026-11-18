//! Named workspace decoding cannot enter the positional fetch path.
use super::*;

pub(super) struct SelectedScriptResult {
    pub(super) inner: SelectedGraphResult,
    pub(super) compatibility_mode: runmat_execution::LanguageCompatibilityMode,
}

impl GraphResultReceipt for SelectedScriptResult {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn same_selected_admission(&self, other: &dyn GraphResultReceipt) -> bool {
        other.as_any().downcast_ref::<Self>().is_some_and(|other| {
            self.compatibility_mode == other.compatibility_mode
                && self.inner.same_selected_admission(&other.inner)
        })
    }

    fn check_issuing_context(
        &self,
        runtime: &runmat_runtime::context::RuntimeContext,
    ) -> Result<(), ExecutionServiceError> {
        self.inner.check_issuing_context(runtime)
    }

    fn decode_in_context(
        &self,
        runtime: &runmat_runtime::context::RuntimeContext,
        _graph: &PayloadGraph,
    ) -> Result<RootedValueSequence, ExecutionServiceError> {
        self.check_issuing_context(runtime)?;
        Err(ExecutionServiceError::InvalidOutputContract)
    }

    fn decode_workspace_in_context(
        &self,
        runtime: &runmat_runtime::context::RuntimeContext,
        graph: &PayloadGraph,
    ) -> Result<runmat_runtime::execution::RootedNamedWorkspace, ExecutionServiceError> {
        // Wrong callers are refused before shape/name inspection or allocation.
        self.check_issuing_context(runtime)?;
        runmat_vm::validate_script_workspace_names(
            runtime,
            graph,
            self.compatibility_mode,
            self.inner.limits,
        )
        .map_err(ExecutionServiceError::from)?;
        let values = self.inner.decode_values_in_context(runtime, graph)?;
        runmat_runtime::execution::RootedNamedWorkspace::from_rooted_struct_in_context(
            values, runtime,
        )
    }

    fn decode_failure_in_context(
        &self,
        runtime: &runmat_runtime::context::RuntimeContext,
        failure: &runmat_execution::ProgramRuntimeFailure,
    ) -> Result<RuntimeError, ExecutionServiceError> {
        self.inner.decode_failure_in_context(runtime, failure)
    }
}
