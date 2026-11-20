//! Gated host admission of live task handles using ordinary executable setup.

use runmat_runtime::execution::RootedValue;

use crate::build_tool::{
    require_task_admission_workspace, AdmittedBuildTaskFunctions, SelectedBuildFile,
};
use crate::{InvocationControl, RunError, RunMatSession};

use super::ensure_invocation_allowed;

impl RunMatSession {
    /// Admit existing handles against the selected build file, without running
    /// its primary function or executing any task. Language entrypoints must
    /// use the already active prepared graph instead of reentering a session.
    #[doc(hidden)]
    pub fn admit_build_task_functions(
        &mut self,
        build_file: &SelectedBuildFile,
        functions: RootedValue,
        control: &InvocationControl,
    ) -> Result<AdmittedBuildTaskFunctions, RunError> {
        ensure_invocation_allowed(control, &self.runtime_context)?;
        require_task_admission_workspace(&self.runtime_context)?;
        let prepared = self.prepare_direct_executable(build_file.executable())?;
        ensure_invocation_allowed(control, &prepared.runtime)?;
        let selected = build_file.admit_task_functions(
            &prepared.runtime,
            prepared.selected.source_owner(),
            &prepared.bytecode.function_registry,
            functions,
        )?;
        ensure_invocation_allowed(control, &prepared.runtime)?;
        Ok(selected)
    }
}
