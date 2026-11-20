//! Gated host admission of live task handles using ordinary executable setup.

use std::path::Path;

use runmat_runtime::execution::RootedValue;

use crate::build_tool::{
    check_task_admission, require_task_admission_workspace, AdmittedBuildTaskFunctions,
    SelectedBuildFile,
};
use crate::{ExecutableSource, InvocationControl, RunError, RunMatSession};

use super::{ensure_invocation_allowed, runtime_error};

impl RunMatSession {
    /// Compile an explicit build file through the selected filesystem.
    /// The caller chooses the file; this method never searches parent
    /// folders or the language path. Its primary function does not run.
    pub async fn capture_build_file(
        &mut self,
        path: &Path,
        control: &InvocationControl,
    ) -> Result<SelectedBuildFile, RunError> {
        ensure_invocation_allowed(control, &self.runtime_context)?;
        if !path
            .extension()
            .and_then(std::ffi::OsStr::to_str)
            .is_some_and(|extension| extension.eq_ignore_ascii_case("m"))
        {
            return Err(build_file_error("select an explicit .m build file"));
        }
        let external = control.cancellation();
        let admission = self.admit_execution(external.as_ref());
        let runtime = self
            .runtime_context
            .clone()
            .with_cancellation_token(admission.token());
        {
            let _scope = runtime.enter();
            check_task_admission(&runtime)?;
            require_task_admission_workspace(&runtime)?;
        }
        runtime
            .cpu_cooperation()
            .await_cancellable(runtime.scope(self.ensure_user_path_hydrated()))
            .await
            .map_err(|error| RunError::Runtime(error.into_runtime_error()))??;
        let (filesystem, resolved) = {
            let _scope = runtime.enter();
            check_task_admission(&runtime)?;
            runmat_filesystem::CapturedReadScope::capture_selected(&[path], None)
                .map_err(|error| build_file_error(error.to_string()))?
        };
        let [path] = resolved.as_slice() else {
            return Err(build_file_error(
                "the selected filesystem did not issue one source path",
            ));
        };
        runtime
            .cpu_cooperation()
            .await_cancellable(runtime.scope(filesystem.run(async {
                check_task_admission(&runtime)?;
                let project = self
                    .project_handoff
                    .as_ref()
                    .map(|handoff| &handoff.project);
                let (path, source) = ExecutableSource::capture_selected_path(path, project)
                    .await
                    .map_err(build_file_error)?;
                check_task_admission(&runtime)?;
                let executable = self.compile_executable_unit(source, None).await?;
                ensure_invocation_allowed(control, &runtime)?;
                check_task_admission(&runtime)?;
                let file = SelectedBuildFile::from_executable(executable)
                    .map(|file| file.with_captured_path(path))
                    .map_err(build_file_error)?;
                ensure_invocation_allowed(control, &runtime)?;
                Ok(file)
            })))
            .await
            .map_err(|error| RunError::Runtime(error.into_runtime_error()))?
            .map_err(|error| build_file_error(error.to_string()))?
    }

    /// Select real callable descriptors for the file's declared task
    /// functions, in source order, without running the build-file constructor.
    /// This is not a substitute for calling an authored `buildplan(fcns)`
    /// whose selected handles, order, or plan mutations can differ.
    pub fn discover_build_file_task_functions(
        &mut self,
        build_file: &SelectedBuildFile,
        control: &InvocationControl,
    ) -> Result<AdmittedBuildTaskFunctions, RunError> {
        ensure_invocation_allowed(control, &self.runtime_context)?;
        require_task_admission_workspace(&self.runtime_context)?;
        let prepared = self.prepare_direct_executable(build_file.executable())?;
        ensure_invocation_allowed(control, &prepared.runtime)?;
        let result = {
            let _scope = prepared.runtime.enter();
            build_file.admit_declared_task_functions(
                &prepared.runtime,
                prepared.selected.source_owner(),
                &prepared.bytecode.function_registry,
            )?
        };
        ensure_invocation_allowed(control, &prepared.runtime)?;
        Ok(result)
    }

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

fn build_file_error(message: impl Into<String>) -> RunError {
    runtime_error("RunMat:BuildTool:SelectedBuildFile", message.into())
}
