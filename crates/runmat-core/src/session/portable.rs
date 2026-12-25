//! Portable execution is a session invocation of an original compiler product.
use super::RunMatSession;
use crate::{ExecutableUnit, InvocationControl, ProcedureInvocation, ProcedureTarget};
use runmat_execution::ExecutableEntrypointKind;

impl RunMatSession {
    /// Invoke a complete compiler product through this session's existing host
    /// ports, language policy and frozen project. Artifact transport belongs to
    /// the caller; core owns the executable and invocation semantics.
    pub async fn invoke_portable_unit(
        &mut self,
        envelope: &runmat_execution::ExecutableUnitEnvelope,
        arguments: Vec<runmat_value::Value>,
        requested_outputs: usize,
        control: &InvocationControl,
    ) -> Result<runmat_runtime::execution::RootedValueSequence, String> {
        let unit = ExecutableUnit::from_portable_envelope(envelope)?;
        if unit.revision().program_revision.environment()
            != crate::program_environment(self.compat_mode())
        {
            return Err("portable program environment differs from the configured session".into());
        }
        if let Some(project) = self.project_revision() {
            let revision = &unit.revision().program_revision;
            if revision.graph_digest().bytes() != project.graph_digest.bytes()
                || revision.source_digest().bytes() != project.source_revision.bytes()
            {
                return Err(
                    "portable program revision differs from the installed frozen project".into(),
                );
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        let unit = self.with_programs_of_this_computer(unit)?;
        let target = match envelope.manifest.identity.entrypoint_kind {
            ExecutableEntrypointKind::Script => ProcedureTarget::Entrypoint,
            ExecutableEntrypointKind::DeclarationOnly => {
                return Err("declaration-only product has no invocable entrypoint".into())
            }
            ExecutableEntrypointKind::Function => ProcedureTarget::SemanticFunction(
                envelope
                    .manifest
                    .identity
                    .entrypoint_function
                    .ok_or("portable function product has no entrypoint function")?,
            ),
        };
        let result = self
            .invoke_executable(
                &unit,
                ProcedureInvocation {
                    target,
                    arguments: crate::ProcedureArguments::Source(arguments),
                    requested_outputs,
                },
                control,
            )
            .await
            .map_err(|error| error.to_string())?;
        // A host's output count is an exact contract. At nargout = 0 a user
        // function may still hand back its first output (statement `f();`
        // semantics, where it becomes ans); a portable invocation that
        // requested no outputs returns none.
        if requested_outputs == 0 && !result.value().is_empty() {
            return runmat_runtime::execution::RootedValueSequence::new(
                runmat_value::ValueSequence::empty(),
            )
            .map_err(|error| error.into_runtime_error().to_string());
        }
        Ok(result)
    }

    /// A program without a project bundle says that it needs Python, and not which one. In a
    /// computation-only session whose host allows outside code, that is this computer's.
    #[cfg(not(target_arch = "wasm32"))]
    fn with_programs_of_this_computer(
        &mut self,
        unit: ExecutableUnit,
    ) -> Result<ExecutableUnit, String> {
        let needed = unit.inferred_interop_manifest();
        if needed == runmat_types::InteropManifest::empty()
            || self.project_handoff.is_some()
            || !self.runtime_context.service_ports().allows_outside_code()
        {
            return Ok(unit);
        }
        match self.prepare_selected_project_foreign(&needed)? {
            Some(prepared) => unit.with_prepared_interop(&prepared),
            None => Ok(unit),
        }
    }
}

#[cfg(test)]
mod tests;
