//! Explicit selected-host protocol support. Placement and wire fields cannot
//! issue this local, single-use admission for a worker Runtime.
use super::*;
use runmat_execution::resource::Capability;
use runmat_execution_artifact::ArchiveAdmittedGraphExecutionRequest;
use runmat_runtime::context::{RuntimeContext, RuntimeContextLocalId};
use std::collections::BTreeSet;

pub struct SelectedScriptWorkerAdmission {
    context: RuntimeContextLocalId,
    primary_digest: runmat_execution::Digest,
}

impl SelectedScriptWorkerAdmission {
    /// The host supplies its selected worker's actual capabilities. This
    /// declares protocol support only; resource, source, foreign and request
    /// admission remain required and cannot be enlarged by this token.
    pub fn for_selected_host(
        runtime: &RuntimeContext,
        admitted: &ArchiveAdmittedGraphExecutionRequest,
        capabilities: &BTreeSet<Capability>,
    ) -> Result<Self, runmat_runtime::RuntimeError> {
        runmat_runtime::context::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "batch",
            "script worker admission requires admitted control storage",
        )?;
        let request = admitted.request();
        if !capabilities.contains(&Capability::GraphScriptWorkspaceV15)
            || request.schema_version != runmat_execution::value::GRAPH_REQUEST_SCHEMA_V15
            || !matches!(
                &request.roots,
                runmat_execution::value::GraphInvocationRoots::ScriptWorkspace { .. }
            )
        {
            return Err(graph_error(
                "selected worker does not admit this script protocol",
            ));
        }
        Ok(Self {
            context: runtime.local_identity(),
            primary_digest: runmat_execution::Digest::sha256(&request.artifact.executable_bytes),
        })
    }

    pub(super) fn check(
        self,
        runtime: &RuntimeContext,
        admitted: &ArchiveAdmittedGraphExecutionRequest,
    ) -> Result<(), ProgramExecutionResponse> {
        if self.context != runtime.local_identity()
            || self.primary_digest
                != runmat_execution::Digest::sha256(&admitted.request().artifact.executable_bytes)
        {
            return Err(failure(
                "script worker admission differs from its selected Runtime or primary program",
            ));
        }
        Ok(())
    }
}
