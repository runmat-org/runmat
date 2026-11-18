//! Explicit selected-host protocol support. Placement and wire fields cannot
//! issue this local, single-use admission for a worker Runtime.
use super::*;
use runmat_execution::resource::Capability;
use runmat_execution_artifact::ArchiveAdmittedGraphExecutionRequest;
use runmat_runtime::context::{PortableConsoleHost, RuntimeContext, RuntimeContextLocalId};
use std::collections::BTreeSet;

pub struct SelectedScriptWorkerAdmission {
    context: RuntimeContextLocalId,
    primary_digest: runmat_execution::Digest,
    console: Option<Rc<PortableConsoleHost>>,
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
            console: None,
        })
    }

    /// Attach the selected host's existing console capture explicitly. The
    /// worker neither creates another transcript nor assumes responsibility
    /// for sealing the original owner at terminal publication.
    pub fn with_console(
        mut self,
        runtime: &RuntimeContext,
        admitted: &ArchiveAdmittedGraphExecutionRequest,
        console: Rc<PortableConsoleHost>,
    ) -> Result<Self, runmat_runtime::RuntimeError> {
        self.ensure_matches(runtime, admitted)?;
        runmat_runtime::context::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "batch",
            "Script console host selection requires admitted control storage",
        )?;
        if self
            .console
            .as_ref()
            .is_some_and(|prior| !Rc::ptr_eq(prior, &console))
        {
            return Err(graph_error(
                "selected Script console owner cannot be replaced",
            ));
        }
        let limits = admitted
            .request()
            .invocation_controls
            .as_ref()
            .and_then(|controls| controls.console)
            .ok_or_else(|| {
                graph_error("Script console subgrant has no original invocation controls")
            })?;
        runtime
            .clone()
            .with_service_ports(runtime.service_ports().clone().with_host(console.clone()))
            .validate_invocation_console(Some(limits))?;
        self.console = Some(console);
        Ok(self)
    }

    fn ensure_matches(
        &self,
        runtime: &RuntimeContext,
        admitted: &ArchiveAdmittedGraphExecutionRequest,
    ) -> Result<(), runmat_runtime::RuntimeError> {
        if self.context != runtime.local_identity()
            || self.primary_digest
                != runmat_execution::Digest::sha256(&admitted.request().artifact.executable_bytes)
        {
            return Err(graph_error(
                "script worker admission differs from its selected Runtime or primary program",
            ));
        }
        Ok(())
    }

    pub(super) fn check(
        self,
        runtime: &RuntimeContext,
        admitted: &ArchiveAdmittedGraphExecutionRequest,
    ) -> Result<Option<Rc<PortableConsoleHost>>, ProgramExecutionResponse> {
        self.ensure_matches(runtime, admitted)
            .map_err(|error| failure(error.to_string()))?;
        Ok(self.console)
    }
}
