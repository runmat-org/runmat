//! Explicit selected-host protocol support. Placement and wire fields cannot
//! issue this local, single-use admission for a worker Runtime.
use super::*;
use runmat_execution::resource::Capability;
use runmat_execution_artifact::ArchiveAdmittedGraphExecutionRequest;
use runmat_runtime::context::{
    CapturedWorkerAttachments, PortableConsoleHost, RuntimeContext, RuntimeContextLocalId,
};
use std::collections::BTreeSet;

pub struct SelectedScriptWorkerAdmission {
    context: RuntimeContextLocalId,
    target: runmat_execution_artifact::ValidatedV15ScriptTarget,
    console: Option<Rc<PortableConsoleHost>>,
    attachments: Option<Rc<CapturedWorkerAttachments>>,
    durable: Option<(
        runmat_execution::ProgramExecutionAssignment,
        runmat_execution::JobId,
    )>,
}

pub(super) struct ScriptWorkerPorts {
    pub(super) console: Option<Rc<PortableConsoleHost>>,
    pub(super) attachments: Option<Rc<CapturedWorkerAttachments>>,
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
            target: admitted
                .v15_script_target()
                .map_err(|error| graph_error(error.to_string()))?,
            console: None,
            attachments: None,
            durable: None,
        })
    }

    /// Adopt the selected native stager's exact ordinary data receipt. Generic
    /// worker forks and a Script's claimed wire placement confer no subgrant.
    pub fn with_attachments(
        mut self,
        runtime: &RuntimeContext,
        admitted: &ArchiveAdmittedGraphExecutionRequest,
        attachments: Rc<CapturedWorkerAttachments>,
    ) -> Result<Self, runmat_runtime::RuntimeError> {
        self.ensure_matches(runtime, admitted)?;
        if !self
            .durable
            .as_ref()
            .is_some_and(|(assignment, job)| attachments.is_script_data_for(assignment, *job))
            || self
                .attachments
                .as_ref()
                .is_some_and(|prior| !Rc::ptr_eq(prior, &attachments))
        {
            return Err(graph_error(
                "Script attachment receipt differs from its selected durable attempt",
            ));
        }
        self.attachments = Some(attachments);
        Ok(self)
    }

    /// Selected native hosts call this only after verifying their private
    /// parent launch and complete staged artifact. Wire placement alone is
    /// not evidence that a host selected this execution route.
    pub fn for_selected_durable_host(
        runtime: &RuntimeContext,
        admitted: &ArchiveAdmittedGraphExecutionRequest,
        capabilities: &BTreeSet<Capability>,
        assignment: &runmat_execution::ProgramExecutionAssignment,
        job: runmat_execution::JobId,
    ) -> Result<Self, runmat_runtime::RuntimeError> {
        let mut admission = Self::for_selected_host(runtime, admitted, capabilities)?;
        assignment
            .validate()
            .map_err(|error| graph_error(error.to_string()))?;
        if !capabilities.contains(&Capability::ProcessIsolation)
            || assignment.backend != runmat_execution::PoolBackend::LocalProcesses
            || admitted.request().assignment.as_ref() != Some(assignment)
            || admitted.request().job_id != Some(job)
        {
            return Err(graph_error(
                "Script durable host differs from its verified placement",
            ));
        }
        admission.durable = Some((assignment.clone(), job));
        Ok(admission)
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
        if self.context != runtime.local_identity() || self.target.validate_for(admitted).is_err() {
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
    ) -> Result<ScriptWorkerPorts, ProgramExecutionResponse> {
        self.ensure_matches(runtime, admitted)
            .map_err(|error| failure(error.to_string()))?;
        match &self.durable {
            Some((assignment, job))
                if admitted.request().assignment.as_ref() == Some(assignment)
                    && admitted.request().job_id == Some(*job) => {}
            None if admitted.request().assignment.is_none()
                && admitted.request().job_id.is_none() => {}
            _ => {
                return Err(failure(
                    "Script workspace assigned-job authority requires an owned durable worker host",
                ))
            }
        }
        Ok(ScriptWorkerPorts {
            console: self.console,
            attachments: self.attachments,
        })
    }
}
