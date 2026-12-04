//! Child-local receipt of the existing authenticated private staged launch.
use super::*;
use runmat_execution::{resource::Capability, Digest, JobId, ProgramExecutionAssignment};
use runmat_execution_artifact::{ArchiveAdmittedGraphExecutionRequest, GraphExecutionRequest};
use runmat_runtime::context::{PortableConsoleHost, RuntimeContext};
use std::{collections::BTreeSet, rc::Rc};

pub(crate) struct VerifiedStagedScriptGrant {
    assigned_graph_digest: Digest,
    assignment: ProgramExecutionAssignment,
    job: JobId,
    attachment_digest: Option<Digest>,
}

impl VerifiedStagedScriptGrant {
    /// Called only after the private parent descriptor, exact stored digest /
    /// length and resource linkage have been verified. The parent stages a
    /// Script only while holding its selected-config, full-batch lease grant.
    pub(super) fn from_private_parent(
        request: &GraphExecutionRequest,
        reference: &StagedGraphWorkerReference,
        attachments: Option<&crate::supervisor::ExplicitGraphTaskHooks>,
    ) -> NativeExecutionResult<Self> {
        let invalid = |message: &str| NativeExecutionError::Protocol(message.into());
        let required = &reference.resources.required_capabilities;
        if !required.contains(&Capability::GraphScriptWorkspaceV15)
            || !required.contains(&Capability::ProcessIsolation)
            || reference.assignment.backend != runmat_execution::PoolBackend::LocalProcesses
            || request.assignment.as_ref() != Some(&reference.assignment)
        {
            return Err(invalid(
                "private Script launch lacks its original resource or placement linkage",
            ));
        }
        request
            .validate_v15_script_target()
            .map_err(|error| NativeExecutionError::Protocol(error.to_string()))?;
        request
            .recipe
            .validate_resource_request(&reference.resources)
            .map_err(|error| NativeExecutionError::Protocol(error.to_string()))?;
        let wire = usize::try_from(reference.stored_length)
            .map_err(|_| invalid("Script wire exceeds worker address space"))?;
        if request
            .input_allocation_floor_bytes(wire)
            .map_err(|error| NativeExecutionError::Protocol(error.to_string()))?
            > reference.resources.memory_bytes
        {
            return Err(invalid(
                "Script input exceeds its original memory reservation",
            ));
        }
        let job = request
            .job_id
            .ok_or_else(|| invalid("private Script launch lacks its parent-issued job"))?;
        Ok(Self {
            assigned_graph_digest: digest(request)?,
            assignment: reference.assignment.clone(),
            job,
            attachment_digest: script_attachment_digest(attachments)?,
        })
    }

    pub(crate) fn admit(
        self,
        runtime: &RuntimeContext,
        admitted: &ArchiveAdmittedGraphExecutionRequest,
        console: Option<Rc<PortableConsoleHost>>,
        attachments: Option<Rc<runmat_runtime::context::CapturedWorkerAttachments>>,
    ) -> Result<runmat_vm::SelectedScriptWorkerAdmission, Box<runmat_runtime::RuntimeError>> {
        runmat_runtime::context::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "batch",
            "Script worker receipt requires admitted control storage",
        )?;
        let invalid = || {
            runmat_runtime::build_runtime_error(
                "Script staged receipt differs from its complete assigned graph",
            )
            .with_identifier("RunMat:GraphScriptWorkerAuthority")
            .build()
        };
        // A certified empty hook inventory has no staged root and stands for
        // "no attachments"; a staged receipt must match the attached digest.
        let staged = attachments
            .as_ref()
            .is_some_and(|attachments| attachments.has_staged_root());
        if digest(admitted.request()).map_err(|_| invalid())? != self.assigned_graph_digest
            || staged != self.attachment_digest.is_some()
        {
            return Err(Box::new(invalid()));
        }
        // This fixed supported set is selected only by the verified private
        // parent receipt. An arbitrary incoming ResourceRequest cannot issue it.
        let capabilities = BTreeSet::from([
            Capability::ProcessIsolation,
            Capability::GraphScriptWorkspaceV15,
        ]);
        let admission = runmat_vm::SelectedScriptWorkerAdmission::for_selected_durable_host(
            runtime,
            admitted,
            &capabilities,
            &self.assignment,
            self.job,
        )?;
        let admission = match attachments {
            Some(attachments) => admission.with_attachments(runtime, admitted, attachments)?,
            None => admission,
        };
        match console {
            Some(console) => admission
                .with_console(runtime, admitted, console)
                .map_err(Box::new),
            None => Ok(admission),
        }
    }

    pub(crate) fn validate_request(
        &self,
        request: &GraphExecutionRequest,
        attachments: Option<&crate::supervisor::ExplicitGraphTaskHooks>,
    ) -> NativeExecutionResult<()> {
        if digest(request)? != self.assigned_graph_digest
            || script_attachment_digest(attachments)? != self.attachment_digest
        {
            return Err(NativeExecutionError::Protocol(
                "Script receipt differs from its complete staged graph or attachments".into(),
            ));
        }
        Ok(())
    }
}

fn script_attachment_digest(
    attachments: Option<&crate::supervisor::ExplicitGraphTaskHooks>,
) -> NativeExecutionResult<Option<Digest>> {
    attachments
        .map(|attachment| attachment.capture_identity())
        .transpose()
        .map_err(NativeExecutionError::Protocol)
}

fn digest(request: &GraphExecutionRequest) -> NativeExecutionResult<Digest> {
    crate::metadata_identity::json_digest(
        b"runmat-assigned-script-receipt-v15\0",
        request,
        runmat_execution::resource::MAX_GRAPH_PROGRAM_WIRE_BYTES,
    )
}
