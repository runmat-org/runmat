//! MATLAB batch jobs use the same selected auth/admission/artifact pipeline as
//! `runmat run --cluster`, retaining the exact callable's graph result authority.
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use runmat_execution::{ExecutionHandleState, ProgramRevision};
use runmat_execution_artifact::{
    GraphExecutionRequest, GraphResponseAuthority, LogicalObject, ProgramExecutionOutputs,
};
use runmat_execution_runner_native::{RemoteJobSubmission, RemoteJobTransport};
use runmat_runtime::context::RuntimeContext;
use runmat_runtime::execution::{
    admit_execution_supervisor_with, AdmittedExecutionSupervisor, ExecutionServiceError,
    RemoteJobCluster,
};
use runmat_server_client::execution::public_error;

use super::submit::{PreparedRemoteExecution, RemoteSubmissionOptions, SelectedRemoteSubmission};
#[cfg(test)]
mod tests;

struct Selection {
    profile: String,
    authority: SelectedRemoteSubmission,
    trust: runmat_server_client::execution::RemoteEndpointTrust,
}
struct SubmittedRun {
    selection: Rc<Selection>,
    response: GraphResponseAuthority,
    terminal: RefCell<Option<ProgramExecutionOutputs>>,
}

#[derive(Default)]
pub(crate) struct CliRemoteJobs {
    policies: RefCell<HashMap<ProgramRevision, LogicalObject>>,
    selections: RefCell<HashMap<String, Rc<Selection>>>,
    runs: RefCell<HashMap<String, Rc<SubmittedRun>>>,
}

fn failure(error: impl std::fmt::Display) -> ExecutionServiceError {
    ExecutionServiceError::Infrastructure(format!("remote batch: {error}"))
}

impl CliRemoteJobs {
    async fn client_for_run(
        &self,
        owner: &SubmittedRun,
        run: &str,
    ) -> Result<runmat_server_client::execution::ExecutionClient, ExecutionServiceError> {
        let (client, saved) = super::attach::saved_client(run).await.map_err(failure)?;
        if saved.server_url.trim_end_matches('/')
            != owner.selection.authority.server_url.trim_end_matches('/')
            || saved.project_id != owner.selection.authority.project_id.to_string()
        {
            return Err(failure(
                "saved run encryption authority differs from its issuing selection",
            ));
        }
        Ok(client)
    }
    async fn retain_outputs(
        &self,
        owner: &SubmittedRun,
        run: &str,
        runtime: &RuntimeContext,
    ) -> Result<(), ExecutionServiceError> {
        if owner.terminal.borrow().is_some() {
            return Ok(());
        }
        let saved = super::secret::load(run).map_err(failure)?;
        if saved.server_url.trim_end_matches('/')
            != owner.selection.authority.server_url.trim_end_matches('/')
            || saved.project_id != owner.selection.authority.project_id.to_string()
        {
            return Err(failure(
                "saved run encryption authority differs from its issuing selection",
            ));
        }
        let cancellation = runtime.cancellation();
        let silence = super::silence::Silence::new(super::silence::CtrlC::Cancels, false);
        let outputs = tokio::select! {
            biased;
            _ = cancellation.cancelled() => return Err(ExecutionServiceError::Cancelled),
            output = super::attach::await_outputs(run, silence) => match output {
                Ok(output) => output,
                Err(error) => {
                    let client = self.client_for_run(owner, run).await?;
                    let current = client.api().get_run(owner.selection.authority.project_id.as_str(), run).await.map_err(public_error).map_err(failure)?.into_inner();
                    if current.state == "cancelled" { return Err(ExecutionServiceError::Cancelled); }
                    return Err(failure(error));
                }
            },
        };
        owner
            .response
            .validate_response(&outputs.response)
            .map_err(failure)?;
        *owner.terminal.borrow_mut() = Some(outputs);
        Ok(())
    }
    fn run(&self, id: &str) -> Result<Rc<SubmittedRun>, ExecutionServiceError> {
        self.runs
            .try_borrow()
            .map_err(failure)?
            .get(id)
            .cloned()
            .ok_or(ExecutionServiceError::UnknownHandle)
    }
}

impl RemoteJobTransport for CliRemoteJobs {
    fn install_project_policy(
        &self,
        revision: ProgramRevision,
        canonical: Arc<[u8]>,
    ) -> Result<(), ExecutionServiceError> {
        let object: LogicalObject = serde_json::from_slice(&canonical).map_err(failure)?;
        let policy: runmat_config::runtime::ClusterRuntimePolicy =
            runmat_execution_artifact::decode_typed_project_runtime_policy(&object)
                .map_err(failure)?;
        policy.validate().map_err(failure)?;
        let mut policies = self.policies.try_borrow_mut().map_err(failure)?;
        if let Some(previous) = policies.get(&revision) {
            if previous != &object {
                return Err(failure("a selected project revision cannot be rebound to different cluster policy bytes; open a new session for the new policy"));
            }
        } else {
            policies.insert(revision, object);
        }
        Ok(())
    }

    fn resolve_cluster<'a>(
        &'a self,
        profile: &'a str,
        runtime: &'a RuntimeContext,
    ) -> Result<
        AdmittedExecutionSupervisor<'a, RemoteJobCluster, ExecutionServiceError>,
        ExecutionServiceError,
    > {
        if profile.is_empty() || profile.len() > 256 || profile.chars().any(char::is_control) {
            return Err(failure(
                "cluster name is empty, malformed or exceeds its bound",
            ));
        }
        // Resolve trust before the network request; malformed pins never weaken
        // the ordinary CLI admission contract to Server-only trust.
        let trust = crate::cli::resolve_endpoint_trust(None).map_err(failure)?;
        admit_execution_supervisor_with(runtime, move || async move {
            let authority = super::submit::select_remote_submission(None, profile)
                .await
                .map_err(failure)?;
            let token = uuid::Uuid::new_v4().to_string();
            let selection = Rc::new(Selection {
                profile: profile.to_string(),
                authority,
                trust,
            });
            self.selections
                .try_borrow_mut()
                .map_err(failure)?
                .insert(token.clone(), selection);
            Ok(RemoteJobCluster {
                token,
                profile: profile.to_string(),
            })
        })
    }

    fn submit<'a>(
        &'a self,
        cluster: &'a str,
        request: GraphExecutionRequest,
        runtime: &'a RuntimeContext,
    ) -> Result<
        AdmittedExecutionSupervisor<'a, RemoteJobSubmission, ExecutionServiceError>,
        ExecutionServiceError,
    > {
        let selection = self
            .selections
            .try_borrow()
            .map_err(failure)?
            .get(cluster)
            .cloned()
            .ok_or(ExecutionServiceError::UnknownHandle)?;
        let policy_object = self.policies.try_borrow().map_err(failure)?.get(&request.recipe.program_revision).cloned()
            .ok_or_else(|| failure("the selected callable has no captured project-only cluster policy; run it from an explicitly installed frozen project"))?;
        let policy = runmat_core::cluster_settings::decode_project_policy_object(
            &policy_object,
            &request.recipe.program_revision,
        )
        .map_err(failure)?;
        let request = runmat_core::cluster_settings::prepare_graph_for_cluster(request, &policy)
            .map_err(failure)?;
        if !request.recipe.accelerators.is_empty() {
            return Err(failure("this remote batch adapter currently supports CPU-only selected graphs; accelerator placement remains unsupported"));
        }
        let admitted = request.into_validated().map_err(failure)?;
        let response = admitted.response_authority().map_err(failure)?;
        let request = admitted.request();
        let prepared = prepare(request, policy_object).map_err(failure)?;
        let options = RemoteSubmissionOptions {
            console: request
                .invocation_controls
                .as_ref()
                .and_then(|controls| controls.console),
            project: None,
            cluster: selection.profile.clone(),
            queue: "default".into(),
            trust_identity: selection.trust.clone(),
            idempotency_key: None,
            workers: 0,
            worker_cpu_millicores: super::submit::DEFAULT_WORKER_CPU_MILLICORES,
            cluster_time: None,
            accelerator: None,
            on_run_created: None,
            output_intent: super::secret::SavedOutputIntent::Generic,
        };
        admit_execution_supervisor_with(runtime, move || async move {
            let committed =
                super::submit::submit_prepared_selected(prepared, options, &selection.authority)
                    .await
                    .map_err(failure)?;
            let state = state(&committed.state)?;
            let run_id = committed.id;
            let mut runs = self.runs.try_borrow_mut().map_err(failure)?;
            if runs.contains_key(&run_id) {
                return Err(failure(
                    "remote submission reused an already-owned run identity",
                ));
            }
            runs.insert(
                run_id.clone(),
                Rc::new(SubmittedRun {
                    selection,
                    response,
                    terminal: RefCell::new(None),
                }),
            );
            Ok(RemoteJobSubmission { run_id, state })
        })
    }

    fn inspect<'a>(
        &'a self,
        run: &'a str,
        runtime: &'a RuntimeContext,
    ) -> Result<
        AdmittedExecutionSupervisor<'a, ExecutionHandleState, ExecutionServiceError>,
        ExecutionServiceError,
    > {
        let owner = self.run(run)?;
        admit_execution_supervisor_with(runtime, move || async move {
            let client = self.client_for_run(&owner, run).await?;
            let observed = client
                .api()
                .get_run(owner.selection.authority.project_id.as_str(), run)
                .await
                .map_err(public_error)
                .map_err(failure)?
                .into_inner();
            let state = state(&observed.state)?;
            if state == ExecutionHandleState::Failed && observed.result_artifact_id.is_some() {
                self.retain_outputs(&owner, run, runtime).await?;
                if matches!(
                    owner
                        .terminal
                        .borrow()
                        .as_ref()
                        .map(|outputs| &outputs.response),
                    Some(
                        runmat_execution_artifact::ProgramExecutionResponse::RuntimeFailure { .. }
                    )
                ) {
                    return Ok(ExecutionHandleState::Finished);
                }
            }
            Ok(state)
        })
    }

    fn outputs<'a>(
        &'a self,
        run: &'a str,
        runtime: &'a RuntimeContext,
    ) -> Result<
        AdmittedExecutionSupervisor<'a, ProgramExecutionOutputs, ExecutionServiceError>,
        ExecutionServiceError,
    > {
        let owner = self.run(run)?;
        admit_execution_supervisor_with(runtime, move || async move {
            let client = self.client_for_run(&owner, run).await?;
            let observed = client
                .api()
                .get_run(owner.selection.authority.project_id.as_str(), run)
                .await
                .map_err(public_error)
                .map_err(failure)?
                .into_inner();
            if observed.state == "cancelled" {
                return Err(ExecutionServiceError::Cancelled);
            }
            self.retain_outputs(&owner, run, runtime).await?;
            let output = owner
                .terminal
                .borrow_mut()
                .take()
                .ok_or_else(|| failure("remote result publication has another owner"))?;
            Ok(output)
        })
    }

    fn cancel<'a>(
        &'a self,
        run: &'a str,
        runtime: &'a RuntimeContext,
    ) -> Result<AdmittedExecutionSupervisor<'a, (), ExecutionServiceError>, ExecutionServiceError>
    {
        let owner = self.run(run)?;
        admit_execution_supervisor_with(runtime, move || async move {
            let client = self.client_for_run(&owner, run).await?;
            client
                .api()
                .cancel_run(owner.selection.authority.project_id.as_str(), run)
                .await
                .map_err(public_error)
                .map_err(failure)?;
            Ok(())
        })
    }
}

fn state(value: &str) -> Result<ExecutionHandleState, ExecutionServiceError> {
    use runmat_execution::state::RunState;
    let state: RunState =
        serde_json::from_value(serde_json::Value::String(value.into())).map_err(failure)?;
    Ok(match state {
        RunState::PendingAdmission | RunState::Queued | RunState::StartingDriver => {
            ExecutionHandleState::Queued
        }
        RunState::Running | RunState::Cancelling => ExecutionHandleState::Running,
        RunState::Succeeded => ExecutionHandleState::Finished,
        RunState::Failed | RunState::Indeterminate => ExecutionHandleState::Failed,
        RunState::Cancelled => ExecutionHandleState::Cancelled,
    })
}

fn prepare(
    request: &GraphExecutionRequest,
    policy: LogicalObject,
) -> anyhow::Result<PreparedRemoteExecution> {
    use runmat_execution_artifact::archive::{read_bundle, write_bundle, ArchiveLimits};
    use runmat_execution_artifact::{
        BuildResourceDeclaration, ExecutionBundle, ProgramExecutionInputs,
        PROGRAM_EXECUTION_REQUEST_SCHEMA_VERSION,
    };
    let bundle = match request
        .selected_bundle_archives
        .first()
        .and_then(Option::as_ref)
    {
        Some(bytes) => read_bundle(bytes.as_slice(), ArchiveLimits::default())?,
        None => ExecutionBundle::from_selected_executable_unit(
            &request.artifact.executable_bytes,
            vec![],
            vec![],
            BuildResourceDeclaration {
                cpu_millicores: 1000,
                memory_bytes: 1024 * 1024 * 1024,
                scratch_bytes: 1024 * 1024 * 1024,
            },
        )?,
    };
    let bundle = match bundle.project_runtime_policy_object()? {
        Some(existing) if existing == &policy => bundle,
        Some(_) => {
            anyhow::bail!("selected bundle cluster policy differs from the frozen project policy")
        }
        None => bundle.with_project_runtime_policy_object(policy)?,
    };
    let mut bundle_archive = Vec::new();
    write_bundle(&bundle, &mut bundle_archive, ArchiveLimits::default())?;
    Ok(PreparedRemoteExecution {
        revision: request.recipe.program_revision.clone(),
        bundle_archive,
        descriptor: serde_json::to_vec(request)?,
        inputs: ProgramExecutionInputs {
            schema_version: PROGRAM_EXECUTION_REQUEST_SCHEMA_VERSION,
            context: runmat_execution::ProgramInvocationContext::Direct,
            arguments: vec![],
            objects: vec![],
        },
        objects: vec![],
    })
}
