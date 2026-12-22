use std::sync::Arc;

use runmat_execution::JobId;
use runmat_process_host::environment::EnvironmentPolicy;
use runmat_process_host::{is_process_alive, ChildLifetime, HiddenMode, HostCommand, StdioPolicy};
use tokio::sync::Mutex;

use super::auth::acquire_supervisor_lock;
use super::driver_files::write_driver_marker;
use super::filesystem::{secure_directory, unix_millis};
use super::model::{BatchSubmission, GraphBatchSubmission, LocalJobRecord, LocalJobState};
use super::protocol::{SupervisorCommand, SupervisorResponse};
use super::store::JobStore;
use crate::{NativeExecutionError, NativeExecutionResult};

pub(super) const STARTING_RECOVERY_GRACE_MILLIS: u64 = 10_000;

use super::LocalSupervisorConfig;

/// A scheduler launcher is an explicit host configuration, never a file
/// named in an imported profile. It receives the RunMat executable and
/// driver argument separately and must wait for the scheduled command.
/// Both nodes need the same paths and shared storage with file locking.
pub(super) fn scheduler_launcher(
    scheduler: runmat_execution::BatchScheduler,
) -> NativeExecutionResult<std::path::PathBuf> {
    let key = match scheduler {
        runmat_execution::BatchScheduler::Slurm => "RUNMAT_SLURM_LAUNCHER",
        runmat_execution::BatchScheduler::Generic => "RUNMAT_GENERIC_LAUNCHER",
    };
    std::env::var_os(key)
        .map(std::path::PathBuf::from)
        .filter(|path| path.is_absolute() && path.is_file())
        .ok_or_else(|| {
            NativeExecutionError::Configuration(format!(
                "set {key} to an absolute path to a synchronous scheduler launcher"
            ))
        })
}

fn route_driver(
    command: &mut HostCommand,
    scheduler: runmat_execution::BatchScheduler,
) -> NativeExecutionResult<()> {
    let launcher = scheduler_launcher(scheduler)?;
    let executable = command
        .executable
        .to_str()
        .filter(|_| command.executable.is_absolute())
        .ok_or_else(|| {
            NativeExecutionError::Configuration(
                "scheduled workers require an absolute UTF-8 executable path".into(),
            )
        })?;
    command.arguments.insert(0, executable.to_owned());
    command.executable = launcher;
    // Never forward the interactive environment or its cloud credentials.
    command.environment_policy = EnvironmentPolicy::Clear;
    command.environment.remove("RUNMAT_ORG_ID");
    for key in ["HOME", "PATH", "LANG", "LD_LIBRARY_PATH", "USER"] {
        if let Ok(value) = std::env::var(key) {
            command.environment.insert(key.into(), value);
        }
    }
    command
        .environment
        .insert("RUNMAT_RUNTIME__TELEMETRY__ENABLED".into(), "false".into());
    Ok(())
}

pub struct LocalSupervisor {
    // This guard outlives all service-owned reconciliation and connection futures.
    _authority: runmat_filesystem::ExclusiveFileLock,
    script_admission: Option<super::config::SelectedScriptHostAdmission>,
    #[cfg(target_os = "linux")]
    pub(super) shared_root_issuer:
        std::sync::OnceLock<Arc<super::shared_root_profile::LinuxSharedRootIssuer>>,
    pub(super) config: LocalSupervisorConfig,
    pub(super) store: Mutex<JobStore>,
    pub(super) scheduler: Mutex<super::scheduler::DurableScheduler>,
    pub(super) preparation: super::preparation::Preparation,
}

impl LocalSupervisor {
    pub(super) async fn prepare_request(
        &self,
        store: &JobStore,
        id: JobId,
    ) -> NativeExecutionResult<super::store::RequestSnapshotGuard> {
        let snapshot = if let Some(snapshot) = store.prepared_request(id) {
            snapshot
        } else {
            let path = store.job_dir(id);
            let previous = store.cached_graph_request(id);
            self.preparation
                .run(move || JobStore::read_request_snapshot(path, id, previous))
                .await?
        };
        Ok(store.install_request(snapshot))
    }

    async fn list_records(&self, store: &JobStore) -> NativeExecutionResult<Vec<LocalJobRecord>> {
        let mut records = Vec::new();
        for id in store.job_ids()? {
            let _request = self.prepare_request(store, id).await?;
            records.push(store.recover_record(id)?);
        }
        records.sort_by_key(|record| (record.submitted_unix_millis, record.handle.id));
        Ok(records)
    }
    pub fn open(config: LocalSupervisorConfig) -> NativeExecutionResult<Arc<Self>> {
        config.validate()?;
        let script_admission = if config
            .execution
            .worker_capabilities
            .contains(&runmat_execution::resource::Capability::GraphScriptWorkspaceV15)
        {
            Some(super::config::SelectedScriptHostAdmission::issue(&config)?)
        } else {
            None
        };
        secure_directory(&config.paths.root)?;
        let authority = acquire_supervisor_lock(&config.paths)?;
        let store = JobStore::open(config.paths.clone())?;
        let scheduler = super::scheduler::DurableScheduler::open(&config, &authority)?;
        Ok(Arc::new(Self {
            _authority: authority,
            script_admission,
            #[cfg(target_os = "linux")]
            shared_root_issuer: std::sync::OnceLock::new(),
            config,
            store: Mutex::new(store),
            scheduler: Mutex::new(scheduler),
            preparation: super::preparation::Preparation::new(),
        }))
    }

    pub fn object_store(&self) -> NativeExecutionResult<crate::FilesystemObjectStore> {
        crate::FilesystemObjectStore::open(
            self.config.paths.root.join("objects"),
            self.config.execution.max_object_bytes,
        )
        .map_err(|error| NativeExecutionError::Protocol(error.to_string()))
    }

    pub async fn submit(
        &self,
        submission: BatchSubmission,
    ) -> NativeExecutionResult<(LocalJobRecord, bool)> {
        self.submit_with_organization(
            submission,
            runmat_runtime::analysis::fea_run_admission::current_local_fea_organization_hint(),
        )
        .await
    }

    async fn submit_with_organization(
        &self,
        submission: BatchSubmission,
        organization: runmat_runtime::analysis::fea_run_admission::FeaLocalOrganization,
    ) -> NativeExecutionResult<(LocalJobRecord, bool)> {
        let mut store = self.store.lock().await;
        let (record, created) = store.create_script(submission, unix_millis(), organization)?;
        if !created {
            return Ok((record, true));
        }
        let record = self.launch(&mut store, record).await?;
        Ok((record, false))
    }

    pub async fn submit_graph(
        &self,
        submission: GraphBatchSubmission,
    ) -> NativeExecutionResult<(LocalJobRecord, bool)> {
        self.submit_graph_with_organization(
            submission,
            runmat_runtime::analysis::fea_run_admission::current_local_fea_organization_hint(),
        )
        .await
    }

    async fn submit_graph_with_organization(
        &self,
        submission: GraphBatchSubmission,
        organization: runmat_runtime::analysis::fea_run_admission::FeaLocalOrganization,
    ) -> NativeExecutionResult<(LocalJobRecord, bool)> {
        self.submit_graph_selected(submission, organization, false, None)
            .await
    }

    /// Admit Script only under this supervisor's actual selected profile.
    pub(super) async fn submit_selected_script_graph(
        &self,
        submission: GraphBatchSubmission,
        organization: runmat_runtime::analysis::fea_run_admission::FeaLocalOrganization,
    ) -> NativeExecutionResult<(LocalJobRecord, bool)> {
        self.check_script_profile()?;
        self.submit_graph_selected(submission, organization, true, None)
            .await
    }

    fn check_script_profile(&self) -> NativeExecutionResult<()> {
        self.script_admission
            .as_ref()
            .ok_or_else(|| {
                NativeExecutionError::Configuration(
                    "supervisor has no selected Script host admission".into(),
                )
            })?
            .check(&self.config)
    }

    pub(super) async fn submit_graph_selected(
        &self,
        submission: GraphBatchSubmission,
        organization: runmat_runtime::analysis::fea_run_admission::FeaLocalOrganization,
        script: bool,
        graph_shared_roots: Option<super::RetainedGraphSharedRoots>,
    ) -> NativeExecutionResult<(LocalJobRecord, bool)> {
        let selected_host = script.then(|| self.config.execution.clone());
        let artifacts =
            crate::local_store::ArtifactStore::new(self.config.paths.root.join("artifacts"))?;
        let root = artifacts.root().to_owned();
        // This closure holds only submitted values, a staging path and the bulk
        // permit. It cannot publish a durable request or retain server authority.
        let (prepared, artifact) = self
            .preparation
            .run(move || {
                let validated = match selected_host {
                    Some(host) => submission.into_selected_script_validated(&host)?,
                    None => submission.into_validated()?,
                };
                let artifact = if let Some(task) = &validated.submission.task {
                    let request = &validated.submission.request;
                    let admitted = request
                        .validate_and_admit_bundles()
                        .map_err(|error| NativeExecutionError::Protocol(error.to_string()))?;
                    let attached_task_hooks = validated.submission.attached_task_hooks.as_ref();
                    let attached_bytes = attached_task_hooks
                        .map(super::ExplicitGraphTaskHooks::validate)
                        .transpose()
                        .map_err(NativeExecutionError::Protocol)?
                        .unwrap_or_default();
                    crate::graph_submission::materialization_with_attachments(
                        &admitted,
                        task,
                        attached_bytes,
                    )?;
                    let store = crate::local_store::ArtifactStore::from_existing_root(root)?;
                    let artifact = store.prepare_streamed_graph(
                        &crate::protocol::BorrowedStoredGraph {
                            request,
                            attached_task_hooks,
                            #[cfg(target_os = "linux")]
                            shared_root_transfer: None,
                        },
                        runmat_execution::resource::MAX_GRAPH_PROGRAM_WIRE_BYTES,
                    )?;
                    crate::graph_submission::validate_floor_with_attachments(
                        request,
                        task,
                        artifact.length(),
                        attached_bytes,
                    )?;
                    Some(artifact)
                } else {
                    None
                };
                Ok((
                    match graph_shared_roots {
                        Some(roots) => JobStore::prepare_graph_record_with_shared_roots(
                            validated,
                            organization,
                            Some(roots),
                        )?,
                        None => JobStore::prepare_graph_record(validated, organization)?,
                    },
                    artifact,
                ))
            })
            .await?;
        if let Some(artifact) = artifact {
            // Publication remains owned by this future. Collision verification
            // reopens only read-only artifacts and carries no durable owner.
            let publication = artifacts.publish_streamed_graph(artifact)?;
            if publication.requires_read() {
                self.preparation.run(move || publication.verify()).await?;
            } else {
                publication.verify()?;
            }
        }
        let mut store = self.store.lock().await;
        let existing = if let Some(key) = prepared.idempotency_digest() {
            self.list_records(&store)
                .await?
                .into_iter()
                .find(|record| record.idempotency_key_digest == Some(key))
        } else {
            None
        };
        if let Some(task) = &prepared.submission().task {
            let mut scheduler = self.scheduler.lock().await;
            scheduler.validate_context(task)?;
            // Preserve the complete original scheduler submission, not merely
            // the request's derived callable or a replacement resource grant.
            let task = task.clone();
            let (record, created, _request_snapshot) =
                store.create_prepared_graph(prepared, existing, unix_millis())?;
            if !created {
                return Ok((record, true));
            }
            let mut actions = scheduler.tick()?;
            actions.extend(scheduler.admit(record.handle.id, &task)?);
            self.dispatch_program_actions(&mut store, &mut scheduler, actions)
                .await?;
            return Ok((store.record(record.handle.id)?, false));
        }
        let (record, created, _request_snapshot) =
            store.create_prepared_graph(prepared, existing, unix_millis())?;
        if !created {
            return Ok((record, true));
        }
        let record = self.launch(&mut store, record).await?;
        Ok((record, false))
    }

    pub async fn list(&self) -> NativeExecutionResult<Vec<LocalJobRecord>> {
        self.reconcile_active().await?;
        let store = self.store.lock().await;
        self.list_records(&store).await
    }

    pub async fn show(&self, job_id: JobId) -> NativeExecutionResult<LocalJobRecord> {
        self.reconcile_active().await?;
        let store = self.store.lock().await;
        let _request = self.prepare_request(&store, job_id).await?;
        store.recover_record(job_id)
    }

    pub async fn attach(
        &self,
        job_id: JobId,
        stdout_offset: u64,
        stderr_offset: u64,
    ) -> NativeExecutionResult<super::model::JobAttachment> {
        self.reconcile_active().await?;
        let store = self.store.lock().await;
        let _request = self.prepare_request(&store, job_id).await?;
        let mut attachment = store.attachment(job_id, stdout_offset, stderr_offset)?;
        self.attach_program(&store, &mut attachment).await?;
        Ok(attachment)
    }

    pub async fn observe_job_state(
        &self,
        handle: &runmat_execution::JobHandle,
        state: runmat_runtime::execution::HistoricalJobState,
    ) -> NativeExecutionResult<(bool, bool)> {
        self.reconcile_active().await?;
        let store = self.store.lock().await;
        let _request = self.prepare_request(&store, handle.id).await?;
        let record = store.recover_record(handle.id)?;
        if record.handle != *handle {
            return Err(NativeExecutionError::Protocol(
                "historical state handle differs from its original job".into(),
            ));
        }
        let scheduler = self.scheduler.lock().await;
        Ok((
            scheduler.reached_state(handle.id, state)?,
            record.state.is_terminal(),
        ))
    }

    pub async fn reconcile(&self) -> NativeExecutionResult<()> {
        self.reconcile_jobs(true).await
    }

    pub(super) async fn reconcile_active(&self) -> NativeExecutionResult<()> {
        self.reconcile_jobs(false).await
    }

    async fn reconcile_jobs(&self, startup: bool) -> NativeExecutionResult<()> {
        let mut store = self.store.lock().await;
        let now = unix_millis();
        let ids = store.job_ids()?;
        {
            let mut scheduler = self.scheduler.lock().await;
            let actions = scheduler.tick_if_active()?;
            self.dispatch_program_actions(&mut store, &mut scheduler, actions)
                .await?;
        }
        for id in ids {
            if !startup {
                if let Some(terminal) = store.terminal_lifecycle_candidate(id) {
                    // Only a settled scheduler history can elide work here.
                    // Show/list/attach and collection still authenticate the
                    // persisted request before exposing or removing anything.
                    if self
                        .scheduler
                        .lock()
                        .await
                        .matches_settled_record(&terminal)?
                    {
                        continue;
                    }
                }
            }
            let _request = self.prepare_request(&store, id).await?;
            let mut record = store.recover_record(id)?;
            if store.retained_submission(record.handle.id)?.is_some() {
                self.reconcile_program(&mut store, &mut record).await?;
                continue;
            }
            if record.state.is_terminal() {
                continue;
            }
            if let Some(completion) = store.completion(record.handle.id)? {
                record.state = if record.state == LocalJobState::Cancelling {
                    LocalJobState::Cancelled
                } else if completion.success {
                    LocalJobState::Succeeded
                } else {
                    LocalJobState::Failed
                };
                record.driver_process_id = None;
                record.exit_code = completion.exit_code;
                record.message = completion.message;
                record.updated_unix_millis = now;
                store.write_record(&mut record)?;
                continue;
            }
            match record.state {
                LocalJobState::Queued => {
                    let _ = self.launch(&mut store, record).await?;
                }
                LocalJobState::Starting => {
                    if let Some(marker) = store.driver_marker(record.handle.id, None)? {
                        if is_process_alive(marker.process_id) {
                            record.state = LocalJobState::Running;
                            record.driver_process_id = Some(marker.process_id);
                            record.updated_unix_millis = now;
                            store.write_record(&mut record)?;
                        } else {
                            mark_indeterminate(
                                &store,
                                &mut record,
                                now,
                                "driver exited during supervisor handoff",
                            )?;
                        }
                    } else if now.saturating_sub(record.updated_unix_millis)
                        >= STARTING_RECOVERY_GRACE_MILLIS
                    {
                        mark_indeterminate(
                            &store,
                            &mut record,
                            now,
                            "supervisor restarted during driver launch",
                        )?;
                    }
                }
                LocalJobState::Running | LocalJobState::Cancelling => {
                    let process_id = record.driver_process_id.expect("validated running record");
                    if !is_process_alive(process_id) {
                        if record.state == LocalJobState::Cancelling {
                            record.state = LocalJobState::Cancelled;
                            record.message = Some("driver stopped after cancellation".into());
                            record.driver_process_id = None;
                            record.updated_unix_millis = now;
                            store.write_record(&mut record)?;
                        } else {
                            mark_indeterminate(
                                &store,
                                &mut record,
                                now,
                                "driver exited without a committed completion",
                            )?;
                        }
                    }
                }
                LocalJobState::Succeeded
                | LocalJobState::Failed
                | LocalJobState::Cancelled
                | LocalJobState::Indeterminate => {}
            }
        }
        for id in store.expired_candidates(now)? {
            let _request = self.prepare_request(&store, id).await?;
            let record = store.recover_record(id)?;
            let scheduler = self.scheduler.lock().await;
            store.gc_record(&record, now, |job| {
                scheduler.job_has_provider(&store, job).map(|owned| !owned)
            })?;
        }
        Ok(())
    }

    pub(super) async fn launch(
        &self,
        store: &mut JobStore,
        mut record: LocalJobRecord,
    ) -> NativeExecutionResult<LocalJobRecord> {
        record.state = LocalJobState::Starting;
        record.driver_process_id = None;
        record.updated_unix_millis = unix_millis();
        store.write_record(&mut record)?;

        let job_dir = store.job_dir(record.handle.id);
        let mut command = HostCommand::new(&self.config.execution.executable);
        command.arguments = vec![HiddenMode::ExecutionDriver.marker().into()];
        command.environment_policy = EnvironmentPolicy::InheritExcept(vec![
            "RUNMAT_ORG_ID".into(),
            super::program_store::ATTEMPT_ID_ENV.into(),
        ]);
        if let Some(org) =
            crate::config::local_organization_environment(record.local_fea_organization)
        {
            command.environment.insert("RUNMAT_ORG_ID".into(), org);
        }
        command.environment.insert(
            "RUNMAT_EXECUTION_JOB_DIR".into(),
            job_dir.to_string_lossy().into_owned(),
        );
        command.environment.insert(
            crate::NATIVE_OBJECT_STORE_ROOT_ENV.into(),
            self.config
                .paths
                .root
                .join("objects")
                .to_string_lossy()
                .into_owned(),
        );
        let assignment = store.program_assignment(record.handle.id)?;
        if let Some(assignment) = &assignment {
            command.environment.insert(
                super::program_store::ATTEMPT_ID_ENV.into(),
                assignment.request.id.to_string(),
            );
        }
        command.lifetime = ChildLifetime::Detached;
        command.stdio = StdioPolicy::Files {
            stdout: store.stdout_path(record.handle.id),
            stderr: store.stderr_path(record.handle.id),
        };
        command.max_stderr_bytes = self.config.execution.max_stderr_bytes;
        let launched = async {
            let scheduler = assignment
                .as_ref()
                .and_then(|a| a.request.task.controls.scheduler);
            if let Some(kind) = scheduler {
                route_driver(&mut command, kind)?;
            }
            #[cfg(target_os = "linux")]
            if record.workload_kind == super::LocalJobWorkloadKind::Graph {
                let original = store.validated_request(record.handle.id)?;
                if let Some(retained) = &original.graph_shared_roots {
                    if scheduler.is_some() {
                        return Err(NativeExecutionError::Configuration(
                            "local directory descriptors cannot be transferred through a scheduler"
                                .into(),
                        ));
                    }
                    let attempt = assignment.as_ref().ok_or_else(|| {
                        NativeExecutionError::Protocol(
                            "shared directories lack the original Graph assignment".into(),
                        )
                    })?;
                    let issuer = self.shared_root_issuer.get().ok_or_else(|| {
                        NativeExecutionError::Configuration(
                            "original shared directory profile is no longer live".into(),
                        )
                    })?;
                    let super::store::PersistedWorkload::Graph { submission } = &original.workload
                    else {
                        return Err(NativeExecutionError::Protocol(
                            "shared directories lack the retained Graph request".into(),
                        ));
                    };
                    let offer = issuer.offer(
                        retained,
                        record.handle.id,
                        crate::driver::process::graph::native_graph_assignment(&attempt.request),
                        submission.request_digest()?,
                        attempt.request.task.deadline_unix_millis,
                    )?;
                    return match super::driver_shared_roots::launch(command, attempt, offer).await?
                    {
                        super::driver_shared_roots::DetachedSharedLaunch::Committed(pid) => {
                            Ok(Ok(pid))
                        }
                        super::driver_shared_roots::DetachedSharedLaunch::ReleaseUnconfirmed(
                            message,
                        ) => Ok(Err(message)),
                    };
                }
            }
            let child = command.spawn().await?;
            let pid = child.id().ok_or_else(|| {
                NativeExecutionError::Protocol("batch driver did not expose a process id".into())
            })?;
            Ok::<_, NativeExecutionError>(Ok(pid))
        }
        .await;
        let process_id = match launched {
            Ok(Ok(process_id)) => process_id,
            Ok(Err(message)) => {
                // A release frame may have reached the exact driver. Leave
                // the attempt Starting so ordinary lease/marker reconciliation
                // can recover it; never apply a second descriptor delivery.
                record.message = Some(message);
                store.write_record(&mut record)?;
                return Ok(record);
            }
            Err(error) => {
                record.state = LocalJobState::Failed;
                record.updated_unix_millis = unix_millis();
                record.message = Some(format!("failed to launch local batch driver: {error}"));
                store.write_record(&mut record)?;
                return Ok(record);
            }
        };
        if assignment.is_none() {
            // Program markers are published only by the original leased provider.
            // A parent PID observation cannot establish physical attempt ownership.
            write_driver_marker(&job_dir, process_id, None)?;
        }
        // The spawn PID is display metadata. Retained reconciliation uses the
        // provider lease and exact per-attempt marker for authority.
        record.state = LocalJobState::Running;
        record.driver_process_id = Some(process_id);
        record.updated_unix_millis = unix_millis();
        store.write_record(&mut record)?;
        Ok(record)
    }

    pub(super) async fn command(
        &self,
        command: SupervisorCommand,
        organization: runmat_runtime::analysis::fea_run_admission::FeaLocalOrganization,
    ) -> NativeExecutionResult<SupervisorResponse> {
        Ok(match command {
            SupervisorCommand::Ping => SupervisorResponse::Pong {
                config_identity: self.config.identity()?,
            },
            SupervisorCommand::ExecutionContext { idempotency_key } => {
                SupervisorResponse::ExecutionContext {
                    context: self.execution_context(idempotency_key.as_deref()).await?,
                }
            }
            SupervisorCommand::Submit { submission } => {
                let (record, duplicate) = self
                    .submit_with_organization(*submission, organization)
                    .await?;
                SupervisorResponse::Submitted { record, duplicate }
            }
            SupervisorCommand::SubmitProgram { submission } => {
                let (record, duplicate) = self
                    .submit_program_with_organization(*submission, organization)
                    .await?;
                SupervisorResponse::Submitted { record, duplicate }
            }
            SupervisorCommand::SubmitGraph { submission } => {
                let (record, duplicate) = if submission.is_script_workspace() {
                    self.submit_selected_script_graph(*submission, organization)
                        .await?
                } else {
                    self.submit_graph_with_organization(*submission, organization)
                        .await?
                };
                SupervisorResponse::Submitted { record, duplicate }
            }
            SupervisorCommand::List => SupervisorResponse::Jobs {
                records: self.list().await?,
            },
            SupervisorCommand::Show { job_id } => SupervisorResponse::Job {
                record: self.show(job_id).await?,
            },
            SupervisorCommand::ObserveJobState { handle, state } => {
                let (reached, terminal) = self.observe_job_state(&handle, state).await?;
                SupervisorResponse::JobStateObservation {
                    handle,
                    state,
                    reached,
                    terminal,
                }
            }
            SupervisorCommand::Attach {
                job_id,
                stdout_offset,
                stderr_offset,
            } => SupervisorResponse::Attachment {
                attachment: Box::new(self.attach(job_id, stdout_offset, stderr_offset).await?),
            },
            SupervisorCommand::Cancel { job_id } => SupervisorResponse::Cancelled {
                record: self.cancel(job_id).await?,
            },
            SupervisorCommand::ConsolePage {
                handle,
                attempt_id,
                cursor,
                budget,
            } => SupervisorResponse::ConsolePage {
                attempt_id,
                page: self
                    .console_page(handle, attempt_id, cursor, budget)
                    .await?
                    .map(Box::new),
            },
            SupervisorCommand::RawOutputPage {
                handle,
                attempt_id,
                cursor,
            } => SupervisorResponse::RawOutputPage {
                attempt_id,
                page: self
                    .raw_output_page(handle, attempt_id, cursor)
                    .await?
                    .map(Box::new),
            },
            SupervisorCommand::RawOutputAttempt { handle, ordinal } => {
                SupervisorResponse::RawOutputAttempt {
                    lookup: self.raw_output_attempt(handle, ordinal).await?,
                }
            }
            SupervisorCommand::CancelHandle { handle, reason } => SupervisorResponse::Cancelled {
                record: self.cancel_handle(handle, reason).await?,
            },
        })
    }
}

fn mark_indeterminate(
    store: &JobStore,
    record: &mut LocalJobRecord,
    now: u64,
    message: &str,
) -> NativeExecutionResult<()> {
    record.state = LocalJobState::Indeterminate;
    record.driver_process_id = None;
    record.updated_unix_millis = now;
    record.message = Some(message.into());
    store.write_record(record)
}
