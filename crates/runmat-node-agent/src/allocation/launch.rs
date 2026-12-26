use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use runmat_execution::security::END_NOTICE_FILE;
use runmat_execution_transport_native::control::DriverBootstrapCredential;
use runmat_execution_transport_native::control::NodeAllocation;
use runmat_execution_transport_native::control::{
    RelayTicketFolder, WorkerBootstrapCredential, RELAY_TICKET_DIRECTORY,
};
use runmat_process_host::{
    clock::observe_monotonic,
    environment::{EnvironmentAllowlist, EnvironmentPolicy},
    machine_processor_count, ChildLifetime, ChildProcess, HiddenMode, HostCommand,
    ProcessSpawnEvidence, ResourceLimits, StdioPolicy,
};

use crate::{AgentError, AgentResult};

#[path = "launch/authority.rs"]
mod authority;
#[path = "launch/descendants.rs"]
mod descendants;
#[path = "launch/earlier.rs"]
mod earlier;
#[path = "launch/memory.rs"]
mod memory;
use authority::ProcessLaunchAuthority;
pub use authority::{AllocationLaunchContext, DriverClockScope, WorkerRetirementScope};
use descendants::{Descendants, ProcessTable};
pub use earlier::{
    active_runs, end_earlier_runs, forget_earlier_runs, EarlierRun, EarlierRuns, SystemProcesses,
};
use memory::RunMemory;

#[derive(Default)]
pub struct AllocationProcesses {
    children: BTreeMap<String, ManagedProcess>,
    table: ProcessTable,
    records: Option<earlier::Records>,
    ended_drivers: Vec<EndedDriver>,
}

/// A driver whose end the node agent has to report, because the driver could not.
pub struct EndedDriver {
    pub driver: DriverBootstrapCredential,
    pub reason: String,
    /// The node agent ended it, so its run does not continue from a checkpoint.
    pub after_start: bool,
}

struct ManagedProcess {
    allocation: NodeAllocation,
    child: ChildProcess,
    process_id: u32,
    run_id: String,
    fencing_token: u64,
    expires_at_millis: i64,
    maximum_memory_bytes: u64,
    over_request: bool,
    maximum_wall_millis: u64,
    started_at_millis: i64,
    stderr: PathBuf,
    descendants: Descendants,
    /// The tree was stopped so that it could be ended; the leader may be gone since.
    stopped: bool,
    /// Not all processes ended at the last attempt; the next one waits until then.
    retry_at: Option<Instant>,
    /// A driver writes this file once its run has finished and only the result is on its way.
    finished_file: Option<PathBuf>,
    worker_retirement: Option<WorkerRetirementScope>,
    driver_clock: Option<DriverClockScope>,
    driver: Option<DriverBootstrapCredential>,
    /// The owned tree has retired, but its durable retirement record has not
    /// yet been committed by the service.
    retirement_prepared: bool,
}

struct WorkerJournalLaunch {
    process_launch_nonce: [u8; 16],
    clock_domain_nonce: [u8; 16],
    directory: PathBuf,
}

impl AllocationProcesses {
    /// Write down each run in `state_directory`, for `end_earlier_runs`.
    pub fn recorded_in(state_directory: &std::path::Path) -> Self {
        Self {
            records: Some(earlier::Records::new(state_directory)),
            ..Self::default()
        }
    }

    pub async fn launch_worker(
        &mut self,
        context: AllocationLaunchContext<'_>,
        bootstrap: &WorkerBootstrapCredential,
        host: &runmat_execution::host::ExecutionHostInventory,
        spawn_evidence: &ProcessSpawnEvidence,
    ) -> AgentResult<u32> {
        use base64::Engine as _;
        let AllocationLaunchContext {
            runmat_executable,
            allocation,
            sandbox,
            server_url,
            clock_domain_nonce,
        } = context;

        if self.children.contains_key(&allocation.id) {
            return Err(AgentError::AllocationRejected(
                "allocation already has a worker".to_string(),
            ));
        }
        let mut command = HostCommand::new(runmat_executable);
        let process_launch_nonce = loop {
            let nonce: [u8; 16] = rand::random();
            if nonce.iter().any(|value| *value != 0) {
                break nonce;
            }
        };
        let journal_directory = sandbox.root.join("attempt-journal");
        std::fs::create_dir(&journal_directory)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&journal_directory, std::fs::Permissions::from_mode(0o700))?;
        }
        // A new folder for each start, so no request or ticket of an earlier one counts.
        let relay_tickets = RelayTicketFolder::create(&sandbox.root)?;
        command.environment_policy =
            EnvironmentPolicy::Allow(EnvironmentAllowlist::platform_runtime());
        command.arguments = vec![HiddenMode::ExecutionWorker.marker().to_string()];
        command.environment.insert(
            "RUNMAT_EXECUTION_WORKER_REMOTE".to_string(),
            "1".to_string(),
        );
        if !allocation.resources.accelerators.is_empty() {
            command.environment.insert(
                "RUNMAT_EXECUTION_ACCELERATOR_REQUIRED".to_string(),
                "1".to_string(),
            );
        }
        if bootstrap.ready_v1 {
            command.environment.insert(
                "RUNMAT_EXECUTION_WORKER_READY_V1".to_string(),
                "1".to_string(),
            );
        }
        for (name, value) in [
            ("RUNMAT_EXECUTION_SERVER_URL", server_url.to_string()),
            ("RUNMAT_EXECUTION_RUN_ID", bootstrap.run_id.clone()),
            ("RUNMAT_EXECUTION_ORG_ID", bootstrap.org_id.clone()),
            ("RUNMAT_EXECUTION_PROJECT_ID", bootstrap.project_id.clone()),
            (
                "RUNMAT_EXECUTION_ALLOCATION_ID",
                bootstrap.allocation_lease_id.clone(),
            ),
            (
                "RUNMAT_EXECUTION_ALLOCATION_FENCING_TOKEN",
                bootstrap.allocation_fencing_token.to_string(),
            ),
            (
                "RUNMAT_EXECUTION_DRIVER_FENCING_TOKEN",
                bootstrap.driver_fencing_token.to_string(),
            ),
            (
                "RUNMAT_EXECUTION_ENDPOINT_FINGERPRINT",
                bootstrap.endpoint_fingerprint.clone(),
            ),
            (
                "RUNMAT_EXECUTION_RUN_KEY_ENVELOPE",
                base64::engine::general_purpose::URL_SAFE_NO_PAD
                    .encode(&bootstrap.run_key_envelope),
            ),
            (
                "RUNMAT_EXECUTION_WORKER_RELAY_PATH",
                bootstrap.relay_path.clone(),
            ),
            (
                "RUNMAT_EXECUTION_WORKER_RELAY_PROTOCOL",
                bootstrap.relay_protocol.clone(),
            ),
            (
                "RUNMAT_EXECUTION_WORKER_RELAY_TICKET",
                bootstrap.relay_ticket.clone(),
            ),
            (
                "RUNMAT_EXECUTION_WORKER_RESOURCES",
                serde_json::to_string(
                    &runmat_execution_transport_native::control::AllocatedResources {
                        request: allocation.resources.clone(),
                        accelerator_devices: allocation.accelerator_devices.clone(),
                        host: host.clone(),
                    },
                )?,
            ),
            (
                IDENTITY_FILE,
                sandbox
                    .root
                    .join("endpoint-identity.json")
                    .to_string_lossy()
                    .into_owned(),
            ),
            (
                "RUNMAT_EXECUTION_NODE_BUNDLE_CACHE",
                sandbox
                    .root
                    .parent()
                    .ok_or_else(|| {
                        AgentError::AllocationRejected(
                            "allocation sandbox has no node cache parent".into(),
                        )
                    })?
                    .join("bundle-cache")
                    .to_string_lossy()
                    .into_owned(),
            ),
            (
                "RUNMAT_EXECUTION_ATTEMPT_JOURNAL_DIRECTORY",
                journal_directory.to_string_lossy().into_owned(),
            ),
            (
                RELAY_TICKET_DIRECTORY,
                relay_tickets.path().to_string_lossy().into_owned(),
            ),
            (
                WORKER_NONCE,
                base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(process_launch_nonce),
            ),
            (
                "RUNMAT_EXECUTION_CLOCK_DOMAIN_NONCE",
                base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(clock_domain_nonce),
            ),
        ] {
            command.environment.insert(name.to_string(), value);
        }
        command.working_directory = Some(sandbox.root.clone());
        command.lifetime = ChildLifetime::Owned;
        command.stdio = StdioPolicy::Files {
            stdout: sandbox.stdout.clone(),
            stderr: sandbox.stderr.clone(),
        };
        command.resource_limits = allocation_limits(allocation);
        let result = self
            .spawn(
                allocation,
                command,
                sandbox.stderr.clone(),
                ProcessLaunchAuthority::Worker {
                    bootstrap,
                    spawn_evidence,
                    journal: WorkerJournalLaunch {
                        process_launch_nonce,
                        clock_domain_nonce,
                        directory: journal_directory.clone(),
                    },
                },
            )
            .await;
        if result.is_err() && !spawn_evidence.is_unverified() {
            // Only synchronous proof that no child was created permits
            // discarding its empty pre-dispatch journal directory.
            let _ = std::fs::remove_dir(&journal_directory);
        }
        if result.is_err() {
            relay_tickets.clear();
        }
        result
    }

    pub async fn launch_driver(
        &mut self,
        context: AllocationLaunchContext<'_>,
        bootstrap: &DriverBootstrapCredential,
        node_identity_fingerprint: &str,
        spawn_evidence: &ProcessSpawnEvidence,
    ) -> AgentResult<u32> {
        use base64::Engine as _;
        let AllocationLaunchContext {
            runmat_executable,
            allocation,
            sandbox,
            server_url,
            clock_domain_nonce,
        } = context;
        // The server gives out the start data once all files of the run are there.
        let now = chrono::Utc::now().timestamp_millis();
        let first_start = match &self.records {
            Some(records) => records.first_start(&allocation.id, now)?,
            None => now,
        };
        if self.children.contains_key(&allocation.id) {
            return Err(AgentError::AllocationRejected(
                "allocation already has a driver".to_string(),
            ));
        }
        let mut command = HostCommand::new(runmat_executable);
        let process_launch_nonce: [u8; 16] = loop {
            let nonce: [u8; 16] = rand::random();
            if nonce.iter().any(|value| *value != 0) {
                break nonce;
            }
        };
        let request_directory = sandbox.root.join("clock-requests");
        let receipt_directory = sandbox.root.join("clock-receipts");
        std::fs::create_dir(&request_directory)?;
        std::fs::create_dir(&receipt_directory)?;
        let signal_directory = sandbox.root.join("node-signals");
        std::fs::create_dir(&signal_directory)?;
        command.environment_policy =
            EnvironmentPolicy::Allow(EnvironmentAllowlist::platform_runtime());
        // This exact private mode remains the sole process argument. Lease
        // authority crosses in a sanitized environment; the Server cannot
        // choose an executable or arbitrary argument vector.
        command.arguments = vec![HiddenMode::ExecutionDriver.marker().to_string()];
        command.environment.insert(
            "RUNMAT_EXECUTION_ALLOCATION_ID".to_string(),
            allocation.id.clone(),
        );
        command.environment.insert(
            "RUNMAT_EXECUTION_SERVER_URL".to_string(),
            server_url.to_string(),
        );
        command.environment.insert(
            "RUNMAT_EXECUTION_RUN_ID".to_string(),
            bootstrap.run_id.clone(),
        );
        command.environment.insert(
            "RUNMAT_EXECUTION_ORG_ID".to_string(),
            bootstrap.org_id.clone(),
        );
        command.environment.insert(
            "RUNMAT_EXECUTION_PROJECT_ID".to_string(),
            bootstrap.project_id.clone(),
        );
        command.environment.insert(
            "RUNMAT_EXECUTION_DRIVER_LEASE_ID".to_string(),
            bootstrap.driver_lease_id.clone(),
        );
        command.environment.insert(
            "RUNMAT_EXECUTION_DRIVER_FENCING_TOKEN".to_string(),
            bootstrap.fencing_token.to_string(),
        );
        command.environment.insert(
            "RUNMAT_EXECUTION_DRIVER_CREDENTIAL".to_string(),
            bootstrap.credential.clone(),
        );
        for (name, value) in [
            (
                "RUNMAT_EXECUTION_DRIVER_ALLOCATION_FENCE",
                allocation.fencing_token.to_string(),
            ),
            (
                DRIVER_NONCE,
                base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(process_launch_nonce),
            ),
            (
                "RUNMAT_EXECUTION_CLOCK_DOMAIN_NONCE",
                base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(clock_domain_nonce),
            ),
            (
                "RUNMAT_EXECUTION_PARENT_NODE_FINGERPRINT",
                node_identity_fingerprint.to_string(),
            ),
            (
                "RUNMAT_EXECUTION_CLOCK_REQUEST_DIRECTORY",
                request_directory.to_string_lossy().into_owned(),
            ),
            (
                "RUNMAT_EXECUTION_CLOCK_RECEIPT_DIRECTORY",
                receipt_directory.to_string_lossy().into_owned(),
            ),
            (
                "RUNMAT_EXECUTION_NODE_SIGNAL_DIRECTORY",
                signal_directory.to_string_lossy().into_owned(),
            ),
            (
                "RUNMAT_EXECUTION_RUN_END_UNIX_MILLIS",
                run_end_millis(
                    first_start,
                    allocation.resources.maximum_wall_millis,
                    allocation.expires_at_millis,
                )
                .to_string(),
            ),
        ] {
            command.environment.insert(name.to_string(), value);
        }
        if bootstrap.ready_v1 {
            command.environment.insert(
                "RUNMAT_EXECUTION_SERVER_READY_V1".to_string(),
                "1".to_string(),
            );
        }
        command.environment.insert(
            IDENTITY_FILE.to_string(),
            sandbox
                .root
                .join("endpoint-identity.json")
                .to_string_lossy()
                .into_owned(),
        );
        command.working_directory = Some(sandbox.root.clone());
        command.lifetime = ChildLifetime::Owned;
        command.stdio = StdioPolicy::Files {
            stdout: sandbox.stdout.clone(),
            stderr: sandbox.stderr.clone(),
        };
        command.resource_limits = allocation_limits(allocation);
        // The name is new for each launch, so a file of an earlier attempt does not count.
        let finished_file = sandbox.root.join(format!(
            "finished-{}",
            base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(process_launch_nonce)
        ));
        command.environment.insert(
            "RUNMAT_EXECUTION_RUN_FINISHED_FILE".to_string(),
            finished_file.to_string_lossy().into_owned(),
        );
        let clock = DriverClockScope {
            run_id: bootstrap.run_id.clone(),
            allocation_lease_id: allocation.id.clone(),
            allocation_fence: allocation.fencing_token,
            process_launch_nonce,
            clock_domain_nonce,
            request_directory,
            receipt_directory,
            signal_directory,
        };
        self.spawn(
            allocation,
            command,
            sandbox.stderr.clone(),
            ProcessLaunchAuthority::Driver {
                bootstrap,
                spawn_evidence,
                first_start,
                clock,
                finished_file,
            },
        )
        .await
    }

    async fn spawn(
        &mut self,
        allocation: &NodeAllocation,
        command: HostCommand,
        stderr: PathBuf,
        authority: ProcessLaunchAuthority<'_>,
    ) -> AgentResult<u32> {
        let (ProcessLaunchAuthority::Worker { spawn_evidence, .. }
        | ProcessLaunchAuthority::Driver { spawn_evidence, .. }) = &authority;
        let child = command.spawn_observed(spawn_evidence).await?;
        let process_id = child.id().ok_or_else(|| {
            let process_kind = match &authority {
                ProcessLaunchAuthority::Worker { .. } => "worker",
                ProcessLaunchAuthority::Driver { .. } => "driver",
            };
            AgentError::AllocationRejected(format!("{process_kind} process has no id"))
        })?;
        let encoded = |nonce: [u8; 16]| {
            use base64::Engine as _;
            base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(nonce)
        };
        let descendants = match &authority {
            ProcessLaunchAuthority::Worker { journal, .. } => {
                Descendants::new(WORKER_NONCE, &encoded(journal.process_launch_nonce))
            }
            ProcessLaunchAuthority::Driver { clock, .. } => {
                Descendants::new(DRIVER_NONCE, &encoded(clock.process_launch_nonce))
            }
        };
        if let Some(records) = &self.records {
            let run = EarlierRun {
                allocation_id: allocation.id.clone(),
                driver: matches!(authority, ProcessLaunchAuthority::Driver { .. }),
            };
            records.write(&mut self.table, run, process_id, descendants.marker())?;
        }
        let started_at_millis = match &authority {
            ProcessLaunchAuthority::Driver { first_start, .. } => *first_start,
            ProcessLaunchAuthority::Worker { .. } => chrono::Utc::now().timestamp_millis(),
        };
        let (worker_retirement, driver_clock, finished_file, driver) = match authority {
            ProcessLaunchAuthority::Worker {
                bootstrap, journal, ..
            } => (
                Some(WorkerRetirementScope {
                    run_id: bootstrap.run_id.clone(),
                    allocation_lease_id: bootstrap.allocation_lease_id.clone(),
                    allocation_fencing_token: bootstrap.allocation_fencing_token,
                    driver_fencing_token: bootstrap.driver_fencing_token,
                    process_id,
                    process_launch_nonce: journal.process_launch_nonce,
                    clock_domain_nonce: journal.clock_domain_nonce,
                    journal_directory: journal.directory,
                    retired_monotonic: None,
                    retired_at_unix_millis: 0,
                }),
                None,
                None,
                None,
            ),
            ProcessLaunchAuthority::Driver {
                bootstrap,
                clock,
                finished_file,
                ..
            } => (
                None,
                Some(clock),
                Some(finished_file),
                Some(bootstrap.clone()),
            ),
        };
        self.children.insert(
            allocation.id.clone(),
            ManagedProcess {
                allocation: allocation.clone(),
                child,
                process_id,
                run_id: allocation.run_id.clone(),
                fencing_token: allocation.fencing_token,
                expires_at_millis: allocation.expires_at_millis,
                maximum_memory_bytes: allocation.resources.memory_bytes,
                over_request: false,
                maximum_wall_millis: allocation.resources.maximum_wall_millis,
                started_at_millis,
                stderr,
                descendants,
                stopped: false,
                retry_at: None,
                finished_file,
                worker_retirement,
                driver_clock,
                driver,
                retirement_prepared: false,
            },
        );
        Ok(process_id)
    }

    pub async fn terminate(
        &mut self,
        allocation_id: &str,
        prepare: &mut impl FnMut(&str, Option<&WorkerRetirementScope>) -> AgentResult<()>,
    ) -> AgentResult<Option<WorkerRetirementScope>> {
        let Some(process) = self.children.get_mut(allocation_id) else {
            return Ok(None);
        };
        if process.retirement_prepared {
            return Ok(process.worker_retirement.clone());
        }
        // Publish the original process/clock ownership before the first
        // destructive process-tree action. A restart can then retain the
        // exact domain fail-closed without inventing a new clock reading.
        prepare(allocation_id, process.worker_retirement.as_ref())?;
        // Keep the owner and its charge on every failure. A release is not a
        // retirement certificate until the owned process tree has retired.
        if !process.stopped {
            process
                .descendants
                .stop(&mut self.table, process.process_id);
            process.stopped = true;
        }
        process.descendants.kill(&mut self.table);
        process.child.terminate_tree().await?;
        process.descendants.end(&mut self.table).await?;
        if let Some(scope) = &mut process.worker_retirement {
            scope.retired_monotonic = Some(observe_monotonic()?);
            scope.retired_at_unix_millis = chrono::Utc::now()
                .timestamp_millis()
                .try_into()
                .unwrap_or(1);
        }
        process.retirement_prepared = true;
        Ok(process.worker_retirement.clone())
    }

    /// End several runs. One that does not end keeps its owner and its place on the node, is
    /// tried again later, and does not affect the others.
    async fn terminate_each(
        &mut self,
        allocation_ids: Vec<String>,
        prepare: &mut impl FnMut(&str, Option<&WorkerRetirementScope>) -> AgentResult<()>,
    ) -> AgentResult<Vec<(String, Option<WorkerRetirementScope>)>> {
        let mut retired = Vec::new();
        for allocation_id in allocation_ids {
            match self.terminate(&allocation_id, prepare).await {
                Ok(scope) => retired.push((allocation_id, scope)),
                Err(error @ AgentError::OwnState(..)) => return Err(error),
                Err(error) => {
                    eprintln!(
                        "allocation {allocation_id}: its processes have not ended yet, the next attempt follows in {} s: {error}",
                        RETRY_PAUSE.as_secs()
                    );
                    if let Some(process) = self.children.get_mut(&allocation_id) {
                        process.retry_at = Some(Instant::now() + RETRY_PAUSE);
                    }
                }
            }
        }
        Ok(retired)
    }

    pub async fn terminate_all(
        &mut self,
        prepare: &mut impl FnMut(&str, Option<&WorkerRetirementScope>) -> AgentResult<()>,
    ) -> AgentResult<Vec<(String, Option<WorkerRetirementScope>)>> {
        let ids = self.children.keys().cloned().collect::<Vec<_>>();
        let mut retired = Vec::new();
        let mut failure = None;
        for id in ids {
            // One run that does not end must not keep the others alive.
            match self.terminate(&id, prepare).await {
                Ok(scope) => retired.push((id, scope)),
                Err(error) => failure = failure.or(Some(error)),
            }
        }
        failure.map_or(Ok(retired), Err)
    }

    pub async fn reap_finished(
        &mut self,
        prepare: &mut impl FnMut(&str, Option<&WorkerRetirementScope>) -> AgentResult<()>,
    ) -> AgentResult<Vec<(String, Option<WorkerRetirementScope>)>> {
        let mut completed = Vec::new();
        for (allocation_id, process) in &mut self.children {
            if process.retirement_prepared {
                completed.push(allocation_id.clone());
                continue;
            }
            // Observe without reaping the leader: wait_and_retire_tree still
            // owns the process group and certifies descendants.
            match process.child.try_wait_unreaped() {
                Ok(Some(exit)) => {
                    if exit.reached_processor_time() {
                        process.report(allocation_id, PROCESSOR_TIME_REACHED);
                    } else if !exit.success {
                        let how = exit
                            .code
                            .map(|code| format!("exit code {code}"))
                            .or(exit.signal.map(|signal| format!("signal {signal}")))
                            .unwrap_or_else(|| "no exit code".into());
                        let output = process.stderr.display();
                        process.log(
                            allocation_id,
                            &format!("its process failed ({how}); its output is in {output}"),
                        );
                    }
                    if let Some(driver) = process.driver.take().filter(|_| !exit.success) {
                        self.ended_drivers.push(EndedDriver {
                            driver,
                            reason: DRIVER_START_FAILED.into(),
                            after_start: false,
                        });
                    }
                    completed.push(allocation_id.clone());
                }
                Ok(None) => {}
                Err(error) => {
                    eprintln!("allocation {allocation_id}: its process cannot be observed: {error}")
                }
            }
        }
        let mut retired = Vec::new();
        for allocation_id in completed {
            let process = self
                .children
                .get_mut(&allocation_id)
                .expect("observed owner");
            if process.retirement_prepared {
                retired.push((allocation_id, process.worker_retirement.clone()));
                continue;
            }
            prepare(&allocation_id, process.worker_retirement.as_ref())?;
            process.descendants.kill(&mut self.table);
            if process.child.wait_and_retire_tree().await.is_err()
                || process.descendants.end(&mut self.table).await.is_err()
            {
                // Keep the owner and its allocation for a later retirement
                // attempt; a leader exit alone cannot certify descendants.
                continue;
            }
            if let Some(value) = &mut process.worker_retirement {
                value.retired_monotonic = Some(observe_monotonic()?);
                value.retired_at_unix_millis = chrono::Utc::now()
                    .timestamp_millis()
                    .try_into()
                    .unwrap_or(1);
            }
            process.retirement_prepared = true;
            retired.push((allocation_id, process.worker_retirement.clone()));
        }
        Ok(retired)
    }

    pub async fn fence_stale(
        &mut self,
        leases: &[NodeAllocation],
        now_millis: i64,
        prepare: &mut impl FnMut(&str, Option<&WorkerRetirementScope>) -> AgentResult<()>,
    ) -> AgentResult<Vec<(String, Option<WorkerRetirementScope>)>> {
        let stale = self
            .children
            .iter()
            .filter(|(_, process)| process.may_be_ended_now())
            .filter_map(|(allocation_id, process)| {
                let authorized = leases.iter().any(|lease| {
                    lease.id == *allocation_id
                        && lease.fencing_token == process.fencing_token
                        && lease.expires_at_millis == process.expires_at_millis
                        && lease.expires_at_millis > now_millis
                        && matches!(lease.state.as_str(), "offered" | "active")
                });
                (!authorized).then(|| allocation_id.clone())
            })
            .collect::<Vec<_>>();
        self.terminate_each(stale, prepare).await
    }

    pub async fn enforce_local_limits(
        &mut self,
        now_millis: i64,
        prepare: &mut impl FnMut(&str, Option<&WorkerRetirementScope>) -> AgentResult<()>,
    ) -> AgentResult<Vec<(String, Option<WorkerRetirementScope>)>> {
        if self.children.is_empty() {
            return Ok(Vec::new());
        }
        let own = self.children.values().flat_map(|process| {
            std::iter::once(sysinfo::Pid::from_u32(process.process_id))
                .chain(process.descendants.members())
        });
        self.table.refresh_for(own);
        let mut exceeded = Vec::new();
        for process in self.children.values_mut() {
            if !process.retirement_prepared && !process.stopped {
                process
                    .descendants
                    .observe(&self.table, Some(process.process_id));
            }
        }
        let short_of_memory = self.run_to_end_for_memory();
        for (allocation_id, process) in &mut self.children {
            if process.retirement_prepared || !process.may_be_ended_now() {
                continue;
            }
            if process.stopped {
                // An earlier attempt to end this run did not reach all its processes.
                exceeded.push(allocation_id.clone());
                continue;
            }
            let time_over = now_millis >= process.clock_end_millis();
            let finished = time_over && process.has_finished();
            let reason = if finished && now_millis >= process.upload_end_millis() {
                "the run had finished, but its result was not stored before its allocation ended"
                    .to_owned()
            } else if time_over && !finished {
                // A program that computes keeps the driver from reporting this itself.
                self.ended_drivers
                    .extend(process.driver.take().map(|driver| EndedDriver {
                        driver,
                        reason: CLUSTER_TIME_OVER.into(),
                        after_start: true,
                    }));
                format!(
                    "the run reached the end of its cluster time of {} s",
                    process.maximum_wall_millis.div_ceil(1_000)
                )
            } else if let Some((_, memory)) = short_of_memory
                .as_ref()
                .filter(|(ended, _)| ended == allocation_id)
            {
                self.ended_drivers
                    .extend(process.driver.take().map(|driver| EndedDriver {
                        driver,
                        reason: memory.reason_code(),
                        after_start: true,
                    }));
                if process.worker_retirement.is_some() {
                    process
                        .tell_worker(&format!(
                            "A worker of the run {memory} Make the job smaller, for example with a coarser mesh, or use a machine with more memory."
                        ))
                        .await;
                }
                format!("The run {memory}")
            } else if process.descendants.process_count() > maximum_run_processes() {
                format!(
                    "run {} was ended: it had {} processes at once, and one run may have {} on this machine; threads do not count",
                    process.run_id,
                    process.descendants.process_count(),
                    maximum_run_processes()
                )
            } else {
                continue;
            };
            process.report(allocation_id, &reason);
            exceeded.push(allocation_id.clone());
        }
        self.terminate_each(exceeded, prepare).await
    }

    /// The run that has to end so that the others get the memory they requested.
    fn run_to_end_for_memory(&mut self) -> Option<(String, RunMemory)> {
        let (total, available) = self.table.machine_memory_bytes();
        let table = &self.table;
        let (ids, runs): (Vec<_>, Vec<_>) = self
            .children
            .iter_mut()
            .filter(|(_, process)| !process.retirement_prepared && !process.stopped)
            .map(|(allocation_id, process)| (allocation_id, process.memory(table)))
            .unzip();
        let ended =
            memory::run_to_end(&runs, memory::available(available), memory::reserve(total))?;
        Some((ids[ended].clone(), runs[ended]))
    }

    pub fn commit_retired(&mut self, allocation_ids: &[String]) -> AgentResult<()> {
        for allocation_id in allocation_ids {
            let process = self.children.get(allocation_id).ok_or_else(|| {
                AgentError::AllocationRejected(
                    "durable retirement lost its live process owner".into(),
                )
            })?;
            if !process.retirement_prepared {
                return Err(AgentError::AllocationRejected(
                    "process owner was removed before tree retirement".into(),
                ));
            }
        }
        for allocation_id in allocation_ids {
            self.children.remove(allocation_id);
            if let Some(records) = &self.records {
                records.remove(allocation_id)?;
            }
        }
        Ok(())
    }

    /// Forget the first start of each allocation that the server does not list any more.
    pub fn forget_starts(&self, leases: &[NodeAllocation]) -> AgentResult<()> {
        let kept = |id: &str| self.contains(id) || leases.iter().any(|lease| lease.id == id);
        match &self.records {
            Some(records) => records.forget_starts(kept),
            None => Ok(()),
        }
    }

    /// End a driver that did not follow the cancellation of its run or lost its authority.
    pub async fn end_driver(
        &mut self,
        allocation_id: &str,
        fencing_token: u64,
        reason: &str,
        prepare: &mut impl FnMut(&str, Option<&WorkerRetirementScope>) -> AgentResult<()>,
    ) -> AgentResult<bool> {
        let Some(process) = self
            .children
            .get_mut(allocation_id)
            .filter(|process| process.fencing_token == fencing_token)
        else {
            return Ok(false);
        };
        process.log(allocation_id, reason);
        self.terminate(allocation_id, prepare).await?;
        let driver = self
            .children
            .get_mut(allocation_id)
            .and_then(|process| process.driver.take());
        self.ended_drivers.extend(driver.map(|driver| EndedDriver {
            driver,
            reason: DRIVER_UNRESPONSIVE.into(),
            after_start: true,
        }));
        Ok(true)
    }

    /// The drivers that ended since the last call without being able to report it.
    pub fn take_ended_drivers(&mut self) -> Vec<EndedDriver> {
        std::mem::take(&mut self.ended_drivers)
    }

    /// The allocations whose processes this node agent still has, whether the server lists them
    /// or not.
    pub fn allocations(&self) -> impl Iterator<Item = &NodeAllocation> {
        self.children.values().map(|process| &process.allocation)
    }

    pub fn active_count(&self) -> usize {
        self.children.len()
    }

    pub fn driver_clock_scopes(&self) -> Vec<DriverClockScope> {
        self.children
            .values()
            .filter_map(|process| process.driver_clock.clone())
            .collect()
    }

    pub fn contains(&self, allocation_id: &str) -> bool {
        self.children.contains_key(allocation_id)
    }
}

const CLUSTER_TIME_OVER: &str = "cluster-time-over";
/// The reason of a run whose driver ended before the run started.
const DRIVER_START_FAILED: &str = "driver-start-failed";
const DRIVER_UNRESPONSIVE: &str = "driver-unresponsive";
/// How long a worker may take to pass on why it is ended.
const END_NOTICE_GRACE: std::time::Duration = std::time::Duration::from_secs(1);

const PROCESSOR_TIME_REACHED: &str = "the system ended this process because it used up its processor time, which is more than all cores of this machine provide until the end of the cluster time; the clock of the node agent should have ended it before";

/// Every run gets the path of this file, which is in its sandbox.
const IDENTITY_FILE: &str = "RUNMAT_EXECUTION_ENDPOINT_IDENTITY_FILE";
const WORKER_NONCE: &str = "RUNMAT_EXECUTION_PROCESS_LAUNCH_NONCE";
const DRIVER_NONCE: &str = "RUNMAT_EXECUTION_DRIVER_PROCESS_NONCE";

/// How long the node agent waits before it tries again to end a run whose processes are still
/// there, for example because one of them waits for a disk that does not answer.
const RETRY_PAUSE: Duration = Duration::from_secs(10);

/// The time a driver needs at most to tell the server that its cluster time is over.
const REPORT_MILLIS: i64 = 10_000;

fn report_millis(available_millis: i64) -> i64 {
    (available_millis / 4).clamp(0, REPORT_MILLIS)
}

/// When a driver ends its run by itself: after the chosen time, or shortly before its lease
/// expires if that comes first, because the server accepts no report after that.
fn run_end_millis(started_at: i64, maximum_wall_millis: u64, lease_expires_at: i64) -> i64 {
    let chosen = started_at.saturating_add_unsigned(maximum_wall_millis);
    let lease = lease_expires_at.saturating_sub(started_at);
    chosen.min(lease_expires_at.saturating_sub(report_millis(lease)))
}

impl ManagedProcess {
    /// When the node agent ends the process: a worker after the chosen time, a driver a little
    /// later, because it then reports the end of the run itself.
    fn clock_end_millis(&self) -> i64 {
        let wall = i64::try_from(self.maximum_wall_millis).unwrap_or(i64::MAX);
        let report = if self.driver_clock.is_some() {
            report_millis(wall)
        } else {
            0
        };
        self.started_at_millis
            .saturating_add(wall)
            .saturating_add(report)
    }

    fn may_be_ended_now(&self) -> bool {
        self.retry_at.is_none_or(|at| Instant::now() >= at)
    }

    /// Whether the driver has said that its run finished. The program of the user can write that
    /// file too. This is acceptable only because `upload_end_millis` stays the hard limit.
    fn has_finished(&self) -> bool {
        self.finished_file
            .as_ref()
            .is_some_and(|file| file.exists())
    }

    /// When a run that finished in time must have stored its result: at the end of its
    /// allocation, which nothing on this node can move. An allocation that ends with the chosen
    /// time leaves no more than the clock.
    fn upload_end_millis(&self) -> i64 {
        self.expires_at_millis.max(self.clock_end_millis())
    }

    /// The memory all processes of the run use together.
    fn memory(&mut self, table: &ProcessTable) -> RunMemory {
        let processes = std::iter::once(self.process_id)
            .chain(self.descendants.members().map(sysinfo::Pid::as_u32))
            .collect::<Vec<_>>();
        let resident = |process: &u32| table.memory_bytes(*process).unwrap_or(0);
        let mut memory = RunMemory {
            requested: self.maximum_memory_bytes,
            used: processes.iter().map(resident).sum(),
        };
        if memory.used > memory.requested {
            // The simple sum counts shared pages once for each process.
            memory.used = processes
                .iter()
                .map(|process| {
                    memory::proportional_bytes(*process).unwrap_or_else(|| resident(process))
                })
                .sum();
        }
        let over_request = memory.used > memory.requested;
        if over_request || self.over_request {
            for process in processes {
                memory::prefer_to_end(process, over_request);
            }
        }
        self.over_request = over_request;
        memory
    }

    /// Leave the worker the reason why it is about to be ended. It passes it on to the driver as
    /// the result of its tasks and ends; one that does not is ended all the same.
    async fn tell_worker(&mut self, reason: &str) {
        let Some(scope) = &self.worker_retirement else {
            return;
        };
        let notice = scope.journal_directory.with_file_name(END_NOTICE_FILE);
        // The worker must not read half of it.
        let unfinished = notice.with_extension("unfinished");
        let written = std::fs::write(&unfinished, reason)
            .and_then(|()| std::fs::rename(&unfinished, &notice));
        if written.is_err() {
            return;
        }
        let told = std::time::Instant::now();
        while told.elapsed() < END_NOTICE_GRACE
            && matches!(self.child.try_wait_unreaped(), Ok(None))
        {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    }

    fn log(&self, allocation_id: &str, reason: &str) {
        eprintln!("allocation {allocation_id}: {reason}");
    }

    /// Say why the process ended, in its own log and in that of the node agent.
    fn report(&self, allocation_id: &str, reason: &str) {
        use std::io::Write as _;
        self.log(allocation_id, reason);
        let log = std::fs::OpenOptions::new().append(true).open(&self.stderr);
        if let Err(error) = log.and_then(|mut log| writeln!(log, "{reason}")) {
            eprintln!("allocation {allocation_id}: its log could not be written: {error}");
        }
    }
}

fn allocation_limits(allocation: &NodeAllocation) -> ResourceLimits {
    ResourceLimits {
        // Windows limits the memory that each process has committed. A Unix system can only
        // limit the address space, of which a program reserves many times what it uses, so the
        // node agent counts the memory in use instead.
        memory_bytes: cfg!(windows).then_some(allocation.resources.memory_bytes),
        cpu_seconds: Some(processor_seconds(
            allocation.resources.maximum_wall_millis,
            machine_processor_count(),
        )),
        // Ends the process if the node agent is gone. A new agent does not take over a process
        // of an earlier one, and the process then goes on until its allocation is over. This reaches
        // only the driver or worker process itself. Programs it started, such as Python, stay
        // unless they stop when their parent is gone; a system service that runs the node agent
        // ends them with it by default.
        elapsed_seconds: Some(alarm_seconds(
            allocation.expires_at_millis,
            chrono::Utc::now().timestamp_millis(),
        )),
        // Windows counts the processes of the run, as the node agent does elsewhere. The limit
        // of a Unix system counts all threads of the user, also those of other runs and
        // programs, so the one the administrator chose stays as it is.
        process_count: cfg!(windows).then(maximum_run_processes),
    }
}

/// The processes one run may have at once on this machine, a guard against a program that
/// starts processes without end. Threads do not count: a solver starts several for each core.
///
/// A run has at most one worker process for each core. Each of them may hold a Python, a MEX
/// and a native library host and run a shell command, which leaves some room for others.
pub fn maximum_run_processes() -> u64 {
    machine_processor_count()
        .saturating_mul(8)
        .saturating_add(64)
}

/// How much later than the clock the processor time may run out. The clock ends a run at its
/// next tick, and that tick can be late while the agent waits for the server.
const CLOCK_ROOM_SECONDS: u64 = 120;

/// The elapsed time after which the clock must have ended a process.
fn clock_guard_seconds(maximum_wall_millis: u64) -> u64 {
    maximum_wall_millis
        .div_ceil(1_000)
        .saturating_add(CLOCK_ROOM_SECONDS)
}

/// The elapsed time after which the system ends a process: some time after its allocation, which
/// also covers the storing of a result. The clock of the node agent is the exact limit.
fn alarm_seconds(expires_at_millis: i64, now_millis: i64) -> u64 {
    u64::try_from(expires_at_millis.saturating_sub(now_millis))
        .unwrap_or(0)
        .div_ceil(1_000)
        .saturating_add(CLOCK_ROOM_SECONDS)
}

/// The processor time a process can use until shortly after its clock has ended it.
///
/// Processor time adds up over cores, and nothing keeps a process on the cores its run asked
/// for, so this counts every processor of the machine.
fn processor_seconds(maximum_wall_millis: u64, processors: u64) -> u64 {
    clock_guard_seconds(maximum_wall_millis).saturating_mul(processors.max(1))
}

#[cfg(test)]
mod tests {
    use super::{alarm_seconds, processor_seconds, run_end_millis};

    #[test]
    fn the_system_ends_a_process_only_after_its_whole_allocation() {
        let start = 1_000_000;
        // One server adds an hour for sending the files to the chosen time, another does not.
        for allocated in [3_600 + 3_720, 3_600 + 120] {
            let alarm = alarm_seconds(start + allocated * 1_000, start);
            assert_eq!(alarm, allocated as u64 + 120);
        }
        assert_eq!(alarm_seconds(start - 1, start), 120);
    }

    #[test]
    fn a_driver_ends_after_the_chosen_time_or_before_its_lease() {
        let hour = 3_600_000;
        let start = 1_000_000;
        // The lease leaves time to start and to report: the chosen time counts, not the lease.
        assert_eq!(
            run_end_millis(start, hour as u64, start + hour + 100_000),
            start + hour
        );
        // The lease ends with the chosen time, or was granted some time before the start.
        assert_eq!(
            run_end_millis(start, hour as u64, start + hour),
            start + hour - 10_000
        );
        assert_eq!(
            run_end_millis(start, hour as u64, start + hour - 30_000),
            start + hour - 40_000
        );
        assert_eq!(run_end_millis(start, 1_000, start + 1_000), start + 750);
        assert_eq!(run_end_millis(start, u64::MAX, i64::MAX), i64::MAX - 10_000);
    }

    #[test]
    fn processor_time_covers_every_core_until_after_the_clock() {
        assert_eq!(processor_seconds(3_600_000, 1), 3_720);
        assert_eq!(processor_seconds(3_600_000, 64), 3_720 * 64);
        assert_eq!(processor_seconds(1, 2), 242);
        assert_eq!(processor_seconds(u64::MAX, 1 << 62), u64::MAX);
    }
}
