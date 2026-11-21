//! Execute one scheduler-owned local Parquet partition on an ordinary
//! contained RunMat child. It has an empty environment and a private IPC
//! lease. Share the exact process retirement/quarantine and scheduler owners.
use super::*;
use crate::driver::parquet::ParquetTaskCompletion;
use crate::parquet_range::{
    receive_selected_parquet_partition, ParquetResultAssembler, SelectedParquetLaunch,
    StagedParquetPartition, MAX_REPLY_FRAME,
};
use runmat_process_host::ipc::private_control::PrivateControlListener;

pub(super) fn execute(
    driver: &LocalDriver,
    request: &AttemptRequest,
    completion: &TaskCompletion,
    selected: &ParquetTaskCompletion,
) -> LocalAttemptObservation {
    let mut evidence = ProcessAttemptEvidence::new();
    let result = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(infrastructure)
        .and_then(|host| host.block_on(run(driver, request, completion, selected, &mut evidence)));
    evidence.finish_with(request, |wall_millis| {
        let records = result?;
        let accounting = AttemptSuccess::new(request, Vec::new(), Vec::new(), wall_millis, 0, 0)
            .map_err(infrastructure)?;
        selected.retain(records.batches);
        Ok(accounting)
    })
}

async fn run(
    driver: &LocalDriver,
    request: &AttemptRequest,
    completion: &TaskCompletion,
    selected: &ParquetTaskCompletion,
    evidence: &mut ProcessAttemptEvidence,
) -> Result<StagedParquetPartition, TransferFailure> {
    request.validate().map_err(infrastructure)?;
    driver
        .ensure_no_graph_quarantine()
        .map_err(infrastructure)?;
    let memory_limit_bytes = request.task.resources.memory_bytes;
    let deadline = evidence
        .started
        .checked_add(Duration::from_millis(
            request.task.resources.max_wall_millis,
        ))
        .ok_or_else(|| infrastructure("Parquet process deadline overflow"))?;
    let should_stop = || completion.should_stop() || Instant::now() >= deadline;
    let work = selected.claim(request, should_stop).await?;
    let port = work.port;
    let should_stop = || should_stop() || port.is_cancelled();
    let launch = SelectedParquetLaunch {
        task: port.task().clone(),
        partition: work.partition,
        max_batch_bytes: u64::try_from(work.results.max_batch_bytes()).map_err(infrastructure)?,
        memory_limit_bytes,
    };
    launch.validate().map_err(infrastructure)?;
    let own_executable = std::env::current_exe().map_err(infrastructure)?;
    if driver.config.executable != own_executable
        || u64::from(driver.config.max_message_bytes) < MAX_REPLY_FRAME
    {
        return Err(infrastructure(
            "selected Parquet requires the current bounded RunMat executable",
        ));
    }
    let payload = runmat_canonical_codec::encode_json_bounded(
        &WorkerLaunchRequest::SelectedParquet {
            selected_parquet_v1: Box::new(launch),
        },
        MAX_REPLY_FRAME,
    )
    .map_err(infrastructure)?;
    let assembler =
        ParquetResultAssembler::new(port.task().clone(), work.results).map_err(infrastructure)?;
    let listener = PrivateControlListener::bind().map_err(infrastructure)?;
    let scratch = PrivateArtifactLease::new_attempt_scratch_in(&driver.config.store_root)
        .map_err(infrastructure)?;
    let scratch_path = scratch.path().to_path_buf();
    let mut command = HostCommand::new(own_executable);
    command.arguments = vec![runmat_process_host::HiddenMode::ParquetWorker
        .marker()
        .into()];
    command.working_directory = Some(scratch_path.clone());
    command.stdio = runmat_process_host::StdioPolicy::PrivateControl(listener.endpoint().clone());
    command.max_stderr_bytes = driver.config.max_stderr_bytes;
    command.resource_limits.memory_bytes = Some(memory_limit_bytes);
    if should_stop() {
        return Err(TransferFailure::Cancelled);
    }
    let spawned = runmat_process_host::ProcessSpawnEvidence::default();
    let child = match command.spawn_observed(&spawned).await {
        Ok(child) => child,
        Err(error) if spawned.is_unverified() => {
            let reason = format!("Parquet process containment is unverified: {error}");
            evidence.termination = AttemptExecutionTermination::Unconfirmed;
            evidence.retirement = LocalRetirementEvidence::Unconfirmed;
            driver
                .graph_quarantine
                .lock()
                .expect("retirement quarantine poisoned")
                .push(GraphProcessQuarantine::SpawnUnverified {
                    scratch: GraphScratchLease(scratch),
                    scratch_path,
                    reason: reason.clone(),
                });
            return Err(TransferFailure::RetirementUnverified(reason));
        }
        Err(error) => return Err(infrastructure(error)),
    };
    evidence.termination = AttemptExecutionTermination::Unconfirmed;
    evidence.retirement = LocalRetirementEvidence::Unconfirmed;
    let mut child = match RetirementBoundChild::new(child, GraphScratchLease(scratch)) {
        Ok(child) => child,
        Err(rejected) => {
            let (mut child, scratch) = *rejected;
            let reason = "Parquet child did not receive its own process tree".to_owned();
            let _ = child.terminate_tree().await;
            driver
                .graph_quarantine
                .lock()
                .expect("retirement quarantine poisoned")
                .push(GraphProcessQuarantine::SpawnUnverified {
                    scratch,
                    scratch_path,
                    reason: reason.clone(),
                });
            return Err(TransferFailure::RetirementUnverified(reason));
        }
    };
    let outcome = async {
        // Only the private pipe serves the Parquet protocol. No language
        // stdout/stderr is granted to this worker.
        drop(child.take_application_output().map_err(infrastructure)?);
        let frame = FrameLimits {
            max_message_bytes: MAX_REPLY_FRAME as u32,
        };
        let control = until_stopped(should_stop, async {
            tokio::time::timeout(Duration::from_secs(30), listener.accept())
                .await
                .map_err(infrastructure)?
                .map_err(infrastructure)
        })
        .await?;
        let mut reader = BufReader::new(MeteredIo::new(
            control.reader,
            evidence.meters.received.clone(),
        ));
        let mut writer = MeteredIo::new(control.writer, evidence.meters.sent.clone());
        until_stopped(should_stop, async {
            write_payload(&mut writer, &payload, frame)
                .await
                .map_err(infrastructure)
        })
        .await?;
        let staged = receive_selected_parquet_partition(
            &mut reader,
            &mut writer,
            &port,
            assembler,
            should_stop,
        )
        .await
        .map_err(|error| {
            if should_stop() {
                TransferFailure::Cancelled
            } else {
                infrastructure(error)
            }
        })?;
        drop(writer);
        drop(reader);
        Ok::<_, TransferFailure>(staged)
    }
    .await;
    let (result, exit) = match outcome {
        Ok(staged) => {
            match tokio::time::timeout(Duration::from_secs(5), child.wait_and_retire_tree()).await {
                Ok(Ok(exit)) => (Ok(staged), Ok(exit)),
                Ok(Err(error)) => (Err(infrastructure(&error)), Err(infrastructure(error))),
                Err(error) => (Err(infrastructure(error)), retire(&mut child).await),
            }
        }
        Err(error) => (Err(error), retire(&mut child).await),
    };
    match exit {
        Ok(exit) => {
            evidence.retirement = LocalRetirementEvidence::FullTreeRetired;
            evidence.termination = AttemptExecutionTermination::ProcessExited {
                code: exit.code,
                success: exit.success,
            };
            if should_stop() {
                return Err(TransferFailure::Cancelled);
            }
            if result.is_ok() && !exit.success {
                return Err(TransferFailure::WorkerLost(format!(
                    "Parquet worker exited unsuccessfully: {exit:?}"
                )));
            }
            result
        }
        Err(error) => {
            let reason = format!("Parquet worker tree could not be retired: {error}");
            driver
                .graph_quarantine
                .lock()
                .expect("retirement quarantine poisoned")
                .push(GraphProcessQuarantine::KnownChild {
                    child: Box::new(child),
                    scratch_path,
                    reason: reason.clone(),
                    retired: false,
                    retryable: true,
                });
            Err(TransferFailure::RetirementUnverified(reason))
        }
    }
}

async fn until_stopped<T>(
    should_stop: impl Fn() -> bool,
    work: impl std::future::Future<Output = Result<T, TransferFailure>>,
) -> Result<T, TransferFailure> {
    let mut work = std::pin::pin!(work);
    loop {
        if should_stop() {
            return Err(TransferFailure::Cancelled);
        }
        tokio::select! {
            result = &mut work => return result,
            _ = tokio::time::sleep(Duration::from_millis(10)) => {}
        }
    }
}

async fn retire(
    child: &mut RetirementBoundChild<GraphScratchLease>,
) -> Result<ProcessExit, TransferFailure> {
    child.terminate_tree().await.map_err(infrastructure)?;
    child.wait().await.map_err(infrastructure)
}

fn infrastructure(error: impl std::fmt::Display) -> TransferFailure {
    TransferFailure::Infrastructure(error.to_string())
}
