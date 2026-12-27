//! Waves of one run that end together, against a server that releases each clock once.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;
use std::time::Duration;

use async_trait::async_trait;
use runmat_execution::identity::{PoolId, WorkerId};
use runmat_execution::security::{EndpointIdentitySigner, NodeClockOwnerV1};
use runmat_execution::state::PoolState;
use runmat_execution::value::{InlineValue, ValuePayload};
use runmat_execution::ExecutionScopeId;
use runmat_execution_artifact::encryption::{EncryptionPurpose, RunKeyMaterial};
use runmat_execution_artifact::{ExecutableForm, ProgramArtifact, ProgramExecutionRequest};
use runmat_execution_runner::port::BackendReport;
use runmat_execution_runner::{AttemptReport, AttemptSuccess, DriverCommand, PoolSpec, WorkerSpec};
use runmat_execution_transport_native::control::{
    ClockDriverHeartbeatRequestV1, ClockDriverHeartbeatResponseV1, ClockObservationReleaseEntryV1,
    DriverArtifactDownload, DriverArtifactKind, DriverAuthority, DriverBootstrap,
    DriverControlPlane, DriverHeartbeat, DriverRunTransition, StoreDriverArtifact,
    StoredDriverArtifact,
};
use runmat_execution_transport_native::{TransportError, TransportResult};

use super::*;
use crate::remote::checkpoint::RemoteDriverCheckpoint;
use crate::remote::clock_service::ClockService;
use crate::remote::crypto::{ciphertext_digest, open_object};
use crate::remote::pool_tests::{executable_bundle, inventory, submission};
use crate::remote::pool_wait::RunningWait;
use crate::remote::recovery::RemoteRecoveryPublisher;
use crate::remote::test_ids::{test_driver_lease_id, test_org_id, TEST_ORG_ID};
use crate::remote::{RemoteObservedWave, RemotePoolRestoreAuthority};

const RUN: &str = "waves-that-end-together";

/// It releases clocks only for its latest checkpoint, and none twice.
#[derive(Default)]
struct Server {
    artifacts: Mutex<BTreeMap<String, Vec<u8>>>,
    checkpoint: Mutex<Option<(u64, String, String)>>,
    released: Mutex<Vec<Vec<ClockObservationReleaseEntryV1>>>,
}

#[async_trait]
impl DriverControlPlane for Server {
    async fn clock_heartbeat(
        &self,
        _: &DriverAuthority,
        _: u64,
        request: ClockDriverHeartbeatRequestV1,
    ) -> TransportResult<ClockDriverHeartbeatResponseV1> {
        tokio::task::yield_now().await;
        let latest = self.checkpoint.lock().unwrap().clone();
        let mut released = self.released.lock().unwrap();
        let Some(manifest) = request.release_manifest else {
            return Ok(answer(false));
        };
        let accepted = latest
            == Some((
                manifest.checkpoint_sequence,
                manifest.checkpoint_artifact_id,
                manifest.checkpoint_ciphertext_digest,
            ))
            && !manifest
                .entries
                .iter()
                .any(|entry| released.iter().flatten().any(|prior| prior == entry));
        if accepted {
            released.push(manifest.entries);
        }
        Ok(answer(accepted))
    }

    async fn store_artifact(
        &self,
        _: &DriverAuthority,
        artifact: StoreDriverArtifact<'_>,
    ) -> TransportResult<StoredDriverArtifact> {
        tokio::task::yield_now().await;
        let artifact_id = {
            let mut artifacts = self.artifacts.lock().unwrap();
            let artifact_id = format!("stored-{}", artifacts.len());
            artifacts.insert(artifact_id.clone(), artifact.ciphertext.to_vec());
            artifact_id
        };
        let kind = format!("{:?}", artifact.kind).to_ascii_lowercase();
        if let (DriverArtifactKind::Checkpoint, Some((sequence, _))) =
            (artifact.kind, artifact.checkpoint)
        {
            *self.checkpoint.lock().unwrap() =
                Some((sequence, artifact_id.clone(), artifact.ciphertext_digest));
        }
        Ok(StoredDriverArtifact {
            artifact_id,
            kind,
            ciphertext_size_bytes: artifact.ciphertext.len() as u64,
        })
    }

    async fn bootstrap(&self, _: &DriverAuthority) -> TransportResult<DriverBootstrap> {
        Err(TransportError::Integrity)
    }
    async fn heartbeat(&self, _: &DriverAuthority, _: u64) -> TransportResult<DriverHeartbeat> {
        Err(TransportError::Integrity)
    }
    async fn record_usage(&self, _: &DriverAuthority, _: u64) -> TransportResult<bool> {
        Err(TransportError::Integrity)
    }
    async fn execution_artifact(
        &self,
        _: &DriverAuthority,
        artifact_id: &str,
    ) -> TransportResult<DriverArtifactDownload> {
        let bytes = self.artifacts.lock().unwrap()[artifact_id].clone();
        Ok(DriverArtifactDownload {
            artifact_id: artifact_id.into(),
            kind: "result".into(),
            ciphertext_digest: ciphertext_digest(&bytes),
            ciphertext_size_bytes: bytes.len() as u64,
            media_type: "application/vnd.runmat.execution+ciphertext".into(),
            method: "GET".into(),
            url: format!("memory://{artifact_id}"),
            headers: BTreeMap::new(),
        })
    }
    async fn download(&self, artifact: &DriverArtifactDownload) -> TransportResult<Vec<u8>> {
        Ok(self.artifacts.lock().unwrap()[&artifact.artifact_id].clone())
    }
    async fn transition(&self, _: &DriverAuthority, _: DriverRunTransition) -> TransportResult<()> {
        Err(TransportError::Integrity)
    }
}

fn answer(release_accepted: bool) -> ClockDriverHeartbeatResponseV1 {
    ClockDriverHeartbeatResponseV1 {
        run: DriverHeartbeat {
            run_state: "running".into(),
            cancellation_requested: false,
            expires_at_millis: i64::MAX,
        },
        reserved_start_ids: Vec::new(),
        acked_start_ids: Vec::new(),
        starts: Vec::new(),
        ends: Vec::new(),
        pending_end_demands: Vec::new(),
        release_accepted,
        latest_accepted_release_manifest: None,
    }
}

/// A run whose waves have one task each. All tasks have succeeded and no clock has ended.
struct Run {
    server: Server,
    key: RunKeyMaterial,
    authority: DriverAuthority,
    program: ProgramExecutionRequest,
    bundle: Arc<[u8]>,
    pool: Arc<RemotePoolDriver>,
    waves: Vec<(RemoteObservedWave, TaskId)>,
    commands: mpsc::Receiver<ClockCommand>,
    signer: EndpointIdentitySigner,
}

impl Run {
    async fn new(waves: usize) -> Self {
        let (mut program, artifact, bundle) = executable_bundle().await;
        let scope = ExecutionScopeId::derive(&[RUN.as_bytes()]);
        let pool_id = PoolId::derive(&[RUN.as_bytes()]);
        let pool = RemotePoolDriver::new_with_value_scope(
            scope,
            PoolSpec {
                id: pool_id,
                min_workers: 0,
                max_workers: 1,
                max_in_flight: 1,
                resource_limit: inventory(1000),
            },
            7,
            bundle.clone(),
            RUN,
        )
        .unwrap();
        let (sender, commands) = mpsc::channel(16);
        pool.install_clock_commands(sender).unwrap();
        let mut run = Self {
            server: Server::default(),
            key: RunKeyMaterial::from_entropy([81; 32]).unwrap(),
            authority: DriverAuthority {
                server_url: "https://control.invalid".into(),
                run_id: RUN.into(),
                org_id: test_org_id(),
                project_id: "project".into(),
                allocation_lease_id: "allocation".into(),
                driver_lease_id: test_driver_lease_id(7),
                fencing_token: 7,
                credential: "credential".into(),
            },
            program: program.clone(),
            bundle: bundle.into(),
            pool,
            waves: Vec::new(),
            commands,
            signer: EndpointIdentitySigner::from_secret([41; 32]).unwrap(),
        };
        for index in 0..waves {
            let task = TaskId::derive(&[b"wave", &index.to_be_bytes()]);
            let start = run.signed_start(index);
            let (wave, ()) = tokio::join!(
                RemoteObservedWave::begin(Arc::clone(&run.pool), std::slice::from_ref(&task)),
                async {
                    match run.commands.recv().await {
                        Some(ClockCommand::Begin(reply)) => reply.send(Ok(start)).unwrap(),
                        _ => panic!("a wave begins with its clock"),
                    }
                }
            );
            let mut wave = wave.unwrap();
            wave.arm(&[task]).unwrap();
            let _ = run
                .pool
                .submit(submission(scope, pool_id, task, artifact), program.clone())
                .unwrap();
            run.waves.push((wave, task));
        }
        run.succeed_all();
        // Only an analysis can be replayed after a checkpoint.
        program.recipe.entrypoint = "analysis_workload".into();
        program.artifact = ProgramArtifact::materialize(
            &program.recipe,
            ExecutableForm::AnalysisWorkload,
            vec![1],
        )
        .unwrap();
        run.program = program;
        run
    }

    fn succeed_all(&self) {
        let actions = {
            let mut driver = self.pool.driver.lock().unwrap();
            let mut actions = Vec::new();
            for command in [
                DriverCommand::SetPoolState {
                    pool_id: self.pool.pool_id,
                    state: PoolState::Ready,
                },
                DriverCommand::RegisterWorker(WorkerSpec {
                    host: crate::test_support::host_inventory(),
                    id: WorkerId::derive(&[b"worker"]),
                    pool_id: self.pool.pool_id,
                    resources: inventory(1000),
                }),
                DriverCommand::RefreshPoolCapabilities {
                    pool_id: self.pool.pool_id,
                },
            ] {
                actions.extend(driver.handle(command).unwrap());
            }
            actions
        };
        self.pool.dispatch(actions);
        let mut succeeded = 0;
        loop {
            let next = self.pool.held_launches.lock().unwrap().pop();
            let Some(attempt) = next else { break };
            let value = ValuePayload::Inline(Box::new(InlineValue::String("done".into())));
            let result = AttemptSuccess::new(&attempt, vec![value], Vec::new(), 3, 0, 0).unwrap();
            self.pool.apply_report(BackendReport::for_request(
                &attempt,
                AttemptReport::Succeeded { result },
            ));
            succeeded += 1;
        }
        assert_eq!(succeeded, self.waves.len());
    }

    fn signed_start(&self, index: usize) -> NodeClockStartV1 {
        let mut observation_id = [1; 16];
        observation_id[..8].copy_from_slice(&(index as u64).to_be_bytes());
        let mut start = NodeClockStartV1 {
            schema_version: 1,
            owner: NodeClockOwnerV1 {
                org_id: TEST_ORG_ID.into(),
                cluster_id: "cluster".into(),
                node_id: "node".into(),
                run_id: RUN.into(),
                driver_allocation_lease_id: "allocation".into(),
                driver_allocation_fence: 7,
                driver_process_launch_nonce: [13; 16],
                observation_id,
                clock_domain_nonce: [17; 16],
                ticks_per_second: 1_000,
                identity_public_key: self.signer.public_key().to_vec(),
                identity_fingerprint: self.signer.fingerprint(),
            },
            started_monotonic_ticks: 5,
            signature: Vec::new(),
        };
        self.signer.sign_node_clock_start(&mut start).unwrap();
        start
    }

    /// The waves take 100 ms, 101 ms and so on.
    fn signed_end(&self, start: &NodeClockStartV1) -> NodeClockEndV1 {
        let id = start.owner.observation_id;
        let index = u64::from_be_bytes(id[..8].try_into().unwrap());
        let mut end = NodeClockEndV1 {
            schema_version: 1,
            owner: start.owner.clone(),
            start_receipt_digest: start.receipt_digest().unwrap(),
            demand_challenge: [19; 16],
            ended_monotonic_ticks: start.started_monotonic_ticks + wall(index as usize),
            signature: Vec::new(),
        };
        self.signer.sign_node_clock_end(&mut end).unwrap();
        end
    }

    fn publisher(&self) -> RemoteRecoveryPublisher<'_> {
        let mut publisher = RemoteRecoveryPublisher::new(
            &self.server,
            &self.key,
            &self.authority,
            "revision",
            &self.program,
            3,
            None,
        )
        .unwrap();
        publisher
            .bind_pool(Arc::clone(&self.pool), None, BTreeMap::new())
            .unwrap();
        publisher
    }

    /// Sign the end of a wave and record it, without its release.
    async fn end(&mut self, index: usize) {
        let start = self.signed_start(index);
        let end = self.signed_end(&start);
        let task = [self.waves[index].1];
        let (measured, ()) = tokio::join!(self.pool.end_clock_wave(&start, &task), async {
            match self.commands.recv().await {
                Some(ClockCommand::End { respond, .. }) => respond.send(Ok(end)).unwrap(),
                _ => panic!("the end of the clock is demanded"),
            }
        });
        assert_eq!(measured.unwrap(), Some(wall(index)));
    }

    /// Every clock is released once, and every task has the time of its own wave.
    fn assert_all_released(&self, tasks: &[TaskId]) {
        let released = self.server.released.lock().unwrap();
        assert_eq!(released.iter().flatten().count(), tasks.len());
        let checkpoint = self.pool.capture_checkpoint(1).unwrap();
        assert!(checkpoint
            .closed_clock_release_entries()
            .unwrap()
            .is_empty());
        for (index, task) in tasks.iter().enumerate() {
            assert!(self.pool.completed_tasks_certified(&[*task]));
            assert!(matches!(
                self.pool.task_wall_intervals.lock().unwrap().get(task),
                Some(super::super::timing::TaskWallInterval::Completed(own))
                    if *own == wall(index)
            ));
        }
    }
}

fn wall(index: usize) -> u64 {
    100 + index as u64
}

#[tokio::test]
async fn waves_that_end_together_all_close_with_their_own_time() {
    for (waves, reversed, repeats) in [
        (2, false, 8),
        (2, true, 8),
        (4, false, 8),
        (4, true, 8),
        (200, false, 1),
    ] {
        for _ in 0..repeats {
            let mut run = Run::new(waves).await;
            let closing = std::mem::take(&mut run.waves);
            let tasks: Vec<_> = closing.iter().map(|(_, task)| *task).collect();
            let (_none, no_commands) = mpsc::channel(1);
            let mut commands = std::mem::replace(&mut run.commands, no_commands);
            let publisher = run.publisher();
            let closed =
                futures::future::join_all(closing.into_iter().map(|(wave, _)| wave.close()));
            // Like the driver, one command after the other. All ends come before the first release.
            let driver = async {
                let mut ends = VecDeque::new();
                while ends.len() < waves {
                    match commands.recv().await.unwrap() {
                        ClockCommand::End { start, respond } => ends.push_back((start, respond)),
                        _ => panic!("a wave closes after its clock has ended"),
                    }
                }
                if reversed {
                    ends.make_contiguous().reverse();
                }
                for (start, respond) in ends {
                    respond.send(Ok(run.signed_end(&start))).unwrap();
                }
                for _ in 0..waves {
                    match commands.recv().await.unwrap() {
                        ClockCommand::Close(tasks, reply) => {
                            let _ = reply.send(publisher.publish_closed_wave(&tasks).await);
                        }
                        _ => panic!("only releases are left"),
                    }
                }
            };
            let (closed, ()) = tokio::join!(closed, driver);
            let own: Vec<_> = closed.into_iter().map(|wall| wall.unwrap()).collect();
            let expected: Vec<_> = (0..waves).map(|index| Some(wall(index))).collect();
            assert_eq!(own, expected);
            // The first call released all, and the others wrote no further checkpoint.
            assert_eq!(run.server.released.lock().unwrap().len(), 1);
            assert_eq!(publisher.checkpoint_sequence(), 4);
            run.assert_all_released(&tasks);
        }
    }
}

#[tokio::test]
async fn two_releases_at_the_same_time_name_no_clock_twice() {
    let mut run = Run::new(2).await;
    run.end(0).await;
    run.end(1).await;
    let tasks = [run.waves[0].1, run.waves[1].1];
    let publisher = run.publisher();
    let (first, second) = tokio::join!(
        publisher.publish_closed_wave(&tasks[..1]),
        publisher.publish_closed_wave(&tasks[1..])
    );
    first.unwrap();
    second.unwrap();
    run.assert_all_released(&tasks);
}

#[tokio::test]
async fn a_release_names_every_end_in_its_checkpoint() {
    let mut run = Run::new(2).await;
    run.end(0).await;
    let tasks = [run.waves[0].1, run.waves[1].1];
    let start = run.signed_start(1);
    let end = run.signed_end(&start);
    let (_none, no_commands) = mpsc::channel(1);
    let mut commands = std::mem::replace(&mut run.commands, no_commands);
    let publisher = run.publisher();
    // The release waits for the periodic checkpoint, and the second wave ends meanwhile.
    let (periodic, released, ended, ()) = tokio::join!(
        publisher.publish_pool(),
        publisher.publish_closed_wave(&tasks[..1]),
        run.pool.end_clock_wave(&start, &tasks[1..]),
        async {
            match commands.recv().await {
                Some(ClockCommand::End { respond, .. }) => respond.send(Ok(end)).unwrap(),
                _ => panic!("the end of the clock is demanded"),
            }
        }
    );
    periodic.unwrap();
    released.unwrap();
    assert_eq!(ended.unwrap(), Some(wall(1)));
    run.assert_all_released(&tasks);
}

#[tokio::test]
async fn a_wave_without_a_signed_end_does_not_close() {
    let mut run = Run::new(2).await;
    let tasks = [run.waves[0].1, run.waves[1].1];
    let publisher_error = |result: NativeExecutionResult<()>| {
        let message = result.unwrap_err().to_string();
        assert!(
            message.contains("closed wave has no signed node clock end"),
            "{message}"
        );
    };
    publisher_error(run.publisher().publish_closed_wave(&tasks[..1]).await);
    // The end of another wave does not count, neither before its release nor after it.
    run.end(0).await;
    let publisher = run.publisher();
    publisher_error(publisher.publish_closed_wave(&tasks[1..]).await);
    publisher.publish_closed_wave(&tasks[..1]).await.unwrap();
    publisher_error(publisher.publish_closed_wave(&tasks[1..]).await);
    publisher_error(publisher.publish_closed_wave(&tasks).await);
    publisher_error(publisher.publish_closed_wave(&[]).await);
    assert_eq!(run.server.released.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn a_replacement_driver_releases_all_waves_that_ended_together() {
    let waves = 200;
    let mut run = Run::new(waves).await;
    for index in 0..waves {
        run.end(index).await;
    }
    let tasks: Vec<_> = run.waves.iter().map(|(_, task)| *task).collect();
    // The driver is lost after its checkpoint and before the release.
    run.publisher().publish_pool().await.unwrap();
    let (sequence, artifact_id, digest) = run.server.checkpoint.lock().unwrap().clone().unwrap();
    let ciphertext = run.server.artifacts.lock().unwrap()[&artifact_id].clone();
    let checkpoint = RemoteDriverCheckpoint::from_canonical_bytes(
        &open_object(&run.key, &ciphertext, RUN, EncryptionPurpose::Checkpoint).unwrap(),
    )
    .unwrap();
    let mut restored = crate::remote::pool_checkpoint::restore(
        &run.server,
        &run.key,
        &run.authority,
        &checkpoint.pool_catalog.unwrap(),
    )
    .await
    .unwrap();
    restored
        .reconcile_closed_clocks(
            &run.server,
            &run.authority,
            sequence,
            &artifact_id,
            &digest,
            run.authority.fencing_token,
        )
        .await
        .unwrap();
    let pool = run.pool.snapshot().pools[&run.pool.pool_id].spec.clone();
    run.pool = restored
        .into_pool(
            RemotePoolRestoreAuthority {
                scope_id: run.pool.scope_id,
                pool,
                value_scope: RUN.into(),
                driver_fence: 8,
            },
            Arc::clone(&run.bundle),
        )
        .unwrap();
    run.assert_all_released(&tasks);
}

type Execution<'a> = crate::remote::pool_wait::ExecutionFuture<'a>;

/// Serve one command the way the driver does. A driver that is stuck fails the test.
async fn serve(
    run: &Run,
    publisher: &RemoteRecoveryPublisher<'_>,
    command: ClockCommand,
    execution: &mut Execution<'_>,
    cancellation: &mut tokio::sync::watch::Receiver<bool>,
) -> RunningWait<()> {
    let service = ClockService {
        control: &run.server,
        authority: &run.authority,
        parent: None,
        publisher: Some(publisher),
        patience: Duration::from_secs(3600),
    };
    let mut ticks = tokio::time::interval(Duration::from_millis(5));
    let mut cancelled = false;
    tokio::time::timeout(
        Duration::from_secs(20),
        service.serve(
            command,
            execution,
            &mut ticks,
            &run.pool,
            cancellation,
            &mut cancelled,
        ),
    )
    .await
    .expect("the driver goes on while it answers a clock command")
    .unwrap()
}

/// One case of a sweep fails. The driver writes its final checkpoint while another case still
/// asks for one.
#[tokio::test]
async fn a_run_that_ends_while_a_wave_asks_for_a_checkpoint_does_not_hang() {
    let run = Run::new(1).await;
    let publisher = run.publisher();
    let last = publisher.clone();
    let mut execution: Execution<'_> = Box::pin(async move {
        last.publish_pool().await?;
        Err(protocol("a case failed"))
    });
    // The final checkpoint is on its way to the server and holds the publication.
    assert!(futures::poll!(execution.as_mut()).is_pending());
    let (_cancel, mut cancellation) = tokio::sync::watch::channel(false);
    let (reply, answered) = oneshot::channel();
    let served = serve(
        &run,
        &publisher,
        ClockCommand::Checkpoint(reply),
        &mut execution,
        &mut cancellation,
    )
    .await;
    assert!(matches!(served, RunningWait::Operation((), Some(Err(_)))));
    answered.await.unwrap().unwrap();
}

#[tokio::test]
async fn a_cancellation_ends_a_run_whose_wave_still_waits_for_its_checkpoint() {
    let run = Run::new(1).await;
    let publisher = run.publisher();
    // A publication that never ends.
    let mut stuck = Box::pin(publisher.publish_pool());
    assert!(futures::poll!(stuck.as_mut()).is_pending());
    let (cancel, mut cancellation) = tokio::sync::watch::channel(false);
    let mut seen = cancellation.clone();
    let mut execution: Execution<'_> = Box::pin(async move {
        seen.changed().await.unwrap();
        Err(NativeExecutionError::Cancelled)
    });
    let (reply, _answered) = oneshot::channel();
    let (served, ()) = tokio::join!(
        serve(
            &run,
            &publisher,
            ClockCommand::Checkpoint(reply),
            &mut execution,
            &mut cancellation,
        ),
        async {
            tokio::time::sleep(Duration::from_millis(20)).await;
            cancel.send(true).unwrap();
        }
    );
    assert!(matches!(
        served,
        RunningWait::Execution(Err(NativeExecutionError::Cancelled))
    ));
}

#[tokio::test]
async fn a_wave_that_is_gone_gets_no_checkpoint() {
    let run = Run::new(1).await;
    let publisher = run.publisher();
    let mut execution: Execution<'_> = Box::pin(std::future::pending());
    let (_cancel, mut cancellation) = tokio::sync::watch::channel(false);
    let (reply, _) = oneshot::channel();
    let command = ClockCommand::Checkpoint(reply);
    let served = serve(&run, &publisher, command, &mut execution, &mut cancellation).await;
    assert!(matches!(served, RunningWait::Operation((), None)));
    assert_eq!(publisher.checkpoint_sequence(), 3);
}
