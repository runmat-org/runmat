//! A wave the scheduler refuses leaves no task clock behind.

use super::*;
use crate::remote::clock_observer::ClockCommand;
use crate::remote::RemoteObservedWave;
use runmat_execution::security::{EndpointIdentitySigner, NodeClockOwnerV1, NodeClockStartV1};

/// Answers every command of one wave with a start signed by a test node.
fn install_clock_owner(pool: &RemotePoolDriver) {
    let run_id = pool.value_scope().to_owned();
    let (sender, mut commands) = tokio::sync::mpsc::channel(4);
    pool.install_clock_commands(sender).unwrap();
    tokio::spawn(async move {
        let signer = EndpointIdentitySigner::from_secret([41; 32]).unwrap();
        while let Some(command) = commands.recv().await {
            match command {
                ClockCommand::Begin(reply) => {
                    let reading = runmat_process_host::clock::observe_monotonic().unwrap();
                    let mut start = NodeClockStartV1 {
                        schema_version: 1,
                        owner: NodeClockOwnerV1 {
                            org_id: "org-refused-wave".into(),
                            cluster_id: "cluster-refused-wave".into(),
                            node_id: "node-refused-wave".into(),
                            run_id: run_id.clone(),
                            driver_allocation_lease_id: "driver-refused-wave".into(),
                            driver_allocation_fence: 7,
                            driver_process_launch_nonce: [13; 16],
                            observation_id: [15; 16],
                            clock_domain_nonce: [17; 16],
                            ticks_per_second: reading.ticks_per_second,
                            identity_public_key: signer.public_key().to_vec(),
                            identity_fingerprint: signer.fingerprint(),
                        },
                        started_monotonic_ticks: reading.ticks,
                        signature: Vec::new(),
                    };
                    signer.sign_node_clock_start(&mut start).unwrap();
                    reply.send(Ok(start)).unwrap();
                }
                ClockCommand::Checkpoint(reply) | ClockCommand::Close(_, reply) => {
                    reply.send(Ok(())).unwrap();
                }
                ClockCommand::End { .. } => panic!("no wave ends in this test"),
            }
        }
    });
}

#[tokio::test]
async fn a_refused_first_wave_can_be_checkpointed_and_submitted_again() {
    let (pool, program, task) = unsubmitted_fixture().await;
    install_clock_owner(&pool);
    let task_id = task.request.id;
    let mut wave = RemoteObservedWave::begin(Arc::clone(&pool), &[task_id])
        .await
        .unwrap();
    wave.arm(&[task_id]).unwrap();
    let mut too_large = task.clone();
    too_large.request.resources.cpu_millicores = 2_000;

    let refusal = pool.submit(too_large, program.clone()).err().unwrap();

    assert!(refusal.to_string().contains("2000"), "{refusal}");
    let checkpoint = pool.capture_checkpoint(1).unwrap();
    assert!(checkpoint.task_clocks.is_empty());
    assert_eq!(checkpoint.clock_starts.len(), 1);

    let restored = RemotePoolDriver::restore_checkpoint(
        checkpoint.clone(),
        authority(&checkpoint),
        Arc::clone(&pool.direct_bundle.as_ref().unwrap().bytes),
        |_| panic!("no objects"),
    )
    .unwrap();
    install_clock_owner(&restored);
    // The case whose wave was refused has ended. Until then its tasks are taken.
    drop(wave);
    // A restored pool takes its capabilities from the workers that register.
    register_worker(&restored);
    for pool in [pool, restored] {
        let mut wave = RemoteObservedWave::begin(Arc::clone(&pool), &[task_id])
            .await
            .unwrap();
        wave.arm(&[task_id]).unwrap();
        let _waiter = pool.submit(task.clone(), program.clone()).unwrap();
        let checkpoint = pool.capture_checkpoint(2).unwrap();
        let original = checkpoint.clock_starts.keys().next().unwrap();
        assert_eq!(checkpoint.task_clocks.get(&task_id), Some(original));
    }
}

#[tokio::test]
async fn a_refused_repeat_leaves_the_clock_of_the_admitted_task() {
    let (pool, program, task) = unsubmitted_fixture().await;
    install_clock_owner(&pool);
    let task_id = task.request.id;
    let mut wave = RemoteObservedWave::begin(Arc::clone(&pool), &[task_id])
        .await
        .unwrap();
    wave.arm(&[task_id]).unwrap();
    let _waiter = pool.submit(task.clone(), program.clone()).unwrap();

    assert!(pool.submit(task, program).is_err());

    let checkpoint = pool.capture_checkpoint(1).unwrap();
    assert!(checkpoint.task_clocks.contains_key(&task_id));
}

#[tokio::test]
async fn a_task_clock_without_its_task_is_still_refused_with_its_counts() {
    let (pool, _, task) = unsubmitted_fixture().await;
    install_clock_owner(&pool);
    let task_id = task.request.id;
    let mut wave = RemoteObservedWave::begin(Arc::clone(&pool), &[task_id])
        .await
        .unwrap();
    wave.arm(&[task_id]).unwrap();

    let error = pool.capture_checkpoint(1).err().unwrap().to_string();

    assert!(
        error.contains(
            "more task clocks than tasks (1 starts, 0 ends, 1 waves, 1 task clocks, 0 tasks)"
        ),
        "{error}"
    );
}
