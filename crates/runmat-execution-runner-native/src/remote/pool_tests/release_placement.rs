use super::*;

use runmat_runtime::native::runtime_fingerprint_of_version;

#[tokio::test]
async fn a_node_that_differs_only_in_its_package_version_gets_no_task() {
    let version = env!("CARGO_PKG_VERSION");
    let own_host = crate::test_support::host_inventory();
    assert_eq!(
        runtime_fingerprint_of_version(version),
        own_host.runtime_fingerprint,
        "the package version must be the only part this test varies"
    );
    let mut other_host = own_host.clone();
    other_host.runtime_fingerprint = runtime_fingerprint_of_version(&format!("{version}-other"));

    let scope_id = ExecutionScopeId::derive(&[b"release-placement-scope"]);
    let pool_id = PoolId::derive(&[b"release-placement-pool"]);
    let bundle = Arc::new(executable_bundle().await.2);
    let pool = RemotePoolDriver::new(
        scope_id,
        PoolSpec {
            id: pool_id,
            min_workers: 1,
            max_workers: 2,
            max_in_flight: 2,
            resource_limit: inventory(2_000),
        },
        1,
        bundle.as_ref().clone(),
    )
    .unwrap();
    let worker = |id, host| {
        Arc::new(FailingRouteWorker {
            spec: WorkerSpec {
                host,
                id,
                pool_id,
                resources: inventory(1_000),
            },
            bundle: Arc::clone(&bundle),
            fail_execute: false,
            fail_drain: false,
        })
    };
    // Equal free capacity is decided by the smaller id. The other version gets
    // it, so only the fingerprint can send the task to the second worker.
    let mut ids = [
        WorkerId::derive(&[b"release-placement-a"]),
        WorkerId::derive(&[b"release-placement-b"]),
    ];
    ids.sort();
    let [other_id, own_id] = ids;
    let (program, artifact_id) = program().await;

    let host = crate::test_support::host_requirement();
    let known_before_the_first_task =
        || crate::remote::release_match::refusal(&host, pool.worker_builds().unwrap()).is_some();

    pool.add_worker(worker(other_id, other_host)).await.unwrap();
    assert!(known_before_the_first_task());
    let refused_id = TaskId::derive(&[b"release-placement-refused"]);
    let refusal = pool
        .submit(
            submission(scope_id, pool_id, refused_id, artifact_id),
            program.clone(),
        )
        .err()
        .expect("a pool with only another version's node must refuse the task")
        .to_string();
    assert!(
        refusal.contains("identity differs (runtime fingerprint)"),
        "{refusal}"
    );

    pool.add_worker(worker(own_id, own_host)).await.unwrap();
    assert!(!known_before_the_first_task());
    let placed_id = TaskId::derive(&[b"release-placement-placed"]);
    let completion = pool
        .submit(
            submission(scope_id, pool_id, placed_id, artifact_id),
            program,
        )
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), completion.wait())
        .await
        .unwrap()
        .unwrap();
    let evidence = pool.task_execution_evidence(placed_id).unwrap();
    assert_eq!(evidence.attempts.len(), 1);
    assert_eq!(evidence.attempts[0].request.worker_id, own_id);
}
