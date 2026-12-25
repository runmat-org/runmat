//! Results above 64 MiB in total: a worker may return what its admitted memory allows, in
//! objects of at most 64 MiB.
use super::super::pool_resources::task_resources;
use super::*;
use runmat_execution::value::ValueRef;
use runmat_execution_transport_native::control::ResourceRequest as AllocationResources;

const MIB: u64 = 1024 * 1024;

struct ManyObjectsWorker {
    spec: WorkerSpec,
    bundle: Arc<Vec<u8>>,
    objects: Vec<(ValueRef, Arc<Vec<u8>>)>,
    downloads: Arc<AtomicUsize>,
}

#[async_trait]
impl RemoteWorkerChannel for ManyObjectsWorker {
    no_worker_requests!();

    async fn authenticated_physical_retirement(
        &self,
        request: &runmat_execution_runner::AttemptRequest,
    ) -> NativeExecutionResult<Option<super::super::AuthenticatedPhysicalRetirement>> {
        Ok(Some(super::super::AuthenticatedPhysicalRetirement::issue(
            request.clone(),
        )))
    }
    async fn acknowledge_physical_retirement(
        &self,
        _: &runmat_execution_runner::AttemptRequest,
    ) -> NativeExecutionResult<()> {
        Ok(())
    }
    fn node_identity(&self) -> &str {
        "many-objects-worker"
    }
    fn worker(&self) -> &WorkerSpec {
        &self.spec
    }
    async fn describe_worker(&self) -> NativeExecutionResult<WorkerSpec> {
        Ok(self.spec.clone())
    }
    async fn install_bundle(
        &self,
        digest: Digest,
        bytes: &[u8],
    ) -> NativeExecutionResult<RemoteBundleReceipt> {
        Ok(bundle_receipt(digest, bytes))
    }
    async fn activate_bundle(&self, digest: Digest) -> NativeExecutionResult<RemoteBundleReceipt> {
        Ok(bundle_receipt(digest, &self.bundle))
    }
    async fn transfer_value(
        &self,
        _: ValueRef,
        _: &[u8],
    ) -> NativeExecutionResult<super::super::RemoteValueReceipt> {
        panic!("the task has no input values")
    }
    async fn execute_observed(
        &self,
        attempt: RemoteAttempt,
        _: Option<runmat_execution::console::ConsoleBudget>,
    ) -> NativeExecutionResult<runmat_execution_runner::port::BackendReport> {
        let references = self
            .objects
            .iter()
            .map(|(reference, _)| reference.clone())
            .collect::<Vec<_>>();
        let egress = references
            .iter()
            .map(|reference| reference.encoded_length)
            .sum();
        let report = AttemptReport::Succeeded {
            result: AttemptSuccess::new(
                &attempt.scheduling,
                vec![ValuePayload::Object(Box::new(references[0].clone()))],
                references,
                1,
                egress,
                0,
            )
            .unwrap(),
        };
        Ok(runmat_execution_runner::port::BackendReport::for_request(
            &attempt.scheduling,
            report,
        ))
    }
    async fn download_object(&self, reference: ValueRef) -> NativeExecutionResult<Vec<u8>> {
        self.downloads.fetch_add(1, Ordering::AcqRel);
        let (_, bytes) = self
            .objects
            .iter()
            .find(|(stored, _)| *stored == reference)
            .expect("the pool downloads only declared result objects");
        Ok(bytes.as_ref().clone())
    }
    async fn cancel(
        &self,
        _: &runmat_execution_runner::AttemptRequest,
        _: runmat_execution::CancellationReason,
    ) -> NativeExecutionResult<()> {
        Ok(())
    }
    async fn drain(&self) -> NativeExecutionResult<()> {
        Ok(())
    }
}

/// Runs one task that returns `objects` objects of 4 MiB on a worker with `memory_bytes`.
async fn run(memory_bytes: u64, objects: u8) -> Result<u64, NativeProgramFailure> {
    const SCOPE: &str = "run-large-results";
    let scope_id = ExecutionScopeId::derive(&[SCOPE.as_bytes()]);
    let pool_id = PoolId::derive(&[SCOPE.as_bytes(), b"/pool"]);
    let bundle = Arc::new(executable_bundle().await.2);
    let mut resources = inventory(1_000);
    resources.memory_bytes = memory_bytes;
    let pool = RemotePoolDriver::new_with_value_scope(
        scope_id,
        PoolSpec {
            id: pool_id,
            min_workers: 1,
            max_workers: 1,
            max_in_flight: 1,
            resource_limit: resources.clone(),
        },
        8,
        bundle.as_ref().clone(),
        SCOPE,
    )
    .unwrap();
    let objects = (0..objects)
        .map(|index| {
            let bytes = Arc::new(vec![index; 4 * MIB as usize]);
            (object_reference(SCOPE, &bytes), bytes)
        })
        .collect::<Vec<_>>();
    let downloads = Arc::new(AtomicUsize::new(0));
    pool.add_worker(Arc::new(ManyObjectsWorker {
        spec: WorkerSpec {
            id: WorkerId::derive(&[b"many-objects-worker"]),
            pool_id,
            resources,
            host: host_inventory(),
        },
        bundle,
        objects: objects.clone(),
        downloads: Arc::clone(&downloads),
    }))
    .await
    .unwrap();
    let (result_program, artifact_id) = program().await;
    let task_id = TaskId::derive(&[SCOPE.as_bytes(), b"/task"]);
    let mut task = submission(scope_id, pool_id, task_id, artifact_id);
    let required_capabilities = task.request.resources.required_capabilities.clone();
    task.request.resources = task_resources(&AllocationResources {
        cpu_millicores: 1_000,
        memory_bytes,
        scratch_bytes: 1024,
        accelerators: Vec::new(),
        maximum_wall_millis: 60_000,
    })
    .unwrap();
    task.request.resources.required_capabilities = required_capabilities;
    let outcome = pool.submit(task, result_program).unwrap().wait().await;
    if outcome.is_err() {
        assert_eq!(downloads.load(Ordering::Acquire), 0);
    }
    let success = outcome?;
    assert_eq!(success.result_objects().len(), objects.len());
    let mut total = 0;
    for (reference, bytes) in &objects {
        let received = pool.execution_object(reference).unwrap().unwrap();
        assert_eq!(received.as_ref(), bytes.as_slice());
        total += received.len() as u64;
    }
    Ok(total)
}

#[tokio::test]
async fn a_task_returns_more_than_64_mib_when_its_memory_admits_it() {
    assert_eq!(run(256 * MIB, 20).await.unwrap(), 80 * MIB);
}

#[tokio::test]
async fn a_task_returns_no_more_than_its_memory() {
    assert_eq!(run(16 * MIB, 4).await.unwrap(), 16 * MIB);
    let refusal = run(16 * MIB, 5).await.unwrap_err().to_string();
    assert!(
        refusal.contains(
            "The results of this step are 21.0 MB; its memory allows 16.8 MB. \
             Request more memory for the run."
        ),
        "{refusal}"
    );
}

#[test]
fn one_result_object_stays_within_the_object_transfer_limit() {
    let inventory = super::super::pool_resources::output_inventory(8 << 30);
    assert_eq!(inventory.max_total_bytes, 8 << 30);
    assert_eq!(inventory.max_object_bytes, 64 * MIB);
    let small = super::super::pool_resources::output_inventory(16 * MIB);
    assert_eq!(small.max_total_bytes, 16 * MIB);
    assert_eq!(small.max_object_bytes, 16 * MIB);
}
