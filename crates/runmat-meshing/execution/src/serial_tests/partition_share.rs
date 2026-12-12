//! Partition batches planned for a concurrent executor share the run's memory ceiling and
//! publish the same mesh as the serial reference.
use super::*;

/// Wraps the serial reference executor: it reports `concurrent` partitions per batch, records
/// the memory ceiling of every stage it runs and, when `refuse_shares` is set, fails any batch
/// that holds less than the run's whole memory ceiling the way an exhausted share fails.
struct ConcurrentReference<'a, S> {
    inner: crate::SerialExactMeshingExecutor<'a, S>,
    concurrent: u32,
    run_memory: u64,
    refuse_shares: bool,
    stage_memory: Vec<(MeshingStageKind, MeshingPartitionKind, u64)>,
}

impl<S: CacheImport> CacheImport for ConcurrentReference<'_, S> {
    fn read_verified_bounded_with_admission(
        &self,
        digest: Digest,
        maximum_bytes: u64,
        admit: &mut dyn FnMut(u64) -> ArtifactResult<()>,
    ) -> ArtifactResult<Option<Vec<u8>>> {
        self.inner
            .read_verified_bounded_with_admission(digest, maximum_bytes, admit)
    }
    fn read_verified_bounded(
        &self,
        digest: Digest,
        maximum_bytes: u64,
    ) -> ArtifactResult<Option<Vec<u8>>> {
        self.inner.read_verified_bounded(digest, maximum_bytes)
    }
    fn read_verified(&self, digest: Digest) -> ArtifactResult<Option<Vec<u8>>> {
        self.inner.read_verified(digest)
    }
}

impl<S: CacheExport> CacheExport for ConcurrentReference<'_, S> {
    fn write_verified(&mut self, object: &LogicalObject) -> ArtifactResult<()> {
        self.inner.write_verified(object)
    }
}

impl<S: CacheImport + CacheExport> crate::ExactMeshingDagExecutor for ConcurrentReference<'_, S> {
    fn concurrent_partitions(&self) -> u32 {
        self.concurrent
    }

    async fn execute_stage<'a>(
        &'a mut self,
        stage: &'a crate::PlannedMeshingStage,
        revision: ProgramRevision,
    ) -> Result<runmat_execution_runner::AttemptSuccess, crate::MeshingStageExecutionError> {
        let host = stage.host();
        self.stage_memory.push((
            host.workload.stage,
            host.workload.partition.kind,
            host.ceilings.maximum_memory_bytes,
        ));
        if self.refuse_shares && host.ceilings.maximum_memory_bytes < self.run_memory {
            return Err(crate::MeshingStageExecutionError::Failure(Box::new(
                MeshingFailure {
                    schema_version: runmat_meshing_core::MESHING_FAILURE_SCHEMA_VERSION,
                    category: MeshingFailureCategory::MemoryBudgetExceeded,
                    stage: host.workload.stage,
                    operation: host.workload.stage.operation(),
                    entity_ids: Vec::new(),
                    witnesses: Vec::new(),
                    request_values: Vec::new(),
                    achieved_values: Vec::new(),
                    accounting_error: None,
                    remediation: "increase the memory budget or reduce model complexity".into(),
                },
            )));
        }
        self.inner.execute_stage(stage, revision).await
    }
}

fn mesh_with(
    concurrent: u32,
    refuse_shares: bool,
) -> (
    crate::ExactMeshingDagRunResult,
    Vec<(MeshingStageKind, MeshingPartitionKind, u64)>,
) {
    let mut fixture = Fixture::with_exact_tetrahedron_curve_partition_order(ElementOrder::Tet10);
    let ceilings = runmat_meshing_core::MeshingExecutionCeilings::PORTABLE_DEFAULT;
    let policy = MeshingChunkPolicy {
        maximum_total_encoded_bytes: ceilings.maximum_artifact_bytes,
        ..chunk_policy(1_000_000)
    };
    let exact_root = root(&fixture.program.arguments[1]);
    let exact = import_exact_geometry_input(
        &fixture.store,
        fixture.host.geometry_document.clone().unwrap(),
        &exact_root,
        fixture.host.artifact_access.clone(),
        ObjectInventoryLimits::default(),
    )
    .unwrap();
    let request = fixture.host.resolved_request.clone();
    let access = fixture.host.artifact_access.clone();
    let cohort = fixture.host.stage_identity.capability_cohort.clone();
    let mut progress = Progress::default();
    let mut executor = ConcurrentReference {
        inner: crate::SerialExactMeshingExecutor {
            store: &mut fixture.store,
            kernel: &crate::MeshingKernelDispatcher::default(),
            cancellation: &NeverCancelled,
            progress: &mut progress,
            chunk_policy: policy,
            inventory_limits: ObjectInventoryLimits::default(),
        },
        concurrent,
        run_memory: ceilings.maximum_memory_bytes,
        refuse_shares,
        stage_memory: Vec::new(),
    };
    let result = crate::execute_exact_meshing_dag(
        crate::ExactMeshingDagRun {
            geometry: &exact,
            ceilings,
            request,
            artifact_access: access,
            capability_cohort: cohort,
            program_revision: revision(),
            preferred_edges_per_partition: 3,
            preferred_faces_per_partition: 1,
            inventory_limits: ObjectInventoryLimits::default(),
            evidence: crate::MeshingRunEvidenceContext {
                platform: runmat_meshing_core::PlatformBuildIdentity {
                    capability_cohort: "serial-exact-test".into(),
                    target_triple: "portable-test-host".into(),
                    build_digest: StableDigest::from_bytes(
                        *Digest::sha256(b"meshing-test-build").bytes(),
                    ),
                    exact_kernel_abi: Some("portable-exact-test".into()),
                },
                sizing: Vec::new(),
                cache_admission: runmat_meshing_core::CacheAdmissionDecision::Admitted,
            },
            named_regions: Default::default(),
        },
        &mut executor,
    )
    .unwrap();
    (result, executor.stage_memory)
}

// witness: FEA-MESH-EXECUTION-001/budgets_and_cancellation @
//   shared_infrastructure/canonical_mixed_topology/numerical_kernel; coverage: partial;
//   boundary: Partitions planned for four concurrent tasks each hold a quarter (or less) of
//   the run's memory ceiling; barriers hold all of it; the published mesh equals the serial one.
#[test]
fn concurrent_partitions_publish_the_serial_mesh_under_memory_shares() {
    let run_memory =
        runmat_meshing_core::MeshingExecutionCeilings::PORTABLE_DEFAULT.maximum_memory_bytes;
    let (serial, serial_memory) = mesh_with(1, false);
    let (concurrent, concurrent_memory) = mesh_with(4, false);
    assert_eq!(serial.artifact, concurrent.artifact);
    assert_eq!(
        serial.artifact.canonical_digest,
        concurrent.artifact.canonical_digest
    );
    assert!(serial_memory
        .iter()
        .all(|(_, _, memory)| *memory == run_memory));
    let mut shared = 0;
    for (stage, partition, memory) in &concurrent_memory {
        if *partition == MeshingPartitionKind::CanonicalEntityBatch {
            assert!(
                matches!(
                    stage,
                    MeshingStageKind::CurveMesh | MeshingStageKind::SurfaceMesh
                ),
                "{stage:?}"
            );
            assert!(
                *memory < run_memory && *memory >= run_memory / 4,
                "{memory}"
            );
            shared += 1;
        } else {
            assert_eq!(*memory, run_memory, "{stage:?} {partition:?}");
        }
    }
    assert!(shared >= 2, "{concurrent_memory:?}");
    assert!(
        concurrent_memory
            .iter()
            .any(|(stage, _, memory)| *stage == MeshingStageKind::SurfaceMesh
                && *memory < run_memory),
        "{concurrent_memory:?}"
    );
    concurrent.evidence.validate(&concurrent.artifact).unwrap();
}

// witness: FEA-MESH-EXECUTION-001/budgets_and_cancellation @
//   shared_infrastructure/canonical_mixed_topology/numerical_kernel; coverage: partial;
//   boundary: A partition that exceeds its memory share reruns its batch under the run's whole
//   memory ceiling instead of failing the run, and the mesh is unchanged.
#[test]
fn a_partition_over_its_memory_share_reruns_under_the_whole_ceiling() {
    let run_memory =
        runmat_meshing_core::MeshingExecutionCeilings::PORTABLE_DEFAULT.maximum_memory_bytes;
    let (serial, _) = mesh_with(1, false);
    let (retried, memory) = mesh_with(4, true);
    assert_eq!(serial.artifact, retried.artifact);
    assert!(memory.iter().any(|(_, _, memory)| *memory < run_memory));
    assert!(memory
        .iter()
        .filter(|(_, partition, _)| *partition == MeshingPartitionKind::CanonicalEntityBatch)
        .any(|(_, _, memory)| *memory == run_memory));
}
