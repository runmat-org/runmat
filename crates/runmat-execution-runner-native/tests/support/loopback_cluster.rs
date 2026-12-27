//! QUIC loopback worker nodes with one connected pool, as a cluster run has them.
use std::collections::BTreeSet;
use std::net::{Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use rcgen::{generate_simple_self_signed, CertifiedKey};
use runmat_execution::resource::{Capability, ResourceInventory};
use runmat_execution_runner::{PoolSpec, WorkerSpec};
use runmat_execution_runner_native::{
    run_remote_meshing_worker_quic, QuicRemoteWorkerChannel, RemoteMeshingWorkerQuicRequest,
    RemotePoolDriver, RemoteWorkerChannelConfig, RemoteWorkerQuicRequest,
};
use runmat_execution_transport_native::frame::FrameLimits;
use runmat_execution_transport_native::overlay::{PinnedQuicEndpoint, QuicOverlayListener};

fn capabilities() -> BTreeSet<Capability> {
    let mut capabilities = runmat_analysis_execution::analysis_worker_capabilities(
        std::iter::empty(),
        std::iter::empty(),
        false,
    );
    capabilities.insert(Capability::ProcessIsolation);
    capabilities.extend(
        runmat_meshing_execution::exact_meshing_worker_capability_inventory(
            &[runmat_geometry_io::native_exact_kernel_abi().unwrap()],
            &runmat_meshing_core::production_algorithm_versions(),
            &[
                runmat_meshing_core::ElementOrder::Tet4,
                runmat_meshing_core::ElementOrder::Tet10,
            ],
            [runmat_execution_runner_native::native_meshing_capability_cohort().as_str()],
        )
        .unwrap(),
    );
    capabilities.insert(runmat_analysis_execution::geometry_provider_capability(
        &runmat_execution_runner_native::native_geometry_provider_profile().unwrap(),
    ));
    capabilities
}

/// Start `nodes` QUIC loopback worker nodes, connect one pool to all of them and run `body`.
pub async fn loopback_cluster<F, Fut, T>(
    nodes: u32,
    run_identity: &str,
    bundle: Vec<u8>,
    cpu_millicores_per_node: u32,
    memory_bytes_per_node: u64,
    body: F,
) -> T
where
    F: FnOnce(Arc<RemotePoolDriver>) -> Fut,
    Fut: std::future::Future<Output = T>,
{
    let CertifiedKey { cert, signing_key } =
        generate_simple_self_signed(vec!["runmat.execution".into()]).unwrap();
    let certificate_der = cert.der().to_vec();
    let signing_key_der = signing_key.serialize_der();
    let pool_id = runmat_execution::PoolId::derive(&[run_identity.as_bytes(), b"/pool"]);
    let inventory = ResourceInventory {
        cpu_millicores: cpu_millicores_per_node,
        memory_bytes: memory_bytes_per_node,
        scratch_bytes: memory_bytes_per_node,
        accelerators: Vec::new(),
        capabilities: capabilities(),
    };
    let run_key =
        runmat_execution_artifact::encryption::RunKeyMaterial::from_entropy([61; 32]).unwrap();
    let host = runmat_core::RunMatSession::with_options(false, false)
        .unwrap()
        .execution_host_inventory(runmat_execution::security::ExecutionTrustTier::CustomerTrusted)
        .unwrap();
    let mut servers = Vec::new();
    let mut endpoints = Vec::new();
    for node in 0..nodes {
        let listener = QuicOverlayListener::bind(
            SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
            vec![certificate_der.clone()],
            signing_key_der.clone(),
            FrameLimits::default(),
        )
        .unwrap();
        let authority = listener.local_addr().unwrap();
        let worker = WorkerSpec {
            host: host.clone(),
            id: runmat_execution::identity::WorkerId::derive(&[
                run_identity.as_bytes(),
                &node.to_le_bytes(),
            ]),
            pool_id,
            resources: inventory.clone(),
        };
        let session_id = [u8::try_from(node % 200).unwrap() + 1; 16];
        servers.push(Box::pin(run_remote_meshing_worker_quic(
            RemoteMeshingWorkerQuicRequest {
                worker: RemoteWorkerQuicRequest {
                    listener,
                    run_identity: run_identity.into(),
                    worker: worker.clone(),
                    driver_fence: 91,
                    session_id,
                    run_key: run_key.clone(),
                    limits: FrameLimits::default(),
                },
                kernel: Arc::new(
                    runmat_execution_runner_native::native_meshing_kernel_dispatcher(),
                ),
                meshing_limits: runmat_execution_runner_native::NativeMeshingHostLimits::default(),
            },
        )));
        endpoints.push((authority, worker, session_id));
    }
    let mut resource_limit = inventory.clone();
    resource_limit.cpu_millicores *= nodes;
    resource_limit.memory_bytes *= u64::from(nodes);
    resource_limit.scratch_bytes *= u64::from(nodes);
    let client = async {
        let pool = RemotePoolDriver::new_with_value_scope(
            runmat_execution::ExecutionScopeId::derive(&[run_identity.as_bytes(), b"/scope"]),
            PoolSpec {
                id: pool_id,
                min_workers: nodes,
                max_workers: nodes,
                max_in_flight: nodes,
                resource_limit,
            },
            91,
            bundle,
            run_identity,
        )
        .unwrap();
        for (node, (authority, worker, session_id)) in endpoints.into_iter().enumerate() {
            let channel = QuicRemoteWorkerChannel::connect(
                RemoteWorkerChannelConfig {
                    run_identity: run_identity.into(),
                    node_identity: format!("{run_identity}-node-{node}"),
                    worker,
                    driver_fence: 91,
                    session_id,
                    run_key: run_key.clone(),
                    limits: FrameLimits::default(),
                },
                &PinnedQuicEndpoint {
                    authority,
                    server_name: "runmat.execution".into(),
                    certificate_der: certificate_der.clone(),
                },
            )
            .await
            .unwrap();
            pool.add_worker(channel).await.unwrap();
        }
        // The main program's loop does the same: a case that waits for a cancelled task ends here.
        let ticks = async {
            loop {
                tokio::time::sleep(Duration::from_millis(250)).await;
                pool.tick().unwrap();
            }
        };
        tokio::select! {
            result = tokio::time::timeout(Duration::from_secs(3_600), body(Arc::clone(&pool))) => {
                result.expect("loopback cluster run timed out")
            }
            () = ticks => unreachable!("the ticks do not end"),
        }
    };
    // Worker servers are not Send; drive them on this task beside the client.
    let servers = futures::future::join_all(servers);
    tokio::select! {
        result = client => result,
        outcomes = servers => panic!("loopback worker nodes stopped early: {:?}", outcomes.into_iter().map(|outcome| outcome.err().map(|error| error.to_string())).collect::<Vec<_>>()),
    }
}
