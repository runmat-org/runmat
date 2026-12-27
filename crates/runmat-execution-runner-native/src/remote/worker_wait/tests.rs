use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use runmat_execution_transport_native::control::{
    DriverArtifactDownload, DriverBootstrap, DriverHeartbeat, DriverRunTransition,
    StoreDriverArtifact, StoredDriverArtifact,
};

use super::*;

/// A cluster that has a free machine `free_after` the first request, or never.
struct Cluster {
    begin: tokio::time::Instant,
    free_after: Option<Duration>,
    too_large: bool,
    requests: AtomicUsize,
}

impl Cluster {
    fn new(free_after: Option<Duration>) -> Self {
        Self {
            begin: tokio::time::Instant::now(),
            free_after,
            too_large: false,
            requests: AtomicUsize::new(0),
        }
    }
}

#[async_trait]
impl DriverControlPlane for Cluster {
    async fn bootstrap(&self, _: &DriverAuthority) -> TransportResult<DriverBootstrap> {
        unreachable!()
    }

    async fn heartbeat(&self, _: &DriverAuthority, _: u64) -> TransportResult<DriverHeartbeat> {
        unreachable!()
    }

    async fn record_usage(&self, _: &DriverAuthority, _: u64) -> TransportResult<bool> {
        unreachable!()
    }

    async fn download(&self, _: &DriverArtifactDownload) -> TransportResult<Vec<u8>> {
        unreachable!()
    }

    async fn store_artifact(
        &self,
        _: &DriverAuthority,
        _: StoreDriverArtifact<'_>,
    ) -> TransportResult<StoredDriverArtifact> {
        unreachable!()
    }

    async fn transition(&self, _: &DriverAuthority, _: DriverRunTransition) -> TransportResult<()> {
        unreachable!()
    }

    async fn resize_workers(
        &self,
        _: &DriverAuthority,
        expected_generation: u64,
        desired_workers: u32,
        resources: ResourceRequest,
    ) -> TransportResult<DriverWorkerPool> {
        self.requests.fetch_add(1, Ordering::Relaxed);
        if self.too_large {
            return Err(TransportError::TooLarge);
        }
        match self.free_after {
            Some(wait) if self.begin.elapsed() >= wait => {
                Ok(workers(expected_generation + 1, desired_workers, resources))
            }
            _ => Err(TransportError::NoFreeMachine),
        }
    }
}

fn workers(generation: u64, desired: u32, resources: ResourceRequest) -> DriverWorkerPool {
    DriverWorkerPool {
        generation,
        desired_workers: desired,
        resources,
        workers: Vec::new(),
    }
}

fn resources() -> ResourceRequest {
    ResourceRequest {
        cpu_millicores: 1_000,
        memory_bytes: 1024,
        scratch_bytes: 1024,
        accelerators: Vec::new(),
        maximum_wall_millis: 60_000,
    }
}

async fn ask(cluster: &Cluster, patience: Duration) -> TransportResult<DriverWorkerPool> {
    let (_cancel, cancellation) = watch::channel(false);
    let authority = DriverAuthority {
        server_url: "https://control.invalid".into(),
        run_id: "run".into(),
        org_id: crate::remote::test_ids::test_org_id(),
        project_id: "project".into(),
        allocation_lease_id: "allocation".into(),
        driver_lease_id: crate::remote::test_ids::test_driver_lease_id(1),
        fencing_token: 1,
        credential: "credential".into(),
    };
    first_workers(cluster, &authority, 1, &resources(), cancellation, patience).await
}

#[tokio::test(start_paused = true)]
async fn a_run_waits_until_a_machine_is_free() {
    let cluster = Cluster::new(Some(Duration::from_secs(20)));
    let pool = ask(&cluster, patience()).await.unwrap();
    assert_eq!(pool.desired_workers, 1);
    let waited = cluster.begin.elapsed();
    assert!(waited >= Duration::from_secs(20) && waited <= Duration::from_secs(35));
    assert!(cluster.requests.load(Ordering::Relaxed) <= 7);
}

#[tokio::test(start_paused = true)]
async fn a_run_without_a_free_machine_ends_after_its_patience() {
    let cluster = Cluster::new(None);
    let error = ask(&cluster, Duration::from_secs(40)).await.unwrap_err();
    let waited = cluster.begin.elapsed();
    assert!(waited >= Duration::from_secs(40) && waited < Duration::from_secs(41));
    assert_eq!(
        refusal(&error).unwrap().to_string(),
        "The cluster had no free machine for this run's worker for about 10 minutes, so nothing was computed. Send the run again later."
    );
    assert!((9 * 60..=11 * 60).contains(&patience().as_secs()));
}

#[tokio::test(start_paused = true)]
async fn a_worker_that_fits_no_machine_ends_the_run_at_once() {
    let mut cluster = Cluster::new(None);
    cluster.too_large = true;
    let error = ask(&cluster, patience()).await.unwrap_err();
    assert_eq!(cluster.begin.elapsed(), Duration::ZERO);
    assert_eq!(cluster.requests.load(Ordering::Relaxed), 1);
    assert_eq!(
        refusal(&error).unwrap().to_string(),
        "No machine of this cluster is large enough for a worker of this run."
    );
}

#[test]
fn a_run_with_workers_goes_on_when_no_machine_is_free_for_another() {
    let present = workers(3, 2, resources());
    for refused in [TransportError::NoFreeMachine, TransportError::TooLarge] {
        assert_eq!(or_present(Err(refused), &present).unwrap().generation, 3);
    }
    assert!(or_present(Err(TransportError::StaleAuthority), &present).is_err());
}
