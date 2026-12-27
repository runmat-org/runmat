use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use runmat_execution_transport_native::control::{
    DriverArtifactDownload, DriverBootstrap, DriverHeartbeat, DriverRunTransition,
    DriverWorkerAllocation, StoreDriverArtifact, StoredDriverArtifact,
};

use super::*;

/// A cluster that has a free machine `free_after` the first request, or never.
struct Cluster {
    begin: tokio::time::Instant,
    free_after: Option<Duration>,
    too_large: bool,
    /// The workers it has placed although it refuses the request.
    placed: Vec<DriverWorkerAllocation>,
    list: List,
    lists: AtomicUsize,
    requests: AtomicUsize,
}

enum List {
    Answers,
    Fails,
    Hangs,
}

impl Cluster {
    fn new(free_after: Option<Duration>) -> Self {
        Self {
            begin: tokio::time::Instant::now(),
            free_after,
            too_large: false,
            placed: Vec::new(),
            list: List::Answers,
            lists: AtomicUsize::new(0),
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

    async fn list_workers(&self, _: &DriverAuthority) -> TransportResult<DriverWorkerPool> {
        self.lists.fetch_add(1, Ordering::Relaxed);
        match self.list {
            List::Answers => {}
            List::Fails => return Err(TransportError::Unavailable("the network is down".into())),
            List::Hangs => std::future::pending().await,
        }
        let mut pool = workers(1, 1, resources());
        pool.workers = self.placed.clone();
        Ok(pool)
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
    first_workers(
        cluster,
        &authority(),
        1,
        &resources(),
        cancellation,
        patience,
    )
    .await
}

fn authority() -> DriverAuthority {
    DriverAuthority {
        server_url: "https://control.invalid".into(),
        run_id: "run".into(),
        org_id: crate::remote::test_ids::test_org_id(),
        project_id: "project".into(),
        allocation_lease_id: "allocation".into(),
        driver_lease_id: crate::remote::test_ids::test_driver_lease_id(1),
        fencing_token: 1,
        credential: "credential".into(),
    }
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
async fn a_run_takes_the_worker_it_got_when_another_finds_no_machine() {
    let mut cluster = Cluster::new(None);
    let mut placed = crate::remote::test_ids::worker_allocation("run", "first", 1, &resources());
    placed.state = "offered".into();
    cluster.placed = vec![placed.clone()];
    let pool = ask(&cluster, patience()).await.unwrap();
    assert_eq!(pool.workers.len(), 1);
    assert_eq!(cluster.begin.elapsed(), Duration::ZERO);

    // One that has ended is no worker of the run.
    placed.state = "released".into();
    cluster.placed = vec![placed];
    let error = ask(&cluster, Duration::from_secs(40)).await.unwrap_err();
    assert!(matches!(error, TransportError::NoFreeMachine));
}

#[tokio::test(start_paused = true)]
async fn without_a_list_the_refusal_stands() {
    for (list, longest) in [(List::Fails, 41), (List::Hangs, 51)] {
        let mut cluster = Cluster::new(None);
        cluster.list = list;
        let error = ask(&cluster, Duration::from_secs(40)).await.unwrap_err();
        assert!(matches!(error, TransportError::NoFreeMachine));
        let waited = cluster.begin.elapsed().as_secs();
        assert!((40..longest).contains(&waited), "{waited}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_cancelled_run_does_not_wait_for_the_list() {
    let mut cluster = Cluster::new(None);
    cluster.list = List::Hangs;
    let (cancel, cancellation) = watch::channel(false);
    let authority = authority();
    let resources = resources();
    let asked = first_workers(
        &cluster,
        &authority,
        1,
        &resources,
        cancellation,
        patience(),
    );
    let cancelled = async {
        tokio::time::sleep(Duration::from_secs(2)).await;
        cancel.send(true).unwrap();
    };
    let (answer, ()) = tokio::join!(asked, cancelled);
    assert!(matches!(answer, Err(TransportError::NoFreeMachine)));
    assert_eq!(cluster.begin.elapsed(), Duration::from_secs(2));
}

#[tokio::test(start_paused = true)]
async fn a_run_reads_the_list_of_a_full_cluster_every_few_seconds() {
    let cluster = Cluster::new(None);
    let (_cancel, cancellation) = watch::channel(false);
    let mut last_list = LastList::new(cancellation);
    for _ in 0..60 {
        request_workers(&cluster, &authority(), 0, 1, &resources(), &mut last_list)
            .await
            .unwrap_err();
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
    assert_eq!(cluster.requests.load(Ordering::Relaxed), 60);
    assert_eq!(cluster.lists.load(Ordering::Relaxed), 12);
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
