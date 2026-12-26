use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use chrono::Utc;
use runmat_execution::security::{EndpointIdentitySigner, WorkerTreeRetirementEvidenceV1};
use runmat_execution_transport_native::control::{
    AllocationRole, ClockNodeHeartbeatResponseV1, NodeAllocation, NodeControlPlane, NodeHeartbeat,
    NodeInventory, ReconnectBackoff, RelayTicketFolder, RELAY_TICKET_FOLDER,
};
use runmat_execution_transport_native::{TransportError, TransportResult};
use runmat_process_host::ProcessSpawnEvidence;
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};

use super::clock_observer::{
    acknowledge as acknowledge_clocks, acknowledge_release_confirms, observe_ends, observe_starts,
    pending_ends, pending_release_confirms, pending_starts, DRIVER_FIRST,
};
use super::driver_watch::{self, UnresponsiveDriver};
use super::relay_tickets::RelayTickets;
use super::retirement::{self, PendingRetirementRecord};
use super::signal;
use crate::allocation::{
    fitting, forget_earlier_runs, prepare as prepare_sandbox, prepare_endpoint_identity,
    retired_encrypted_receipts, validate_active, validate_offer, AllocationLaunchContext,
    AllocationProcesses, DrainState, EarlierRuns, SystemProcesses, WorkerRetirementScope,
};
use crate::enrollment::{decode_secret, CredentialStore, NodeCredential, OwnedCredentialStore};
use crate::{inventory, own_state, AgentConfig, AgentError, AgentResult};

/// A server that is restarted answers again within this many attempts.
const DRIVER_REPORT_ATTEMPTS: u32 = 30;
/// A server that answers with a failure gets fewer, because the allocation is held meanwhile.
const FAILED_REPORT_ATTEMPTS: u32 = 3;
const DRIVER_REPORT_PAUSE: std::time::Duration = std::time::Duration::from_secs(10);

pub struct NodeAgentService {
    config: AgentConfig,
    control: Arc<dyn NodeControlPlane>,
    credential: NodeCredential,
    processes: AllocationProcesses,
    drain: DrainState,
    pending_release: BTreeMap<String, PendingRetirementRecord>,
    launched_worker_leases: BTreeMap<String, LaunchLedgerRecord>,
    /// Until then this node agent takes no work and does not report to the server.
    earlier_runs_ended: bool,
    earlier_runs: Box<dyn EarlierRuns>,
    /// How often the server has refused the release of an allocation.
    refused_releases: BTreeMap<String, u32>,
    /// Allocations whose start failed in a way that may have left a process behind.
    uncertain_starts: BTreeSet<String>,
    /// The last fault reported for each allocation, so that a lasting one is logged once.
    faults: BTreeMap<String, String>,
    relay_tickets: RelayTickets,
    /// Accepted allocations whose start data the server does not give out yet, and since when.
    awaited_starts: BTreeMap<String, Instant>,
    /// The inventory of the last full round.
    inventory: Option<NodeInventory>,
    /// Live process-generation observation domain; never restored from disk.
    clock_domain_nonce: [u8; 16],
    unresponsive_drivers: (
        UnboundedSender<UnresponsiveDriver>,
        UnboundedReceiver<UnresponsiveDriver>,
    ),
    /// Allocations whose driver this agent ended. Before their release the server decides about
    /// the run, should the lease of the driver have expired.
    unsettled_drivers: BTreeSet<String>,
    /// Allocations whose driver's end is being reported. The server closes a run without its
    /// reason when the allocation is given back, so the report goes first.
    reports_on_the_way: Arc<Mutex<BTreeSet<String>>>,
    // Declared last: process/state fields drop before the credential writer lease.
    store: OwnedCredentialStore,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct LaunchLedgerRecord {
    fencing_token: u64,
    certified_acknowledged: bool,
}

impl NodeAgentService {
    pub fn load(config: AgentConfig, control: Arc<dyn NodeControlPlane>) -> AgentResult<Self> {
        config.validate()?;
        let store = CredentialStore::new(&config.state_directory).claim()?;
        let credential = store.load()?;
        if crate::config::ServerEndpoint::parse(&config.server_url)? != credential.server_endpoint {
            return Err(AgentError::Configuration(
                "node credential belongs to a different Server endpoint".into(),
            ));
        }
        let pending_release = retirement::load(
            &config.state_directory,
            &credential,
            AgentConfig::RETAINED_ALLOCATIONS,
        )?;
        let ledger = config.state_directory.join(LAUNCH_LEDGER);
        let launched_worker_leases = own_state(&ledger, load_launch_ledger(&ledger))?;
        if launched_worker_leases
            .keys()
            .chain(pending_release.keys())
            .collect::<BTreeSet<_>>()
            .len()
            > AgentConfig::RETAINED_ALLOCATIONS
        {
            return Err(AgentError::AllocationRejected(
                "retained worker ownership exceeds node capacity".into(),
            ));
        }
        if config.maximum_allocations == Some(1) {
            eprintln!(
                "maximumAllocations is 1 in the settings of this node: a run that needs a worker \
                 beside its main program cannot run on this machine alone. To take as many as \
                 fit, run `runmat node service install` again, or remove that line"
            );
        }
        Ok(Self {
            control,
            store,
            credential,
            processes: AllocationProcesses::recorded_in(&config.state_directory),
            earlier_runs_ended: false,
            earlier_runs: Box::new(SystemProcesses),
            config,
            drain: DrainState::Accepting,
            pending_release,
            launched_worker_leases,
            uncertain_starts: BTreeSet::new(),
            refused_releases: BTreeMap::new(),
            faults: BTreeMap::new(),
            relay_tickets: RelayTickets::default(),
            awaited_starts: BTreeMap::new(),
            inventory: None,
            clock_domain_nonce: loop {
                let nonce: [u8; 16] = rand::random();
                if nonce.iter().any(|value| *value != 0) {
                    break nonce;
                }
            },
            unresponsive_drivers: unbounded_channel(),
            unsettled_drivers: BTreeSet::new(),
            reports_on_the_way: Arc::default(),
        })
    }

    /// Use `earlier_runs` to end what an earlier node agent left behind.
    pub fn with_earlier_runs(mut self, earlier_runs: Box<dyn EarlierRuns>) -> Self {
        self.earlier_runs = earlier_runs;
        self
    }

    pub async fn run(mut self, shutdown: tokio::sync::watch::Receiver<bool>) -> AgentResult<()> {
        let outcome = self.serve(shutdown).await;
        if outcome.is_err() {
            // Without the service no clock ends these runs, so they end with it.
            if let Err(error) = self.terminate_all().await {
                eprintln!("the runs of this node could not all be ended: {error}");
            }
            return outcome;
        }
        self.shutdown().await
    }

    async fn serve(&mut self, mut shutdown: tokio::sync::watch::Receiver<bool>) -> AgentResult<()> {
        let mut heartbeat_tick = tokio::time::interval(self.config.heartbeat_interval);
        heartbeat_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut resource_tick = tokio::time::interval(Duration::from_millis(500));
        resource_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut driver_tick = tokio::time::interval(DRIVER_TICK);
        driver_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut server_answers = false;
        let mut next_signal = Instant::now();
        // The clock of the running processes goes on while the server answers this one.
        let mut clock_round: Option<ClockRound> = None;
        let mut reconnect = reconnect_backoff(&self.config)?;
        loop {
            tokio::select! {
                changed = shutdown.changed() => {
                    if changed.is_err() || *shutdown.borrow() {
                        self.drain.begin();
                        break;
                    }
                }
                _ = heartbeat_tick.tick(), if clock_round.is_none() => {
                    if !self.earlier_runs_ended && !self.end_earlier_runs().await? {
                        continue;
                    }
                    match self.reconcile_once().await {
                        Ok(()) => {
                            server_answers = true;
                            reconnect.reset();
                            if self.awaits_start() {
                                heartbeat_tick
                                    .reset_after(START_RETRY.min(self.config.heartbeat_interval));
                            }
                        }
                        Err(AgentError::Transport(_)) => {
                            // Wait without holding up the clock of the running processes.
                            server_answers = false;
                            heartbeat_tick.reset_after(reconnect.next_delay());
                        }
                        Err(error) => return Err(error),
                    }
                    self.report_ended_drivers();
                }
                _ = driver_tick.tick(), if self.processes.active_count() > 0 => {
                    let drivers = self.processes.driver_clock_scopes();
                    let refused = observe_starts(&self.config.state_directory, &self.credential, &drivers)?;
                    for (allocation_id, error) in refused {
                        self.report_fault(&allocation_id, "its clock request was refused", &error);
                    }
                    self.answer_ticket_requests();
                    // While the server is silent, the heartbeat alone finds out when it is back.
                    if !server_answers
                        || clock_round.is_some()
                        || Instant::now() < next_signal
                    {
                        continue;
                    }
                    let signals = signal::take(&drivers);
                    if signals.workers {
                        // The full round looks for the ends of observations as well.
                        next_signal = Instant::now() + FULL_ROUND_PAUSE;
                        heartbeat_tick.reset_immediately();
                    } else if signals.clock_end {
                        next_signal = Instant::now() + CLOCK_ROUND_PAUSE;
                        clock_round = Some(self.start_clock_round(false)?);
                    }
                }
                answer = answer_of(&mut clock_round) => {
                    let sent_ends = clock_round.take().is_some_and(|round| round.sends_ends);
                    match self.finish_clock_round(answer, sent_ends) {
                        Ok(AfterClockRound::Nothing) => {}
                        Ok(AfterClockRound::SendEnds) => {
                            clock_round = Some(self.start_clock_round(true)?);
                        }
                        Ok(AfterClockRound::FullRound) => heartbeat_tick.reset_immediately(),
                        Err(AgentError::Transport(_)) => {
                            server_answers = false;
                            heartbeat_tick.reset_after(reconnect.next_delay());
                        }
                        Err(error) => return Err(error),
                    }
                }
                _ = resource_tick.tick() => {
                    self.end_overdue().await?;
                    self.end_unresponsive_drivers().await;
                    self.report_ended_drivers();
                }
            }
        }
        Ok(())
    }

    /// End what an earlier node agent left behind and return its allocations to the server, which
    /// could otherwise give their place away while they still run. Returns whether nothing is
    /// left; if something is, the next heartbeat tries again.
    async fn end_earlier_runs(&mut self) -> AgentResult<bool> {
        let state = &self.config.state_directory;
        let program = &self.config.runmat_executable;
        let (ended, failure) = self.earlier_runs.end(state, program).await?;
        let mut workers = false;
        for run in &ended {
            if run.driver {
                self.pending_release.insert(
                    run.allocation_id.clone(),
                    PendingRetirementRecord::Certified { evidence: None },
                );
            } else if let Some(record) = self.launched_worker_leases.get_mut(&run.allocation_id) {
                // The clock that a signed end needs was lost with the earlier node agent. So the
                // server keeps this worker until its time is over, but it is not started again.
                record.certified_acknowledged = true;
                workers = true;
                self.pending_release.remove(&run.allocation_id);
            }
        }
        if !ended.is_empty() {
            self.persist_pending_release()?;
        }
        if workers {
            self.persist_launch_ledger()?;
        }
        forget_earlier_runs(&self.config.state_directory, &ended)?;
        if let Some(error) = &failure {
            eprintln!(
                "this node takes no work, because a run of an earlier node agent does not end: \
                 {error}; the next attempt follows"
            );
        }
        self.earlier_runs_ended = failure.is_none();
        Ok(self.earlier_runs_ended)
    }

    /// Log a fault that concerns one allocation. The other runs of the node go on.
    fn report_fault(&mut self, allocation_id: &str, what: &str, error: &AgentError) {
        let mut fault = format!("{what}: {error}");
        let line = format!("allocation {allocation_id}: {fault}");
        // The free disk space differs each time, so other numbers alone are no new fault.
        fault.retain(|character| !character.is_ascii_digit());
        if self.faults.get(allocation_id) != Some(&fault) {
            eprintln!("{line}");
            self.faults.insert(allocation_id.to_owned(), fault);
        }
    }

    /// Tell the server about drivers that could not report their end, beside the clock of the
    /// other runs. Without a report the person waits for a run that nothing works on.
    fn report_ended_drivers(&mut self) {
        for ended in self.processes.take_ended_drivers() {
            let control = Arc::clone(&self.control);
            let on_the_way = Arc::clone(&self.reports_on_the_way);
            let allocation_id = ended.driver.allocation_lease_id.clone();
            on_the_way
                .lock()
                .expect("no holder of this lock panics")
                .insert(allocation_id.clone());
            tokio::spawn(async move {
                let mut attempt = 1;
                while let Err(error) = control
                    .report_driver_end(&ended.driver, &ended.reason, ended.after_start)
                    .await
                {
                    let attempts = match error {
                        TransportError::Unreachable(_) => DRIVER_REPORT_ATTEMPTS,
                        TransportError::Unavailable(_) => FAILED_REPORT_ATTEMPTS,
                        _ => 0,
                    };
                    if attempt >= attempts {
                        // Without its authority the driver has reported its end itself.
                        if error != TransportError::StaleAuthority {
                            eprintln!(
                                "allocation {}: the end of its driver ({}) could not be reported: {error}",
                                ended.driver.allocation_lease_id, ended.reason
                            );
                        }
                        break;
                    }
                    attempt += 1;
                    tokio::time::sleep(DRIVER_REPORT_PAUSE).await;
                }
                on_the_way
                    .lock()
                    .expect("no holder of this lock panics")
                    .remove(&allocation_id);
            });
        }
    }

    /// An end that fails is tried again at the next tick. It must not stop the other runs.
    async fn end_unresponsive_drivers(&mut self) {
        let mut again = Vec::new();
        while let Ok(driver) = self.unresponsive_drivers.1.try_recv() {
            if let Err(error) = self.end_unresponsive_driver(&driver).await {
                eprintln!(
                    "allocation {}: its processes could not be ended: {error}",
                    driver.allocation_id
                );
                again.push(driver);
            }
        }
        for driver in again {
            // The receiver lives as long as this service.
            let _ = self.unresponsive_drivers.0.send(driver);
        }
    }

    async fn end_unresponsive_driver(&mut self, driver: &UnresponsiveDriver) -> AgentResult<()> {
        let state_directory = &self.config.state_directory;
        let maximum_allocations = AgentConfig::RETAINED_ALLOCATIONS;
        let pending_release = &mut self.pending_release;
        let mut prepare = |allocation_id: &str, scope: Option<&WorkerRetirementScope>| {
            retirement::prepare(
                state_directory,
                maximum_allocations,
                pending_release,
                allocation_id,
                scope,
            )
        };
        let reason = if driver.cancelled {
            "its run was cancelled and it did not end by itself"
        } else {
            "it no longer answers the server"
        };
        let ended = self
            .processes
            .end_driver(
                &driver.allocation_id,
                driver.fencing_token,
                reason,
                &mut prepare,
            )
            .await?;
        if ended {
            self.unsettled_drivers.insert(driver.allocation_id.clone());
            self.record_retired(vec![(driver.allocation_id.clone(), None)])?;
        }
        Ok(())
    }

    /// Give workers whose connection has ended a ticket for the next one.
    fn answer_ticket_requests(&mut self) {
        let Some(heartbeat) = self
            .inventory
            .clone()
            .and_then(|inventory| self.heartbeat(inventory).ok())
        else {
            return;
        };
        let (control, credential, processes) = (&self.control, &self.credential, &self.processes);
        let faults = self.relay_tickets.answer(
            |id| processes.contains(id),
            |allocation| {
                let (control, heartbeat) = (Arc::clone(control), heartbeat.clone());
                async move { control.worker_bootstrap(&heartbeat, &allocation).await }
            },
            |allocation, bootstrap| {
                let now_millis = Utc::now().timestamp_millis();
                validate_worker_bootstrap(credential, allocation, bootstrap, now_millis)
            },
        );
        for (allocation_id, error) in faults {
            self.report_fault(
                &allocation_id,
                "its worker got no ticket for a new connection",
                &error,
            );
        }
    }

    async fn end_overdue(&mut self) -> AgentResult<()> {
        let state_directory = &self.config.state_directory;
        let maximum_allocations = AgentConfig::RETAINED_ALLOCATIONS;
        let pending_release = &mut self.pending_release;
        let mut prepare = |allocation_id: &str, scope: Option<&WorkerRetirementScope>| {
            retirement::prepare(
                state_directory,
                maximum_allocations,
                pending_release,
                allocation_id,
                scope,
            )
        };
        let retired = self
            .processes
            .enforce_local_limits(Utc::now().timestamp_millis(), &mut prepare)
            .await?;
        self.record_retired(retired)
    }

    async fn terminate_all(&mut self) -> AgentResult<()> {
        let state_directory = &self.config.state_directory;
        let maximum_allocations = AgentConfig::RETAINED_ALLOCATIONS;
        let pending_release = &mut self.pending_release;
        let mut prepare = |allocation_id: &str, scope: Option<&WorkerRetirementScope>| {
            retirement::prepare(
                state_directory,
                maximum_allocations,
                pending_release,
                allocation_id,
                scope,
            )
        };
        let outcome = self.processes.terminate_all(&mut prepare).await;
        let (retired, failure) = match outcome {
            Ok(retired) => (retired, None),
            // The runs that did end are on record all the same.
            Err(error) => (
                self.processes.reap_finished(&mut prepare).await?,
                Some(error),
            ),
        };
        self.record_retired(retired)?;
        failure.map_or(Ok(()), Err)
    }

    /// Whether the server is expected to give out the start data of an allocation soon.
    fn awaits_start(&self) -> bool {
        self.awaited_starts
            .iter()
            .any(|(id, since)| !self.processes.contains(id) && since.elapsed() < START_EXPECTED)
    }

    /// Ask the server for the ends of clock observations that it demands, and send those that are
    /// signed. Allocations are left to the full round.
    fn start_clock_round(&self, sends_ends: bool) -> AgentResult<ClockRound> {
        let inventory = match &self.inventory {
            Some(inventory) => inventory.clone(),
            None => inventory::collect(self.config.trust_tier)?,
        };
        let heartbeat = self.heartbeat(inventory)?;
        let ends = pending_ends(&self.config.state_directory)?;
        let control = Arc::clone(&self.control);
        let answer = tokio::spawn(async move {
            control
                .clock_heartbeat(heartbeat, Vec::new(), ends, Vec::new())
                .await
        });
        Ok(ClockRound { answer, sends_ends })
    }

    fn finish_clock_round(
        &mut self,
        answer: TransportResult<ClockNodeHeartbeatResponseV1>,
        sent_ends: bool,
    ) -> AgentResult<AfterClockRound> {
        let answer = answer?;
        self.accept_clock_answer(&answer)?;
        if !matches!(answer.node.state.as_str(), "active" | "draining") {
            return Ok(AfterClockRound::FullRound);
        }
        self.sign_demanded_ends(&answer)?;
        // Demands that come with the answer to the ends have a signal of their own.
        if answer.demands.is_empty() || sent_ends {
            return Ok(AfterClockRound::Nothing);
        }
        Ok(AfterClockRound::SendEnds)
    }

    fn sign_demanded_ends(&self, answer: &ClockNodeHeartbeatResponseV1) -> AgentResult<()> {
        observe_ends(
            &self.config.state_directory,
            &self.credential,
            self.clock_domain_nonce,
            &answer.demands,
        )
    }

    /// Take over what the server has confirmed.
    fn accept_clock_answer(
        &mut self,
        clock_response: &ClockNodeHeartbeatResponseV1,
    ) -> AgentResult<()> {
        let status = &clock_response.node;
        if status.credential_epoch != self.credential.credential_epoch {
            return Err(TransportError::StaleAuthority.into());
        }
        acknowledge_clocks(
            &self.config.state_directory,
            &clock_response.acked_start_ids,
            &clock_response.acked_end_ids,
        )?;
        acknowledge_release_confirms(
            &self.config.state_directory,
            &clock_response.acked_release_confirm_ids,
        )?;
        if self.credential.lease_epoch != status.lease_epoch {
            self.credential.lease_epoch = status.lease_epoch;
            self.store.store(&self.credential)?;
        }
        Ok(())
    }

    pub async fn reconcile_once(&mut self) -> AgentResult<()> {
        let inventory = inventory::collect(self.config.trust_tier)?;
        self.inventory = Some(inventory.clone());
        let heartbeat = self.heartbeat(inventory.clone())?;
        let mut clock_response = self
            .control
            .clock_heartbeat(
                heartbeat.clone(),
                pending_starts(&self.config.state_directory, DRIVER_FIRST)?,
                pending_ends(&self.config.state_directory)?,
                pending_release_confirms(&self.config.state_directory, DRIVER_FIRST)?,
            )
            .await?;
        self.accept_clock_answer(&clock_response)?;
        let status = &clock_response.node;
        if status.state == "draining" {
            self.drain.begin();
        } else if status.state != "active" {
            self.terminate_all().await?;
            return Err(AgentError::AllocationRejected(format!(
                "node state {} cannot run allocations",
                status.state
            )));
        }
        self.sign_demanded_ends(&clock_response)?;
        if !clock_response.demands.is_empty() {
            // The driver waits for the signed ends, so they do not wait for the next heartbeat.
            clock_response = self
                .control
                .clock_heartbeat(
                    heartbeat.clone(),
                    Vec::new(),
                    pending_ends(&self.config.state_directory)?,
                    Vec::new(),
                )
                .await?;
            self.accept_clock_answer(&clock_response)?;
        }
        let allocations = self.control.allocations(&heartbeat).await?;
        self.processes.forget_starts(&allocations)?;
        let listed = |id: &str| allocations.iter().any(|lease| lease.id == id);
        self.uncertain_starts.retain(|id| listed(id));
        self.awaited_starts.retain(|id, _| listed(id));
        self.faults
            .retain(|id, _| self.processes.contains(id) || listed(id));
        // A certified release ACK does not make a stale desired snapshot safe
        // to relaunch. Retain the single-launch tombstone until a subsequent
        // authoritative listing actually excludes the old lease.
        let before = self.launched_worker_leases.len();
        self.launched_worker_leases.retain(|id, record| {
            !record.certified_acknowledged
                || self.processes.contains(id)
                || self.pending_release.contains_key(id)
                || allocations
                    .iter()
                    .any(|lease| lease.id == *id && lease.fencing_token == record.fencing_token)
        });
        if self.launched_worker_leases.len() != before {
            self.persist_launch_ledger()?;
        }
        let now_millis = Utc::now().timestamp_millis();
        let state_directory = &self.config.state_directory;
        let maximum_allocations = AgentConfig::RETAINED_ALLOCATIONS;
        let pending_release = &mut self.pending_release;
        let mut prepare = |allocation_id: &str, scope: Option<&WorkerRetirementScope>| {
            retirement::prepare(
                state_directory,
                maximum_allocations,
                pending_release,
                allocation_id,
                scope,
            )
        };
        let stale = self
            .processes
            .fence_stale(&allocations, now_millis, &mut prepare)
            .await?;
        self.record_retired(stale)?;
        let mut released_this_pass = BTreeSet::new();
        let state_directory = &self.config.state_directory;
        let maximum_allocations = AgentConfig::RETAINED_ALLOCATIONS;
        let pending_release = &mut self.pending_release;
        let mut prepare = |allocation_id: &str, scope: Option<&WorkerRetirementScope>| {
            retirement::prepare(
                state_directory,
                maximum_allocations,
                pending_release,
                allocation_id,
                scope,
            )
        };
        let finished = self.processes.reap_finished(&mut prepare).await?;
        self.record_retired(finished)?;
        self.report_ended_drivers();
        let pending = self.pending_release.clone();
        for (allocation_id, pending) in pending {
            let PendingRetirementRecord::Certified { evidence } = pending else {
                // A restart between durable intent and certified retirement
                // cannot recreate the old monotonic clock domain. Retain the
                // original ownership and capacity fail-closed.
                continue;
            };
            let allocation = allocations
                .iter()
                .find(|allocation| allocation.id == allocation_id);
            let released = match (allocation, evidence.as_ref()) {
                (Some(allocation), Some(evidence)) => {
                    self.control
                        .release_retired_worker(&heartbeat, allocation, evidence)
                        .await
                }
                (None, Some(evidence)) => {
                    // The signed evidence carries the original lease and
                    // fencing authority, so a certified retry does not depend
                    // on the lease remaining in the active listing.
                    self.control
                        .release_retired_worker_evidence(&heartbeat, evidence)
                        .await
                }
                (Some(allocation), None) => {
                    let on_the_way = self.reports_on_the_way.lock();
                    if on_the_way
                        .expect("no holder of this lock panics")
                        .contains(&allocation_id)
                    {
                        // Given back in the next pass.
                        continue;
                    }
                    if self.unsettled_drivers.contains(&allocation_id) {
                        // The server settles a run whose driver lease has expired only when it is
                        // asked for a new one. It refuses that for every run that has an end.
                        match self.control.driver_bootstrap(&heartbeat, allocation).await {
                            Ok(driver) => {
                                let reason = "driver-unresponsive";
                                let reported =
                                    self.control.report_driver_end(&driver, reason, true).await;
                                if let Err(error) = reported {
                                    eprintln!(
                                        "allocation {allocation_id}: its end could not be reported: {error}"
                                    );
                                }
                            }
                            // Asked again in the next pass, before the release.
                            Err(
                                TransportError::Unavailable(_) | TransportError::Unreachable(_),
                            ) => continue,
                            Err(_) => {}
                        }
                        self.unsettled_drivers.remove(&allocation_id);
                    }
                    self.control.release(&heartbeat, allocation).await
                }
                (None, None) => {
                    // Ordinary driver release has no certified worker record.
                    // Authoritative absence is its terminal release state.
                    Ok(())
                }
            };
            if let Err(error) = released.map_err(AgentError::from) {
                if concerns_the_node(&error) {
                    return Err(error);
                }
                self.report_fault(&allocation_id, "its release was refused", &error);
                let refusals = self.refused_releases.entry(allocation_id.clone());
                let refusals = *refusals.and_modify(|count| *count += 1).or_insert(1);
                if allocation.is_some() || refusals < MAXIMUM_REFUSED_RELEASES {
                    // The record stays, and its release is tried again with the next heartbeat.
                    continue;
                }
                // The server has taken the allocation back by itself and wants nothing more.
                eprintln!(
                    "allocation {allocation_id}: the server does not list it any more and has \
                     refused its release {refusals} times, so the node agent forgets it"
                );
            }
            self.refused_releases.remove(&allocation_id);
            released_this_pass.insert(allocation_id.clone());
            if let Some(evidence) = &evidence {
                if let Err(error) =
                    cleanup_retired_attempt_journal(&self.config.state_directory, &allocation_id)
                {
                    self.report_fault(&allocation_id, "its journal was not removed", &error);
                }
                if let Some(record) = self.launched_worker_leases.get_mut(&allocation_id) {
                    if record.fencing_token == evidence.allocation_fencing_token {
                        record.certified_acknowledged = true;
                    }
                }
                self.persist_launch_ledger()?;
            }
            self.pending_release.remove(&allocation_id);
            self.persist_pending_release()?;
            // Keep the launch tombstone through this and any stale listing;
            // only an observed post-ACK absence above removes it.
        }
        if self.drain != DrainState::Accepting {
            return self
                .finish_drain(&heartbeat, clock_response.open_observer_count)
                .await;
        }
        // A run that could not be ended yet holds its place, also when the server has taken its
        // allocation back.
        let known = allocations
            .iter()
            .filter(|allocation| !released_this_pass.contains(&allocation.id))
            .chain(self.processes.allocations())
            .cloned()
            .collect::<Vec<_>>();
        let (allocations, refused) = fitting(
            &known,
            |allocation| {
                self.processes.contains(&allocation.id)
                    || self.launched_worker_leases.contains_key(&allocation.id)
                    || self.pending_release.contains_key(&allocation.id)
                    || self.uncertain_starts.contains(&allocation.id)
            },
            &inventory,
            now_millis,
        );
        for (allocation, error) in refused {
            self.report_fault(&allocation.id, "it does not fit this node", &error);
            self.give_back(&heartbeat, allocation, &error).await?;
        }
        // An accepted allocation takes its place before it is started.
        let limit = self.config.allocation_limit();
        let room = limit.saturating_sub(self.occupied_allocation_slots());
        let (mut allocations, offered): (Vec<_>, Vec<_>) = allocations
            .into_iter()
            .partition(|allocation| allocation.state == "active");
        allocations.extend(offered);
        for allocation in allocations.split_off(room.min(allocations.len())) {
            let error = AgentError::NoRoom(format!(
                "the settings of this node allow at most {limit} at a time. To take as many as \
                 fit, run `runmat node service install` again, or remove the line \
                 maximumAllocations from the settings file"
            ));
            self.report_fault(&allocation.id, "it is one too many", &error);
            self.give_back(&heartbeat, allocation, &error).await?;
        }
        for &allocation in &allocations {
            if allocation.state != "active" {
                continue;
            }
            let spawn_evidence = ProcessSpawnEvidence::default();
            let launched = self
                .launch(
                    allocation,
                    &heartbeat,
                    &inventory,
                    now_millis,
                    &spawn_evidence,
                )
                .await;
            if let Err(error) = launched {
                if concerns_the_node(&error) {
                    return Err(error);
                }
                self.awaited_starts.remove(&allocation.id);
                self.report_fault(&allocation.id, "it was not started", &error);
                if spawn_evidence.is_unverified() {
                    // Something of it may be running, so it is neither returned nor started again.
                    self.uncertain_starts.insert(allocation.id.clone());
                } else {
                    self.give_back(&heartbeat, allocation, &error).await?;
                }
            }
        }
        for allocation in allocations {
            if allocation.state != "offered" {
                continue;
            }
            let accepted = self
                .accept(allocation, &heartbeat, &inventory, now_millis)
                .await;
            if let Err(error) = accepted {
                if concerns_the_node(&error) {
                    return Err(error);
                }
                self.report_fault(&allocation.id, "it was not accepted", &error);
                self.give_back(&heartbeat, allocation, &error).await?;
            } else {
                self.await_start(allocation);
            }
        }
        Ok(())
    }

    /// Return an allocation of which nothing was started, so that the server closes its run or
    /// places it elsewhere. If the server itself refused the request, there is nothing to return.
    /// The server keeps an active worker until its time is over: it asks for the signed end of
    /// a process there never was. That worker is tried again with the next heartbeat.
    async fn give_back(
        &mut self,
        heartbeat: &NodeHeartbeat,
        allocation: &NodeAllocation,
        reason: &AgentError,
    ) -> AgentResult<()> {
        let refused_by_server = matches!(reason, AgentError::Transport(_));
        let active_worker =
            allocation.role == AllocationRole::Worker && allocation.state == "active";
        if refused_by_server || active_worker {
            return Ok(());
        }
        let released = match reason {
            AgentError::NoRoom(_) => self.control.release_full(heartbeat, allocation).await,
            _ => self.control.release(heartbeat, allocation).await,
        };
        match released {
            Ok(()) => Ok(()),
            Err(error) => {
                let error = AgentError::from(error);
                if concerns_the_node(&error) {
                    return Err(error);
                }
                self.report_fault(&allocation.id, "it was not given back", &error);
                Ok(())
            }
        }
    }

    fn await_start(&mut self, allocation: &NodeAllocation) {
        self.awaited_starts
            .entry(allocation.id.clone())
            .or_insert_with(Instant::now);
    }

    /// Start the process of one active allocation.
    async fn launch(
        &mut self,
        allocation: &NodeAllocation,
        heartbeat: &NodeHeartbeat,
        inventory: &NodeInventory,
        now_millis: i64,
        spawn_evidence: &ProcessSpawnEvidence,
    ) -> AgentResult<()> {
        validate_active(allocation, inventory, now_millis)?;
        let sandbox = prepare_sandbox(&self.config.state_directory, allocation, inventory)?;
        let launch = match allocation.role {
            AllocationRole::Driver => {
                let bootstrap = match self.control.driver_bootstrap(heartbeat, allocation).await {
                    Ok(bootstrap) => bootstrap,
                    Err(TransportError::NotReady) => {
                        self.await_start(allocation);
                        return Ok(());
                    }
                    Err(error) => return Err(error.into()),
                };
                validate_driver_bootstrap(&self.credential, allocation, &bootstrap, now_millis)?;
                let launched = self
                    .processes
                    .launch_driver(
                        AllocationLaunchContext {
                            runmat_executable: &self.config.runmat_executable,
                            allocation,
                            sandbox: &sandbox,
                            server_url: &self.config.server_url,
                            clock_domain_nonce: self.clock_domain_nonce,
                        },
                        &bootstrap,
                        &self.credential.identity_fingerprint,
                        spawn_evidence,
                    )
                    .await;
                if launched.is_ok() {
                    driver_watch::watch(
                        Arc::clone(&self.control),
                        bootstrap,
                        allocation.fencing_token,
                        self.unresponsive_drivers.0.clone(),
                    );
                }
                launched
            }
            AllocationRole::Worker => {
                if self.launched_worker_leases.contains_key(&allocation.id) {
                    // A previous agent generation may still own this tree.
                    // An unchanged grant cannot be relaunched from list presence.
                    return Ok(());
                }
                let bootstrap = match self.control.worker_bootstrap(heartbeat, allocation).await {
                    Ok(bootstrap) => bootstrap,
                    Err(TransportError::NotReady) => {
                        self.await_start(allocation);
                        return Ok(());
                    }
                    Err(error) => return Err(error.into()),
                };
                validate_worker_bootstrap(&self.credential, allocation, &bootstrap, now_millis)?;
                self.launched_worker_leases.insert(
                    allocation.id.clone(),
                    LaunchLedgerRecord {
                        fencing_token: allocation.fencing_token,
                        certified_acknowledged: false,
                    },
                );
                self.persist_launch_ledger()?;
                let launched = self
                    .processes
                    .launch_worker(
                        AllocationLaunchContext {
                            runmat_executable: &self.config.runmat_executable,
                            allocation,
                            sandbox: &sandbox,
                            server_url: &self.config.server_url,
                            clock_domain_nonce: self.clock_domain_nonce,
                        },
                        &bootstrap,
                        &inventory.host,
                        spawn_evidence,
                    )
                    .await;
                if launched.is_ok() {
                    self.relay_tickets.watch(
                        allocation,
                        RelayTicketFolder::new(sandbox.root.join(RELAY_TICKET_FOLDER)),
                    );
                }
                launched
            }
        };
        if let Err(error) = launch {
            if allocation.role == AllocationRole::Worker && !spawn_evidence.is_unverified() {
                self.launched_worker_leases.remove(&allocation.id);
                self.persist_launch_ledger()?;
            }
            return Err(error);
        }
        Ok(())
    }

    /// Accept one offered allocation.
    async fn accept(
        &self,
        allocation: &NodeAllocation,
        heartbeat: &NodeHeartbeat,
        inventory: &NodeInventory,
        now_millis: i64,
    ) -> AgentResult<()> {
        validate_offer(allocation, inventory, now_millis)?;
        let sandbox = prepare_sandbox(&self.config.state_directory, allocation, inventory)?;
        let evidence = prepare_endpoint_identity(
            &self.credential,
            allocation,
            &sandbox,
            self.config.trust_tier,
            u64::try_from(now_millis).map_err(|_| {
                AgentError::AllocationRejected("system clock predates Unix epoch".into())
            })?,
        )?;
        self.control
            .publish_endpoint_identity(heartbeat, allocation, evidence)
            .await?;
        self.control.accept(heartbeat, allocation).await?;
        Ok(())
    }

    pub async fn rotate_credential(&mut self) -> AgentResult<()> {
        let heartbeat = self.heartbeat(inventory::collect(self.config.trust_tier)?)?;
        crate::enrollment::rotate(
            Arc::clone(&self.control),
            &mut self.store,
            &mut self.credential,
            heartbeat,
        )
        .await
    }

    fn heartbeat(
        &self,
        inventory: runmat_execution_transport_native::control::NodeInventory,
    ) -> AgentResult<NodeHeartbeat> {
        Ok(super::heartbeat_for(
            &self.credential,
            inventory,
            self.config.heartbeat_ttl.as_secs(),
        ))
    }

    async fn finish_drain(
        &mut self,
        heartbeat: &NodeHeartbeat,
        open_observers: u32,
    ) -> AgentResult<()> {
        if open_observers == 0
            && self
                .drain
                .complete_if_idle(self.occupied_allocation_slots())
        {
            self.control.complete_drain(heartbeat).await?;
        }
        Ok(())
    }

    fn record_retired(
        &mut self,
        retired: Vec<(String, Option<WorkerRetirementScope>)>,
    ) -> AgentResult<()> {
        if retired.is_empty() {
            return Ok(());
        }
        let signer =
            EndpointIdentitySigner::from_secret(decode_secret(&self.credential.identity_secret)?)
                .map_err(|error| AgentError::UnsafeCredential(error.to_string()))?;
        let mut next = self.pending_release.clone();
        let mut committed = Vec::with_capacity(retired.len());
        for (allocation_id, scope) in retired {
            let mut original_scope = scope.clone();
            if let Some(original_scope) = &mut original_scope {
                original_scope.retired_monotonic = None;
                original_scope.retired_at_unix_millis = 0;
            }
            match next.get(&allocation_id) {
                Some(PendingRetirementRecord::Retiring { scope: retained })
                    if retained == &original_scope => {}
                _ => {
                    return Err(AgentError::AllocationRejected(
                        "retired process differs from its durable original owner".into(),
                    ));
                }
            }
            let evidence = match scope
                .map(|scope| self.retirement_evidence(&signer, scope))
                .transpose()
            {
                Ok(evidence) => evidence,
                Err(error) => {
                    // The entry stays, so its capacity stays taken and this is tried again.
                    self.report_fault(&allocation_id, "its end could not be certified", &error);
                    continue;
                }
            };
            committed.push(allocation_id.clone());
            next.insert(
                allocation_id,
                PendingRetirementRecord::Certified { evidence },
            );
        }
        if committed.is_empty() {
            return Ok(());
        }
        retirement::persist(
            &self.config.state_directory,
            AgentConfig::RETAINED_ALLOCATIONS,
            &next,
        )?;
        self.pending_release = next;
        self.processes.commit_retired(&committed)?;
        Ok(())
    }

    fn retirement_evidence(
        &self,
        signer: &EndpointIdentitySigner,
        scope: WorkerRetirementScope,
    ) -> AgentResult<WorkerTreeRetirementEvidenceV1> {
        let encrypted_attempt_receipts = retired_encrypted_receipts(&scope)?;
        let retired = scope.retired_monotonic.ok_or_else(|| {
            AgentError::AllocationRejected("retired worker lacks node clock observation".into())
        })?;
        let mut evidence = WorkerTreeRetirementEvidenceV1 {
            schema_version: 1,
            org_id: self.credential.org_id.clone(),
            cluster_id: self.credential.cluster_id.clone(),
            node_id: self.credential.node_id.clone(),
            run_id: scope.run_id,
            allocation_lease_id: scope.allocation_lease_id,
            allocation_fencing_token: scope.allocation_fencing_token,
            driver_fencing_token: scope.driver_fencing_token,
            process_id: scope.process_id,
            process_launch_nonce: scope.process_launch_nonce,
            retired_at_unix_millis: scope.retired_at_unix_millis,
            clock_domain_nonce: scope.clock_domain_nonce,
            retired_monotonic_ticks: retired.ticks,
            ticks_per_second: retired.ticks_per_second,
            encrypted_attempt_receipts,
            identity_public_key: self.credential.identity_public_key.clone(),
            identity_fingerprint: self.credential.identity_fingerprint.clone(),
            signature: Vec::new(),
        };
        signer
            .sign_worker_tree_retirement(&mut evidence)
            .map_err(|error| AgentError::UnsafeCredential(error.to_string()))?;
        Ok(evidence)
    }

    fn persist_pending_release(&self) -> AgentResult<()> {
        retirement::persist(
            &self.config.state_directory,
            AgentConfig::RETAINED_ALLOCATIONS,
            &self.pending_release,
        )
    }

    fn occupied_allocation_slots(&self) -> usize {
        let retained = self
            .launched_worker_leases
            .keys()
            .filter(|id| !self.processes.contains(id))
            .count();
        let pending_other = self
            .pending_release
            .keys()
            .chain(&self.uncertain_starts)
            .filter(|id| {
                !self.processes.contains(id) && !self.launched_worker_leases.contains_key(*id)
            })
            .count();
        self.processes.active_count() + retained + pending_other
    }

    fn persist_launch_ledger(&self) -> AgentResult<()> {
        let path = self.config.state_directory.join(LAUNCH_LEDGER);
        own_state(&path, self.write_launch_ledger(&path))
    }

    fn write_launch_ledger(&self, path: &std::path::Path) -> AgentResult<()> {
        let temporary = self.config.state_directory.join(format!(
            ".launched-worker-leases-{}.tmp",
            rand::random::<u64>()
        ));
        let bytes = serde_json::to_vec(&self.launched_worker_leases)?;
        #[cfg(unix)]
        {
            use std::io::Write as _;
            use std::os::unix::fs::OpenOptionsExt as _;
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&temporary)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
        }
        #[cfg(not(unix))]
        {
            use std::io::Write as _;
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
        }
        runmat_process_host::durable_file::publish_synced_file(&temporary, path)?;
        Ok(())
    }

    async fn shutdown(&mut self) -> AgentResult<()> {
        let deadline = tokio::time::Instant::now() + self.config.drain_timeout;
        while self.processes.active_count() > 0 && tokio::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(100)).await;
            self.end_overdue().await?;
        }
        self.terminate_all().await?;
        self.drain.begin();
        Ok(())
    }
}

/// The waits between the attempts while the server does not answer.
fn reconnect_backoff(config: &AgentConfig) -> AgentResult<ReconnectBackoff> {
    let longest = config
        .heartbeat_ttl
        .saturating_sub(config.heartbeat_interval);
    Ok(ReconnectBackoff::new(config.heartbeat_interval, longest)?)
}

/// A heartbeat for the clock observations alone. The service goes on while the server answers.
struct ClockRound {
    answer: tokio::task::JoinHandle<TransportResult<ClockNodeHeartbeatResponseV1>>,
    /// Whether this is the second heartbeat of the round, with the ends that the first demanded.
    sends_ends: bool,
}

enum AfterClockRound {
    Nothing,
    SendEnds,
    FullRound,
}

/// The answer to the round under way. Without one this waits forever.
async fn answer_of(
    round: &mut Option<ClockRound>,
) -> TransportResult<ClockNodeHeartbeatResponseV1> {
    match round {
        Some(round) => (&mut round.answer)
            .await
            .unwrap_or_else(|error| Err(TransportError::Unavailable(error.to_string()))),
        None => std::future::pending().await,
    }
}

/// Whether an error met at one allocation affects all: the server did not answer or no longer
/// accepts this node, or the node agent cannot use its own state.
fn concerns_the_node(error: &AgentError) -> bool {
    matches!(
        error,
        AgentError::Transport(TransportError::Unavailable(_) | TransportError::StaleAuthority)
            | AgentError::OwnState(..)
    )
}

fn cleanup_retired_attempt_journal(
    state_directory: &std::path::Path,
    allocation_id: &str,
) -> AgentResult<()> {
    if !allocation_id
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return Err(AgentError::AllocationRejected(
            "retired allocation id is unsafe for journal cleanup".into(),
        ));
    }
    let path = state_directory
        .join("allocations")
        .join(allocation_id)
        .join("attempt-journal");
    let metadata = match std::fs::symlink_metadata(&path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    if !metadata.file_type().is_dir() {
        return Err(AgentError::AllocationRejected(
            "retired attempt journal is not an owned directory".into(),
        ));
    }
    for entry in std::fs::read_dir(&path)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            return Err(AgentError::AllocationRejected(
                "retired attempt journal contains a non-file".into(),
            ));
        }
        std::fs::remove_file(entry.path())?;
    }
    std::fs::remove_dir(path)?;
    Ok(())
}

/// How often the release of an allocation that the server does not list any more is tried. An
/// error of the server can pass, so the first refusal does not count as its answer.
const MAXIMUM_REFUSED_RELEASES: u32 = 5;

/// How often the clock requests and signals of the drivers are looked at.
const DRIVER_TICK: Duration = Duration::from_millis(100);

/// The least time from a round that a driver asked for to the next one, for the whole node.
const CLOCK_ROUND_PAUSE: Duration = Duration::from_millis(250);
const FULL_ROUND_PAUSE: Duration = Duration::from_secs(1);

/// How soon the server is asked again for the start data of an accepted allocation, and how long
/// it is expected to have it soon. After that the normal heartbeat asks.
const START_RETRY: Duration = Duration::from_secs(1);
const START_EXPECTED: Duration = Duration::from_secs(60);

/// The workers this node has started, so that none is started twice.
const LAUNCH_LEDGER: &str = "launched-worker-leases.json";

fn load_launch_ledger(path: &std::path::Path) -> AgentResult<BTreeMap<String, LaunchLedgerRecord>> {
    match std::fs::read(path) {
        Ok(bytes) => {
            if bytes.len() > 1024 * 1024 {
                return Err(AgentError::AllocationRejected(
                    "launch ledger exceeds bounded capacity".into(),
                ));
            }
            Ok(serde_json::from_slice(&bytes)?)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(BTreeMap::new()),
        Err(error) => Err(AgentError::Io(error)),
    }
}

fn validate_worker_bootstrap(
    credential: &NodeCredential,
    allocation: &runmat_execution_transport_native::control::NodeAllocation,
    bootstrap: &runmat_execution_transport_native::control::WorkerBootstrapCredential,
    now_millis: i64,
) -> AgentResult<()> {
    if allocation.role != AllocationRole::Worker
        || bootstrap.org_id != credential.org_id
        || bootstrap.run_id != allocation.run_id
        || bootstrap.project_id != allocation.project_id
        || bootstrap.allocation_lease_id != allocation.id
        || bootstrap.allocation_fencing_token != allocation.fencing_token
        || bootstrap.driver_fencing_token == 0
        || bootstrap.endpoint_fingerprint.len() != 64
        || bootstrap.run_key_envelope.is_empty()
        || bootstrap.relay_path.is_empty()
        || bootstrap.relay_protocol != "runmat-worker-relay-v1"
        || bootstrap.relay_ticket.is_empty()
        || bootstrap.expires_at_millis <= now_millis
    {
        return Err(AgentError::AllocationRejected(
            "worker bootstrap authority does not match its allocation".into(),
        ));
    }
    Ok(())
}

fn validate_driver_bootstrap(
    credential: &NodeCredential,
    allocation: &runmat_execution_transport_native::control::NodeAllocation,
    bootstrap: &runmat_execution_transport_native::control::DriverBootstrapCredential,
    now_millis: i64,
) -> AgentResult<()> {
    if bootstrap.org_id != credential.org_id
        || bootstrap.run_id != allocation.run_id
        || bootstrap.project_id != allocation.project_id
        || bootstrap.allocation_lease_id != allocation.id
        || bootstrap.fencing_token == 0
        || bootstrap.credential.is_empty()
        || bootstrap.credential.len() > 256
        || bootstrap.expires_at_millis <= now_millis
    {
        return Err(AgentError::AllocationRejected(
            "driver bootstrap authority does not match its allocation".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_silent_server_is_asked_ever_less_often() {
        let mut backoff = reconnect_backoff(&AgentConfig {
            state_directory: "/state".into(),
            server_url: "https://api.runmat.com".into(),
            runmat_executable: "/runmat".into(),
            heartbeat_interval: AgentConfig::DEFAULT_HEARTBEAT_INTERVAL,
            heartbeat_ttl: AgentConfig::DEFAULT_HEARTBEAT_TTL,
            drain_timeout: AgentConfig::DEFAULT_DRAIN_TIMEOUT,
            maximum_allocations: None,
            trust_tier: runmat_execution::security::ExecutionTrustTier::CustomerTrusted,
        })
        .unwrap();
        let waits = std::array::from_fn(|_| backoff.next_delay().as_secs());
        // Four more questions in two minutes, not one every 5 seconds.
        assert_eq!(waits, [5, 10, 20, 40, 55, 55]);
    }
}
