//! Server-leased FEA admission for cluster drivers.
//! Local runs are admitted offline by the runtime (`LocalFeaRunAdmission`); only a cluster driver
//! holds a RunMat Server simulation lease. Each admitted root owns its transport thread.
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::Mutex;

use runmat_runtime::analysis::fea_run_admission::{
    local_fea_run_budget, FeaRunAdmission, FeaRunBudget, FeaRunDenied, FeaRunKind, FeaRunOutcome,
    FeaRunPermit, FeaRunRequest, FeaRunSite, FeaRunUsage,
};
use runmat_server_client::ids::{ExecutionDriverLeaseId, OrgId};
use runmat_server_client::simulation::*;
use runmat_simulation_usage::{MeasurementVersion, OperationCount};

/// How often the driver has renewed its own lease. It grows with every renewal.
pub type DriverRenewals = tokio::sync::watch::Receiver<u64>;

pub struct NativeFeaAdmission {
    driver: DriverLeaseAuthority,
}

#[derive(Clone)]
struct DriverLeaseAuthority {
    server: String,
    org: OrgId,
    lease: ExecutionDriverLeaseId,
    fencing_token: u64,
    credential: String,
    renewals: Option<DriverRenewals>,
}

impl NativeFeaAdmission {
    /// Trusted cluster driver authority. No personal token, organization discovery,
    /// or credential/config file is consulted on this route.
    pub fn for_driver(
        server: &str,
        org: OrgId,
        lease: ExecutionDriverLeaseId,
        fencing_token: u64,
        credential: &str,
    ) -> Result<Self, FeaRunDenied> {
        SimulationLeaseClient::for_driver(server, lease.clone(), fencing_token, credential)
            .map_err(denial)?;
        Ok(Self {
            driver: DriverLeaseAuthority {
                server: server.to_owned(),
                org,
                lease,
                fencing_token,
                credential: credential.to_owned(),
                renewals: None,
            },
        })
    }

    /// Let simulations see the renewals of the driver's lease. The server renews a simulation
    /// only for a driver whose own lease is valid. After an outage a simulation therefore waits
    /// for the driver, and the first answer after that counts, a refusal as well.
    pub fn with_driver_renewals(mut self, renewals: DriverRenewals) -> Self {
        self.driver.renewals = Some(renewals);
        self
    }
}

type Reply<T> = SyncSender<Result<T, FeaRunDenied>>;
enum Command {
    Heartbeat(ReportSimulationUsage, Reply<FeaRunBudget>),
    Settle(SettleSimulationLease, Reply<()>),
}
struct Permit {
    commands: Mutex<tokio::sync::mpsc::Sender<Command>>,
    initial: FeaRunBudget,
    measurement_version: MeasurementVersion,
    /// Highest grant observed from a server reply, for sizing the next request.
    granted: AtomicU64,
}

impl Permit {
    fn report(
        &self,
        value: &FeaRunUsage,
        target: Option<OperationCount>,
    ) -> Result<FeaRunBudget, FeaRunDenied> {
        let budget = self.request(|reply| {
            Command::Heartbeat(
                ReportSimulationUsage {
                    measurement_version: self.measurement_version.clone(),
                    used_ops: value.completed_ops,
                    grant_target_ops: target,
                    other_detail: None,
                },
                reply,
            )
        })?;
        // Replies can complete before their callers publish this observation.
        // Keep the cumulative grant monotonic across concurrent heartbeat and
        // renewal callers even if an older caller resumes last.
        self.granted
            .fetch_max(budget.granted_ops.operations(), Ordering::AcqRel);
        Ok(budget)
    }
    /// The server adds what it can toward an absolute target within the
    /// budget and allowance; ask ahead by the shared doubling law.
    fn grant_target(&self, required: OperationCount) -> OperationCount {
        runmat_simulation_usage::grant_target(
            required,
            OperationCount::from_operations(self.granted.load(Ordering::Acquire)),
            self.initial.budget_ops,
        )
    }
    fn request<T>(&self, command: impl FnOnce(Reply<T>) -> Command) -> Result<T, FeaRunDenied> {
        // One exchange owns the bounded command slot until its reply arrives.
        // The synchronous host may run inside Tokio, so blocking_send is unsuitable.
        let commands = self
            .commands
            .lock()
            .map_err(|_| FeaRunDenied::ServerUnreachable)?;
        let (reply, result) = mpsc::sync_channel(1);
        commands
            .try_send(command(reply))
            .map_err(|_| FeaRunDenied::ServerUnreachable)?;
        let result = result.recv().map_err(|_| FeaRunDenied::ServerUnreachable)?;
        drop(commands);
        result
    }
}

fn denial(error: SimulationLeaseError) -> FeaRunDenied {
    if unauthorized(&error) {
        return FeaRunDenied::SignInRequired;
    }
    match error {
        SimulationLeaseError::Rejected {
            code: SimulationErrorCode::AllowanceUsed,
            details,
            ..
        } => FeaRunDenied::AllowanceUsed {
            refills_at_unix_seconds: details.refills_at.map(|date| date.timestamp()),
        },
        SimulationLeaseError::Rejected {
            code: SimulationErrorCode::AllowanceUnpublished,
            ..
        } => FeaRunDenied::AllowanceUnpublished,
        SimulationLeaseError::Rejected {
            code: SimulationErrorCode::BudgetExceedsAvailable,
            details,
            ..
        } => FeaRunDenied::BudgetUnavailable {
            available_ops: details.available_ops,
        },
        SimulationLeaseError::Rejected {
            code: SimulationErrorCode::LeaseNotFound,
            ..
        } => FeaRunDenied::LeaseExpired,
        SimulationLeaseError::Rejected {
            code: SimulationErrorCode::Forbidden,
            ..
        } => FeaRunDenied::OrganizationForbidden,
        SimulationLeaseError::Transport(_) => FeaRunDenied::ServerUnreachable,
        _ => FeaRunDenied::LicenseInvalid,
    }
}
fn budget(
    cap: OperationCount,
    granted: OperationCount,
    expiry: chrono::DateTime<chrono::Utc>,
    interval: u64,
) -> Result<FeaRunBudget, FeaRunDenied> {
    let expires_at_unix_millis =
        u64::try_from(expiry.timestamp_millis()).map_err(|_| FeaRunDenied::LicenseInvalid)?;
    let heartbeat_millis = interval
        .checked_mul(1000)
        .filter(|value| *value > 0 && *value <= 120_000)
        .ok_or(FeaRunDenied::LicenseInvalid)?;
    let mut budget = FeaRunBudget {
        budget_ops: cap,
        granted_ops: granted,
        expires_at_unix_millis,
        heartbeat_millis,
    };
    budget.validate()?;
    // The server's expiry only says how long it waits for the next report, so it must not end a
    // solve while the server is away. Refusals, cancellation and the end of the cluster
    // allocation end it; the cluster host adds that last limit.
    budget.expires_at_unix_millis = local_fea_run_budget().expires_at_unix_millis;
    Ok(budget)
}
impl FeaRunAdmission for NativeFeaAdmission {
    fn site(&self) -> FeaRunSite {
        FeaRunSite::Dispatched
    }
    fn admit(&self, request: &FeaRunRequest) -> Result<Box<dyn FeaRunPermit>, FeaRunDenied> {
        request.validate()?;
        if request.site != FeaRunSite::Dispatched {
            return Err(FeaRunDenied::LicenseInvalid);
        }
        let request = request.clone();
        let measurement_version = request.measurement_version.clone();
        let driver = self.driver.clone();
        let (ready, initial) = mpsc::sync_channel(1);
        let (commands, receiver) = tokio::sync::mpsc::channel(1);
        // This runtime is owned and driven on a fresh OS thread, never the
        // caller's Tokio lane. A synchronous FEA root can safely await replies.
        std::thread::Builder::new()
            .name("runmat-fea-lease".into())
            .spawn(move || {
                let runtime = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(runtime) => runtime,
                    Err(_) => {
                        let _ = ready.send(Err(FeaRunDenied::ServerUnreachable));
                        return;
                    }
                };
                runtime.block_on(async move {
                    let opened = open(driver, request).await;
                    let (session, lease, initial) = match opened {
                        Ok(value) => value,
                        Err(error) => {
                            let _ = ready.send(Err(error));
                            return;
                        }
                    };
                    if ready.send(Ok(initial)).is_err() {
                        return;
                    }
                    serve(session, lease, initial, receiver).await;
                });
            })
            .map_err(|_| FeaRunDenied::ServerUnreachable)?;
        let initial = initial
            .recv()
            .map_err(|_| FeaRunDenied::ServerUnreachable)??;
        Ok(Box::new(Permit {
            commands: Mutex::new(commands),
            granted: AtomicU64::new(initial.granted_ops.operations()),
            initial,
            measurement_version,
        }))
    }
}

/// Serve the permit's commands until it settles. Keeping the reactor running between requests
/// lets idle connections observe peer closure before the next heartbeat uses the pool.
async fn serve(
    mut session: LeaseSession,
    mut lease: SimulationLease,
    mut held: FeaRunBudget,
    mut receiver: tokio::sync::mpsc::Receiver<Command>,
) {
    while let Some(command) = receiver.recv().await {
        match command {
            Command::Heartbeat(usage, reply) => {
                // More operations need an answer. A plain report doesn't: the solve goes on.
                let result = if usage.grant_target_ops.is_some() {
                    session.usage(&mut lease, &usage).await
                } else {
                    session.report(&mut lease, held, &usage).await
                };
                if let Ok(budget) = &result {
                    held = *budget;
                }
                let _ = reply.send(result);
            }
            Command::Settle(request, reply) => {
                let result = session.settle(&lease, &request).await;
                let _ = reply.send(result);
                break;
            }
        }
    }
}

/// A failed lease exchange: the denial the run reports, and whether the server was only
/// unreachable (transport failure or 5xx), so the outage policy may try again.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Failure {
    denied: FeaRunDenied,
    transient: bool,
}
impl From<FeaRunDenied> for Failure {
    fn from(denied: FeaRunDenied) -> Self {
        Self {
            denied,
            transient: false,
        }
    }
}
impl From<Failure> for FeaRunDenied {
    fn from(failure: Failure) -> Self {
        failure.denied
    }
}
impl From<SimulationLeaseError> for Failure {
    fn from(error: SimulationLeaseError) -> Self {
        Self {
            transient: error.is_transient(),
            denied: denial(error),
        }
    }
}

/// One lease's server client, authenticated by the driver's run-scoped credential. That
/// credential never changes during the run.
struct LeaseSession {
    client: SimulationLeaseClient,
    renewals: Option<DriverRenewals>,
    /// The server didn't answer the last report. Holds the driver's renewals at that time.
    away: Option<u64>,
}

/// One lease request through the session's client. Evaluates to `Result<_, Failure>`.
macro_rules! with_current_token {
    ($session:expr, |$client:ident| $call:expr) => {
        async {
            let $client = &$session.client;
            $call.await.map_err(Failure::from)
        }
        .await
    };
}

/// A renewal or settlement under the shared outage policy: while the server is unreachable
/// the request is resent with backoff inside the lease's outage window, then the original
/// denial is returned. Usage and settlement carry absolute totals, and the server accepts an
/// equal total again (and replays a settlement), so a resent request never counts twice.
macro_rules! through_outage {
    ($operation:literal, $lease:expr, $session:expr, |$client:ident| $call:expr) => {{
        let mut clock = runmat_server_client::lease_retry::LeaseRetry::for_lease(
            std::time::Duration::from_secs($lease.heartbeat_seconds),
            $lease.expires_at,
        )
        .begin($operation);
        let mut last_denial = None;
        loop {
            let remaining = clock.remaining();
            if remaining.is_zero() {
                // Settlement of an expired lease still needs its initial request.
                // A zero outage window disables retries, not durable settlement.
                if clock.attempts() == 1 && last_denial.is_none() {
                    break with_current_token!($session, |$client| $call)
                        .map_err(FeaRunDenied::from);
                }
                break Err(last_denial.unwrap_or(FeaRunDenied::ServerUnreachable));
            }
            match tokio::time::timeout(remaining, async {
                with_current_token!($session, |$client| $call)
            })
            .await
            {
                Err(_) => break Err(last_denial.unwrap_or(FeaRunDenied::ServerUnreachable)),
                Ok(Err(failure)) if failure.transient => {
                    if !clock.retry(&failure.denied).await {
                        break Err(failure.denied);
                    }
                    last_denial = Some(failure.denied);
                }
                Ok(other) => {
                    if other.is_ok() {
                        clock.recovered();
                    }
                    break other.map_err(FeaRunDenied::from);
                }
            }
        }
    }};
}

impl LeaseSession {
    fn driver(driver: &DriverLeaseAuthority) -> Result<Self, FeaRunDenied> {
        Ok(Self {
            client: SimulationLeaseClient::for_driver(
                &driver.server,
                driver.lease.clone(),
                driver.fencing_token,
                &driver.credential,
            )
            .map_err(denial)?,
            renewals: driver.renewals.clone(),
            away: None,
        })
    }

    fn driver_renewals(&self) -> u64 {
        self.renewals.as_ref().map_or(0, |count| *count.borrow())
    }

    /// Report the use of a running solve. While the server can't be reached the run keeps the
    /// budget it holds, and the next report tries again with the total. A refusal ends the run.
    async fn report(
        &mut self,
        lease: &mut SimulationLease,
        held: FeaRunBudget,
        usage: &ReportSimulationUsage,
    ) -> Result<FeaRunBudget, FeaRunDenied> {
        if let (Some(seen), Some(_)) = (self.away, &self.renewals) {
            if self.driver_renewals() == seen {
                return Ok(held);
            }
        }
        let answer = with_current_token!(self, |client| client.usage(&lease.lease_id, usage));
        match answer {
            Ok(hold) => {
                self.away = None;
                hold_budget(lease, &hold)
            }
            Err(failure) if failure.transient => {
                self.away = Some(self.driver_renewals());
                Ok(held)
            }
            Err(failure) => Err(failure.denied),
        }
    }

    async fn usage(
        &mut self,
        lease: &mut SimulationLease,
        usage: &ReportSimulationUsage,
    ) -> Result<FeaRunBudget, FeaRunDenied> {
        let hold = through_outage!("simulation usage", lease, self, |client| client
            .usage(&lease.lease_id, usage))?;
        hold_budget(lease, &hold)
    }

    async fn settle(
        &mut self,
        lease: &SimulationLease,
        request: &SettleSimulationLease,
    ) -> Result<(), FeaRunDenied> {
        // The result waits for this. While the server is known to be away, ask only once.
        if self.away.is_some() {
            return with_current_token!(self, |client| client.settle(&lease.lease_id, request))
                .map(|_| ())
                .map_err(FeaRunDenied::from);
        }
        through_outage!("simulation settle", lease, self, |client| client
            .settle(&lease.lease_id, request))
        .map(|_| ())
    }
}

/// Take over what the server answered to a report.
fn hold_budget(
    lease: &mut SimulationLease,
    hold: &SimulationGrant,
) -> Result<FeaRunBudget, FeaRunDenied> {
    lease.expires_at = hold.expires_at;
    budget(
        hold.budget_ops,
        hold.granted_ops,
        hold.expires_at,
        lease.heartbeat_seconds,
    )
}

fn unauthorized(error: &SimulationLeaseError) -> bool {
    matches!(
        error,
        SimulationLeaseError::Rejected { status: 401, .. }
            | SimulationLeaseError::Rejected {
                code: SimulationErrorCode::SignInRequired,
                ..
            }
    )
}

async fn open(
    driver: DriverLeaseAuthority,
    request: FeaRunRequest,
) -> Result<(LeaseSession, SimulationLease, FeaRunBudget), FeaRunDenied> {
    let session = LeaseSession::driver(&driver)?;
    let org = driver.org;
    let start = StartSimulationLease {
        run_id: runmat_server_client::ids::SimulationRunId::parse(&request.run_id)
            .map_err(|_| FeaRunDenied::LicenseInvalid)?,
        attempt: 1,
        measurement_version: request.measurement_version,
        runmat_version: env!("CARGO_PKG_VERSION").to_owned(),
        kind: match request.kind {
            FeaRunKind::Meshing => SimulationKind::Meshing,
            FeaRunKind::Solve => SimulationKind::Solve,
            FeaRunKind::MeshAndSolve => SimulationKind::MeshAndSolve,
        },
        study_identity: request
            .study_identity
            .parse()
            .map_err(|_| FeaRunDenied::LicenseInvalid)?,
        client: SimulationClientKind::Cluster,
        estimate_ops: request.estimate_ops,
        budget_ops: None,
        initial_grant_ops: None,
    };
    let lease = with_current_token!(session, |client| client.start(&org, &start))?;
    let initial = budget(
        lease.budget_ops,
        lease.granted_ops,
        lease.expires_at,
        lease.heartbeat_seconds,
    )?;
    Ok((session, lease, initial))
}

impl FeaRunPermit for Permit {
    fn budget(&self) -> FeaRunBudget {
        self.initial
    }
    fn heartbeat(&self, value: &FeaRunUsage) -> Result<FeaRunBudget, FeaRunDenied> {
        self.report(value, None)
    }
    fn request_grant(
        &self,
        value: &FeaRunUsage,
        required: OperationCount,
    ) -> Result<FeaRunBudget, FeaRunDenied> {
        self.report(value, Some(self.grant_target(required)))
    }
    fn settle(
        self: Box<Self>,
        outcome: FeaRunOutcome,
        value: &FeaRunUsage,
    ) -> Result<(), FeaRunDenied> {
        let outcome = match outcome {
            FeaRunOutcome::Completed => SimulationOutcome::Completed,
            FeaRunOutcome::Cancelled => SimulationOutcome::Cancelled,
            FeaRunOutcome::Failed => SimulationOutcome::Failed,
        };
        self.request(|reply| {
            Command::Settle(
                SettleSimulationLease {
                    outcome,
                    measurement_version: self.measurement_version.clone(),
                    used_ops: value.completed_ops,
                    other_detail: None,
                },
                reply,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_execution::resource::ResourceUsage;
    use runmat_simulation_usage::CompletedUsage;
    fn ops(value: u64) -> OperationCount {
        OperationCount::from_operations(value)
    }
    #[test]
    fn fixed_cap_partial_grant_and_expiry_preserve_operation_units() {
        let expiry = chrono::Utc::now() + chrono::Duration::seconds(60);
        let admitted = budget(ops(100), ops(1), expiry, 30).unwrap();
        assert_eq!(admitted.budget_ops, ops(100));
        assert_eq!(admitted.granted_ops, ops(1));
        assert_eq!(admitted.heartbeat_millis, 30_000);
        assert!(budget(ops(0), ops(0), expiry, 30).is_err());
        assert!(budget(ops(1), ops(2), expiry, 30).is_err());
        assert!(budget(ops(1), ops(1), expiry, 0).is_err());
    }

    #[test]
    fn a_refused_organization_is_reported_as_such_and_not_as_stale_authorization() {
        let rejected = |status, code| SimulationLeaseError::Rejected {
            status,
            code,
            message: None,
            details: SimulationErrorDetails::default(),
        };
        assert_eq!(
            denial(rejected(403, SimulationErrorCode::Forbidden)),
            FeaRunDenied::OrganizationForbidden
        );
        assert_eq!(
            FeaRunDenied::OrganizationForbidden.error_code(),
            "RM.FEA.OrganizationForbidden"
        );
        assert!(FeaRunDenied::OrganizationForbidden
            .to_string()
            .contains("--org"));
        // A sign-in the server no longer accepts still asks for `runmat login`.
        assert_eq!(
            denial(rejected(401, SimulationErrorCode::SignInRequired)),
            FeaRunDenied::SignInRequired
        );
    }

    #[test]
    fn grant_requests_ask_ahead_by_the_current_grant_within_the_budget() {
        let expiry = chrono::Utc::now() + chrono::Duration::seconds(60);
        let initial = budget(ops(10_000), ops(100), expiry, 30).unwrap();
        let (commands, _receiver) = tokio::sync::mpsc::channel(1);
        let permit = Permit {
            commands: Mutex::new(commands),
            granted: AtomicU64::new(initial.granted_ops.operations()),
            initial,
            measurement_version: MeasurementVersion::reference_v1(),
        };
        assert_eq!(permit.grant_target(ops(80)), ops(80));
        assert_eq!(permit.grant_target(ops(110)), ops(210));
        assert_eq!(permit.grant_target(ops(1_000)), ops(1_900));
        permit.granted.store(6_000, Ordering::Release);
        assert_eq!(permit.grant_target(ops(6_010)), ops(10_000));
        permit.granted.store(10_000, Ordering::Release);
        assert_eq!(permit.grant_target(ops(10_000)), ops(10_000));
        permit.granted.store(0, Ordering::Release);
        let mut renewals = 0;
        for element in 1..=60u64 {
            let required = element * 10;
            if required > permit.granted.load(Ordering::Acquire) {
                let target = permit.grant_target(ops(required));
                permit.granted.store(target.operations(), Ordering::Release);
                renewals += 1;
            }
        }
        assert!(renewals <= 7, "{renewals} renewals for 60 elements");
    }

    #[test]
    fn an_unreachable_server_is_reported_as_such() {
        assert_eq!(
            denial(SimulationLeaseError::Transport(
                runmat_server_client::ServerLeaseTransportError::ServerStatus(503)
            )),
            FeaRunDenied::ServerUnreachable
        );
    }

    #[test]
    fn a_driver_host_admits_only_dispatched_roots() {
        let host = NativeFeaAdmission::for_driver(
            "http://127.0.0.1:9",
            OrgId::from_uuid(uuid::Uuid::from_u128(1)),
            ExecutionDriverLeaseId::from_uuid(uuid::Uuid::from_u128(5)),
            1,
            "driver-credential",
        )
        .unwrap();
        assert_eq!(host.site(), FeaRunSite::Dispatched);
        let local = FeaRunRequest::local(
            FeaRunKind::Solve,
            1000,
            runmat_execution::Digest::sha256(b"local-root-on-driver"),
        )
        .unwrap();
        // A local root never takes a server lease; the driver refuses it before any transport.
        assert!(matches!(
            host.admit(&local),
            Err(FeaRunDenied::LicenseInvalid)
        ));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn synchronous_permit_reply_does_not_depend_on_the_callers_tokio_lane() {
        let initial = budget(
            ops(100),
            ops(100),
            chrono::Utc::now() + chrono::Duration::seconds(60),
            30,
        )
        .unwrap();
        let (commands, mut receiver) = tokio::sync::mpsc::channel(1);
        let owner = std::thread::spawn(move || {
            let Command::Heartbeat(usage, reply) = receiver.blocking_recv().unwrap() else {
                panic!("expected pre-batch grant request")
            };
            assert_eq!(usage.grant_target_ops, Some(ops(75)));
            assert_eq!(usage.used_ops.solve, ops(3));
            reply.send(Ok(initial)).unwrap();
            let Command::Heartbeat(usage, reply) = receiver.blocking_recv().unwrap() else {
                panic!("expected heartbeat")
            };
            assert_eq!(usage.grant_target_ops, None);
            assert_eq!(usage.used_ops.solve, ops(3));
            reply.send(Err(FeaRunDenied::LeaseExpired)).unwrap();
            let Command::Settle(request, reply) = receiver.blocking_recv().unwrap() else {
                panic!("expected own-run cancellation settlement")
            };
            assert_eq!(request.outcome, SimulationOutcome::Cancelled);
            assert_eq!(request.used_ops.solve, ops(3));
            reply.send(Ok(())).unwrap();
        });
        let permit = Box::new(Permit {
            commands: Mutex::new(commands),
            granted: AtomicU64::new(initial.granted_ops.operations()),
            initial,
            measurement_version: MeasurementVersion::reference_v1(),
        });
        let usage = FeaRunUsage {
            completed_ops: CompletedUsage {
                solve: ops(3),
                ..Default::default()
            },
            resources: ResourceUsage {
                cpu_core_millis: 2,
                wall_millis: 1,
                ..Default::default()
            },
        };
        assert_eq!(permit.request_grant(&usage, ops(75)).unwrap(), initial);
        assert_eq!(permit.heartbeat(&usage), Err(FeaRunDenied::LeaseExpired));
        permit.settle(FeaRunOutcome::Cancelled, &usage).unwrap();
        owner.join().unwrap();
    }
}

#[cfg(test)]
mod outage_tests;
