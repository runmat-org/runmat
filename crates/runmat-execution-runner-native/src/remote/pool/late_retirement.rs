//! A worker's answer stays the answer when the proof that its attempt is over comes late.
//! Until that proof arrives the worker gets no new work. The wait has an end: a worker that
//! doesn't prove it in time, or proves something else, is lost.
use super::{RemotePoolDriver, WorkerRouteIdentity};
use crate::remote::RemoteWorkerChannel;
use crate::{NativeExecutionError, NativeExecutionResult};
use runmat_execution::identity::{AttemptId, WorkerId};
use runmat_execution_runner::pool::WorkerLifecycle;
use runmat_execution_runner::{AttemptReport, AttemptRequest, DriverAction, DriverCommand};
use std::collections::BTreeSet;
use std::sync::{Arc, Weak};
use std::time::Duration;

const FIRST_QUERY_INTERVAL: Duration = Duration::from_millis(10);
const LONGEST_QUERY_INTERVAL: Duration = Duration::from_secs(1);
/// As long as one answer of a worker may take on the network.
pub(super) const LATE_RETIREMENT_WAIT: Duration = Duration::from_secs(60);

/// Answered attempts of one worker whose end isn't proven yet.
#[derive(Default)]
pub(super) struct HeldWorker {
    attempts: BTreeSet<AttemptId>,
    /// Why the wait ended without a proof. The worker is lost and can't come back.
    given_up: Option<String>,
}

impl HeldWorker {
    pub(super) fn is_awaited(&self) -> bool {
        self.given_up.is_none()
    }
}

/// A finished result or the program's own error. Losses and cancellations answer nothing.
pub(super) fn is_answer(report: &AttemptReport) -> bool {
    matches!(
        report,
        AttemptReport::Succeeded { .. }
            | AttemptReport::Failed { .. }
            | AttemptReport::RuntimeFailed { .. }
    )
}

impl RemotePoolDriver {
    /// Stop new work for the worker before its answer releases the attempt's capacity.
    /// False when the attempt is being cancelled or its worker is already lost: then the
    /// answer needs the proof first.
    pub(super) fn hold_worker_for_retirement(self: &Arc<Self>, request: &AttemptRequest) -> bool {
        let actions = {
            let mut held = self
                .awaiting_retirement
                .lock()
                .expect("late retirement registry poisoned");
            let mut driver = self.driver.lock().expect("remote driver poisoned");
            let snapshot = driver.snapshot_ref();
            let running = snapshot.attempts.get(&request.id).is_some_and(|attempt| {
                attempt.cancellation_requested_at.is_none()
                    && attempt.unverified_retirement.is_none()
            });
            let lifecycle = snapshot.pools[&self.pool_id]
                .workers
                .get(&request.worker_id)
                .map(|worker| worker.lifecycle);
            let actions = match lifecycle {
                Some(WorkerLifecycle::Ready) if running => {
                    let Ok(actions) = driver.handle(DriverCommand::DrainWorker(request.worker_id))
                    else {
                        return false;
                    };
                    actions
                }
                // Held for another attempt already, or leaving the pool.
                Some(WorkerLifecycle::Draining) if running => {
                    if !held.contains_key(&request.worker_id) {
                        return true;
                    }
                    Vec::new()
                }
                _ => return false,
            };
            held.entry(request.worker_id)
                .or_default()
                .attempts
                .insert(request.id);
            actions
        };
        self.dispatch(actions);
        true
    }

    /// A worker that leaves the pool never becomes ready again through a late proof.
    pub(super) fn drain_leaving_worker(
        &self,
        worker_id: WorkerId,
    ) -> NativeExecutionResult<Vec<DriverAction>> {
        let mut held = self
            .awaiting_retirement
            .lock()
            .expect("late retirement registry poisoned");
        let actions = self.worker_transition(DriverCommand::DrainWorker(worker_id))?;
        held.remove(&worker_id);
        Ok(actions)
    }

    /// The worker answered, but the end of an attempt on it is not proven yet.
    pub(in crate::remote) fn awaits_retirement(&self, worker_id: WorkerId) -> bool {
        self.awaiting_retirement
            .lock()
            .expect("late retirement registry poisoned")
            .get(&worker_id)
            .is_some_and(HeldWorker::is_awaited)
    }

    /// Whether a lost worker may connect again: not yet while its proof is awaited, and never
    /// once it was given up, because the attempt it answered may still run there.
    pub(in crate::remote) fn may_reconnect(
        &self,
        worker_id: WorkerId,
    ) -> NativeExecutionResult<bool> {
        let registry = self
            .awaiting_retirement
            .lock()
            .expect("late retirement registry poisoned");
        match registry.get(&worker_id).map(|held| &held.given_up) {
            None => Ok(true),
            Some(None) => Ok(false),
            Some(Some(reason)) => Err(NativeExecutionError::Protocol(format!(
                "remote worker {worker_id} was lost: {reason}"
            ))),
        }
    }

    /// Ask for the proof for a limited time and give the worker new work once every held
    /// attempt has one. Otherwise the worker is lost; the answer it gave stays.
    pub(super) fn release_worker_after_retirement(
        self: &Arc<Self>,
        channel: Arc<dyn RemoteWorkerChannel>,
        route: WorkerRouteIdentity,
        request: AttemptRequest,
    ) {
        let wait = self.late_retirement_wait;
        let pool = Arc::downgrade(self);
        tokio::spawn(async move {
            let mut last_error = None;
            let ended = tokio::time::timeout(
                wait,
                await_late_retirement(&pool, channel.as_ref(), &request, &mut last_error),
            )
            .await;
            let Some(pool) = pool.upgrade() else { return };
            let reason = match ended {
                Ok(LateRetirement::Proven) => return pool.finish_hold(route, &request).await,
                Ok(LateRetirement::NoLongerHeld) => return,
                Ok(LateRetirement::OtherAttempt) => {
                    "its retirement proof belongs to another attempt".to_owned()
                }
                Err(_) => match last_error {
                    Some(error) => format!("no confirmed retirement within {wait:?}: {error}"),
                    None => format!("no retirement proof within {wait:?}"),
                },
            };
            pool.give_up_held_worker(route, &request, reason).await;
        });
    }

    /// Handle the worker as lost, like one that never proved its attempt before the answer.
    async fn give_up_held_worker(
        self: &Arc<Self>,
        route: WorkerRouteIdentity,
        request: &AttemptRequest,
        reason: String,
    ) {
        let worker_id = request.worker_id;
        let mut channels = self.channels.write().await;
        let actions = {
            let mut registry = self
                .awaiting_retirement
                .lock()
                .expect("late retirement registry poisoned");
            // Settled another way meanwhile, or given up for another attempt.
            let Some(held) = registry
                .get_mut(&worker_id)
                .filter(|held| held.given_up.is_none() && held.attempts.contains(&request.id))
            else {
                return;
            };
            tracing::error!(%worker_id, attempt_id = %request.id, %reason, "worker lost after its answer");
            held.given_up = Some(reason);
            if channels
                .get(&worker_id)
                .is_none_or(|current| current.identity != route)
            {
                // Its route is gone, so the worker is lost already.
                return;
            }
            channels.remove(&worker_id);
            self.worker_transition(DriverCommand::WorkerLost(worker_id))
        };
        drop(channels);
        self.applied_software_readiness
            .lock()
            .expect("worker readiness registry poisoned")
            .remove(&worker_id);
        match actions {
            Ok(actions) => self.dispatch(actions),
            Err(error) => tracing::error!(%worker_id, %error, "worker not marked as lost"),
        }
        self.resolve_non_success_terminals();
        if let Err(error) = self.refresh_pool_state() {
            tracing::warn!(%worker_id, %error, "pool state not refreshed after a lost worker");
        }
    }

    /// The attempt's end is settled another way: its worker is lost or already proved it.
    pub(super) fn forget_hold(&self, request: &AttemptRequest) {
        let mut held = self
            .awaiting_retirement
            .lock()
            .expect("late retirement registry poisoned");
        if let Some(worker) = held.get_mut(&request.worker_id) {
            worker.attempts.remove(&request.id);
            if worker.attempts.is_empty() {
                held.remove(&request.worker_id);
            }
        }
    }

    pub(super) fn holds_attempt(&self, worker_id: WorkerId, attempt_id: AttemptId) -> bool {
        self.awaiting_retirement
            .lock()
            .expect("late retirement registry poisoned")
            .get(&worker_id)
            .is_some_and(|held| held.given_up.is_none() && held.attempts.contains(&attempt_id))
    }

    fn is_unresolved(&self, request: &AttemptRequest) -> bool {
        self.driver
            .lock()
            .expect("remote driver poisoned")
            .snapshot_ref()
            .attempts
            .get(&request.id)
            .is_some_and(|attempt| attempt.terminal.is_none())
    }

    async fn finish_hold(self: &Arc<Self>, route: WorkerRouteIdentity, request: &AttemptRequest) {
        let worker_id = request.worker_id;
        let channels = self.channels.read().await;
        let actions = {
            let mut held = self
                .awaiting_retirement
                .lock()
                .expect("late retirement registry poisoned");
            // Absent when the worker is leaving the pool: it must not become ready again.
            let Some(worker) = held
                .get_mut(&worker_id)
                .filter(|worker| worker.given_up.is_none())
            else {
                return;
            };
            worker.attempts.remove(&request.id);
            if !worker.attempts.is_empty() {
                return;
            }
            held.remove(&worker_id);
            if channels
                .get(&worker_id)
                .is_none_or(|current| current.identity != route)
            {
                return;
            }
            self.worker_transition(DriverCommand::ActivateWorker(worker_id))
        };
        drop(channels);
        match actions {
            Ok(actions) => self.dispatch(actions),
            Err(error) => {
                tracing::warn!(%worker_id, %error, "worker stays without new work after its late proof");
            }
        }
        if let Err(error) = self.refresh_pool_state() {
            tracing::warn!(%worker_id, %error, "pool state not refreshed after a late proof");
        }
    }
}

enum LateRetirement {
    Proven,
    NoLongerHeld,
    OtherAttempt,
}

/// Ask until the worker proves the attempt's end and confirms that its capacity is free.
async fn await_late_retirement(
    pool: &Weak<RemotePoolDriver>,
    channel: &dyn RemoteWorkerChannel,
    request: &AttemptRequest,
    last_error: &mut Option<String>,
) -> LateRetirement {
    let mut interval = FIRST_QUERY_INTERVAL;
    let mut proven = false;
    loop {
        tokio::time::sleep(interval).await;
        interval = (interval * 2).min(LONGEST_QUERY_INTERVAL);
        let Some(pool) = pool.upgrade() else {
            return LateRetirement::NoLongerHeld;
        };
        if !pool.holds_attempt(request.worker_id, request.id) {
            return LateRetirement::NoLongerHeld;
        }
        if !proven {
            match channel.authenticated_physical_retirement(request).await {
                Ok(Some(evidence)) if evidence.matches(request) => {
                    proven = true;
                    *last_error = None;
                    // A cancellation that overtook the answer still needs this proof.
                    if pool.is_unresolved(request) {
                        pool.apply_authenticated_retirement(request, evidence, None);
                    }
                }
                Ok(Some(_)) => return LateRetirement::OtherAttempt,
                Ok(None) => {
                    *last_error = None;
                    continue;
                }
                Err(error) => {
                    *last_error = Some(format!("the query failed: {error}"));
                    continue;
                }
            }
        }
        // The worker frees the attempt's capacity on this acknowledgement.
        match channel.acknowledge_physical_retirement(request).await {
            Ok(()) => return LateRetirement::Proven,
            Err(error) => *last_error = Some(format!("the acknowledgement failed: {error}")),
        }
    }
}
