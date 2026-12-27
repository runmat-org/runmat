//! Keeps the lease of the driver and receives a cancellation, whatever the program does.
//!
//! A program can hold its thread for hours, in a solver or in a script. The lease is therefore
//! renewed on a thread and a runtime of its own.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use runmat_execution_transport_native::control::{DriverAuthority, DriverControlPlane};
use runmat_execution_transport_native::TransportError;
use tokio::sync::watch;

use crate::NativeExecutionResult;

/// How long the server keeps the lease without another renewal. An outage of the server that is
/// shorter does not lose the run.
pub(in crate::remote) const LEASE_SECONDS: u64 = 180;
const PAUSE: Duration = Duration::from_secs(5);
/// Longer than the wait for another renewal.
const ANSWER_WITHIN: Duration = Duration::from_secs(30);
const LONGEST_PAUSE: Duration = Duration::from_secs(15);
/// The server refuses for a moment when two requests meet. Only a lasting refusal counts.
const REFUSALS: u32 = 3;

/// Renews the lease until it is dropped.
pub(in crate::remote) struct LeaseKeeper {
    /// Why the server gave up this driver, once it has.
    lost: watch::Receiver<Option<String>>,
    renewals: runmat_fea_admission_native::DriverRenewals,
    time_over: Arc<AtomicBool>,
    /// Its end tells the thread to stop.
    _running: tokio::sync::oneshot::Sender<()>,
}

impl LeaseKeeper {
    /// `cancelled` and `cancellation` tell the program that its run was cancelled.
    pub(in crate::remote) fn start(
        control: Arc<dyn DriverControlPlane>,
        authority: DriverAuthority,
        cancelled: Arc<AtomicBool>,
        cancellation: watch::Sender<bool>,
        run_end_unix_millis: Option<u64>,
    ) -> NativeExecutionResult<Self> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(unavailable)?;
        let (lost_sender, lost) = watch::channel(None);
        let (renewed, renewals) = watch::channel(0);
        let time_over = Arc::new(AtomicBool::new(false));
        let over = Arc::clone(&time_over);
        let (running, stopped) = tokio::sync::oneshot::channel::<()>();
        std::thread::Builder::new()
            .name("runmat-lease".into())
            .spawn(move || {
                runtime.block_on(async {
                    tokio::select! {
                        _ = stopped => {}
                        () = async {
                            wait_until(run_end_unix_millis).await;
                            over.store(true, Ordering::Release);
                            stop(&cancelled, &cancellation);
                            std::future::pending().await
                        } => {}
                        () = renew(control.as_ref(), &authority, &cancelled, &cancellation, &lost_sender, &renewed) => {}
                    }
                });
                // The program must not see its channel close while it runs.
                drop(cancellation);
            })
            .map_err(unavailable)?;
        Ok(Self {
            lost,
            renewals,
            time_over,
            _running: running,
        })
    }

    /// Counts the renewals. A simulation waits for the next one after an outage.
    pub(in crate::remote) fn renewals(&self) -> runmat_fea_admission_native::DriverRenewals {
        self.renewals.clone()
    }

    /// Whether the program was stopped because the cluster time is over.
    pub(in crate::remote) fn time_over(&self) -> bool {
        self.time_over.load(Ordering::Acquire)
    }

    pub(in crate::remote) fn lost(&self) -> Option<String> {
        self.lost.borrow().clone()
    }
}

fn unavailable(error: std::io::Error) -> crate::NativeExecutionError {
    crate::NativeExecutionError::Protocol(format!("the lease of the run cannot be kept: {error}"))
}

async fn renew(
    control: &dyn DriverControlPlane,
    authority: &DriverAuthority,
    cancelled: &AtomicBool,
    cancellation: &watch::Sender<bool>,
    lost: &watch::Sender<Option<String>>,
    renewed: &watch::Sender<u64>,
) {
    let mut refusals = 0;
    let mut failures = 0;
    loop {
        let answer =
            tokio::time::timeout(ANSWER_WITHIN, control.heartbeat(authority, LEASE_SECONDS))
                .await
                .unwrap_or_else(|_| Err(TransportError::Unreachable("no answer".into())));
        match answer {
            Ok(heartbeat) => {
                if failures > 0 {
                    eprintln!("the server renewed the lease of the run again");
                }
                (refusals, failures) = (0, 0);
                renewed.send_modify(|count| *count += 1);
                if heartbeat.cancellation_requested {
                    stop(cancelled, cancellation);
                }
            }
            Err(error) => {
                if failures == 0 {
                    eprintln!("the lease of the run was not renewed, trying again: {error}");
                }
                failures += 1;
                if matches!(error, TransportError::StaleAuthority) {
                    refusals += 1;
                }
                if refusals == REFUSALS && lost.borrow().is_none() {
                    let reason = format!("the server gave up this process of the run: {error}");
                    eprintln!("{reason}");
                    lost.send_replace(Some(reason));
                    // Nobody takes the result any more.
                    stop(cancelled, cancellation);
                }
            }
        }
        tokio::time::sleep(pause(failures)).await;
    }
}

/// Returns at that time, or never.
pub(in crate::remote) async fn wait_until(unix_millis: Option<u64>) {
    match unix_millis {
        Some(end) => {
            let remaining = end.saturating_sub(crate::remote::fea_admission::now());
            tokio::time::sleep(Duration::from_millis(remaining)).await
        }
        None => std::future::pending().await,
    }
}

fn stop(cancelled: &AtomicBool, cancellation: &watch::Sender<bool>) {
    cancelled.store(true, Ordering::Release);
    cancellation.send_if_modified(|cancelled| !std::mem::replace(cancelled, true));
}

fn pause(failures: u32) -> Duration {
    PAUSE.saturating_mul(failures.max(1)).min(LONGEST_PAUSE)
}
