//! Asks the server whether the run of a driver was cancelled.
//!
//! The server only notes a cancellation; the driver reads it and ends its run. A driver that has
//! not come that far, or no longer answers, would keep its machine until its time is over.

use std::sync::Arc;
use std::time::Duration;

use runmat_execution_transport_native::control::{DriverBootstrapCredential, NodeControlPlane};
use runmat_execution_transport_native::TransportError;
use tokio::sync::mpsc::UnboundedSender;
use tokio::time::Instant;

const PAUSE: Duration = Duration::from_secs(5);
/// A driver that follows a cancellation needs up to 30 s to stop its workers.
const CANCELLATION_GRACE: Duration = Duration::from_secs(30);
/// A living driver renews its lease every few seconds. One that has ended its run may take a
/// while to stop its workers.
const LOST_AFTER: Duration = Duration::from_secs(60);

/// A driver whose run must end on this machine.
pub(super) struct UnresponsiveDriver {
    pub allocation_id: String,
    pub fencing_token: u64,
    pub cancelled: bool,
}

pub(super) fn watch(
    control: Arc<dyn NodeControlPlane>,
    driver: DriverBootstrapCredential,
    allocation_fencing_token: u64,
    unresponsive: UnboundedSender<UnresponsiveDriver>,
) {
    tokio::spawn(async move {
        let mut cancelled_since = None;
        let mut lost_since = None;
        while !unresponsive.is_closed() {
            tokio::time::sleep(PAUSE).await;
            match control.driver_cancellation(&driver).await {
                Ok(cancelled) => {
                    lost_since = None;
                    if cancelled {
                        cancelled_since.get_or_insert_with(Instant::now);
                    }
                }
                Err(TransportError::StaleAuthority) => {
                    lost_since.get_or_insert_with(Instant::now);
                }
                // Without an answer nothing is known.
                Err(_) => continue,
            }
            let passed =
                |since: Option<Instant>, bound| since.is_some_and(|since| since.elapsed() >= bound);
            let cancelled = passed(cancelled_since, CANCELLATION_GRACE);
            if cancelled || passed(lost_since, LOST_AFTER) {
                let _ = unresponsive.send(UnresponsiveDriver {
                    allocation_id: driver.allocation_lease_id.clone(),
                    fencing_token: allocation_fencing_token,
                    cancelled,
                });
                return;
            }
        }
    });
}
