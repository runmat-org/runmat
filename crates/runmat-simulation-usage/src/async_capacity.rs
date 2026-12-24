use crate::{LedgerError, OperationCount};
use std::{future::Future, pin::Pin};

/// Local, asynchronous capacity acquisition before a numerical batch executes.
/// Implementations retain the original ledger owner and fixed spending cap.
/// Acquiring capacity does not reserve or complete numerical work.
pub trait AsyncCapacityOwner<E = LedgerError> {
    fn ensure_capacity(
        &self,
        additional: OperationCount,
    ) -> Pin<Box<dyn Future<Output = Result<(), E>> + '_>>;

    /// Called before a synchronous block whose work has no quote, such as a whole
    /// modal or transient solve. An owner whose ledger cannot renew inside that
    /// block asks its parent for a reservation ahead of the block: a share of
    /// the grant the parent still holds, not an estimate of the block's cost.
    /// The block's primitive reservations still count every operation, and a
    /// block that needs more than the reservation stops with a typed accounting
    /// error. Owners whose ledger renews synchronously need nothing here.
    fn reserve_ahead(&self) -> Pin<Box<dyn Future<Output = Result<(), E>> + '_>> {
        Box::pin(async { Ok(()) })
    }
}
