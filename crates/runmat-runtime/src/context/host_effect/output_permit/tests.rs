use super::*;

#[derive(Debug)]
struct Claim;

impl ExactHostAllocationReservation for Claim {}

#[derive(Debug)]
struct DirectPermit;

impl ExactHostAllocationPermit for DirectPermit {
    fn reserve_exact(
        &self,
        _: usize,
    ) -> Result<Arc<dyn ExactHostAllocationReservation>, ExactHostNumericAllocationError> {
        Ok(Arc::new(Claim))
    }
}

#[test]
fn direct_authority_view_cannot_allocate_after_terminal_epoch() {
    let authority: Arc<dyn ExactHostAllocationPermit> = Arc::new(DirectPermit);
    let epoch = Arc::new(AtomicBool::new(true));
    let view = ReceiptOutputPermit::new(
        Arc::downgrade(&authority),
        epoch.clone(),
        runmat_execution::cancellation::CancellationSource::new().token(),
    );
    let retained = view.reserve_exact(4).expect("live direct claim");
    epoch.store(false, Ordering::Release);
    assert!(matches!(
        view.reserve_exact(1),
        Err(ExactHostNumericAllocationError::ExceedsPermit)
    ));
    drop(authority);
    assert!(matches!(
        view.reserve_exact(1),
        Err(ExactHostNumericAllocationError::ExceedsPermit)
    ));
    drop(retained);
}
