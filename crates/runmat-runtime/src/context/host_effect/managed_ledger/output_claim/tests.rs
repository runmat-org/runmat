use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug)]
struct RefundProbe(AtomicU64);

impl OwnedOutputClaimRefund for RefundProbe {
    fn refund_exact_output_claim(&self, charged: u64) {
        self.0.fetch_sub(charged, Ordering::SeqCst);
    }
}

#[test]
fn header_is_deallocated_before_refund() {
    let owner = Arc::new(RefundProbe(AtomicU64::new(17)));
    // SAFETY: the global allocator returns the exact requested block.
    let claim =
        unsafe { OwnedOutputClaim::try_box_with(owner.clone(), 17, |layout| alloc(layout)) }
            .expect("owned output claim");
    // SAFETY: the test Box owns one exact allocation; the callback
    // releases it once with its original layout.
    unsafe {
        OwnedOutputClaim::retire_owned_with(claim, |pointer, layout| {
            assert_eq!(owner.0.load(Ordering::SeqCst), 17);
            std::alloc::dealloc(pointer.as_ptr(), layout);
        })
    };
    assert_eq!(owner.0.load(Ordering::SeqCst), 0);
}
