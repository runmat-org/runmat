use super::AdmittedOverlayVec;
use crate::context::host_effect::ManagedHostEffectLedger;
use crate::context::{
    ParallelCapability, RuntimeContext, RuntimeParallelResources, RuntimeParallelService,
    RuntimeServicePorts,
};
use std::rc::Rc;

struct ManagedParallel(ManagedHostEffectLedger);

impl RuntimeParallelService for ManagedParallel {
    fn supports(&self, _: ParallelCapability) -> bool {
        false
    }

    fn placement_resources(&self) -> RuntimeParallelResources {
        let snapshot = self.0.snapshot();
        RuntimeParallelResources {
            memory_available_bytes: Some(snapshot.free_bytes()),
            epoch: snapshot.epoch,
            ..RuntimeParallelResources::default()
        }
    }

    fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
        Some(self.0.clone())
    }
}

#[test]
fn stale_preparation_preserves_the_supplied_value() {
    let mut overlays = AdmittedOverlayVec::unbounded();
    let context = crate::context::RuntimeContext::new(Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ));
    let first_snapshot = overlays.snapshot_push().expect("first snapshot");
    let first = AdmittedOverlayVec::<String>::prepare_push(&context, first_snapshot)
        .expect("first preparation")
        .checkpoint(&context)
        .unwrap_or_else(|(cause, _)| panic!("first checkpoint: {cause}"));
    let second_snapshot = overlays.snapshot_push().expect("second snapshot");
    let second = AdmittedOverlayVec::<String>::prepare_push(&context, second_snapshot)
        .expect("second preparation")
        .checkpoint(&context)
        .unwrap_or_else(|(cause, _)| panic!("second checkpoint: {cause}"));
    assert!(overlays.install_push(first, String::from("first")).is_ok());
    let failure = match overlays.install_push(second, String::from("second")) {
        Ok(_) => panic!("stale install succeeded"),
        Err(failure) => failure,
    };
    assert_eq!(failure.value, "second");
    assert_eq!(overlays.as_slice(), ["first"]);
}

#[test]
fn managed_backing_retains_its_claim_until_the_owner_drops() {
    let ledger = ManagedHostEffectLedger::new_with_epoch(65_536, 7);
    let context = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
        );
    let mut overlays = AdmittedOverlayVec::unbounded();
    assert!(overlays
        .requires_managed_owner()
        .expect("empty legacy owner"));
    let prepared =
        AdmittedOverlayVec::prepare_managed_owner(&context).expect("managed owner preparation");
    let retirement = overlays
        .install_managed_owner(prepared)
        .unwrap_or_else(|failure| panic!("managed owner install: {}", failure.cause));
    drop(retirement);

    let snapshot = overlays.snapshot_push().expect("growth snapshot");
    let prepared = AdmittedOverlayVec::<u64>::prepare_push(&context, snapshot)
        .expect("growth preparation")
        .checkpoint(&context)
        .unwrap_or_else(|(cause, _)| panic!("growth checkpoint: {cause}"));
    let retirement = overlays
        .install_push(prepared, 17_u64)
        .unwrap_or_else(|failure| panic!("growth install: {}", failure.cause));
    drop(retirement);
    assert!(ledger.snapshot().live_claimed_bytes > 0);
    let mut values = overlays.into_iter();
    assert_eq!(values.len(), 1);
    assert_eq!(values.next(), Some(17));
    assert!(ledger.snapshot().live_claimed_bytes > 0);
    drop(values);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
}
