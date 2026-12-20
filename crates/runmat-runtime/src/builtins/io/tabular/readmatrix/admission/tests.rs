use super::*;
use crate::context::host_effect::ManagedHostEffectLedger;
use crate::context::{
    ParallelCapability, RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
};
use std::rc::Rc;

struct Finite(ManagedHostEffectLedger);

impl RuntimeParallelService for Finite {
    fn supports(&self, _: ParallelCapability) -> bool {
        false
    }
    fn placement_resources(&self) -> RuntimeParallelResources {
        let snapshot = self.0.snapshot();
        RuntimeParallelResources {
            memory_available_bytes: Some(snapshot.free_bytes()),
            epoch: snapshot.epoch,
            ..Default::default()
        }
    }
    fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
        Some(self.0.clone())
    }
}

#[test]
fn control_identity_is_order_independent_but_exact_for_numeric_bits() {
    let mut first = ReadMatrixOptions::default();
    first.add_missing_token("NA");
    first.add_missing_token("N/A");
    let mut reordered = ReadMatrixOptions::default();
    reordered.add_missing_token("N/A");
    reordered.add_missing_token("NA");
    assert_eq!(controls_digest(&first), controls_digest(&reordered));
    reordered.empty_value = Some(NumericScalar::F64(-0.0));
    first.empty_value = Some(NumericScalar::F64(0.0));
    assert_ne!(controls_digest(&first), controls_digest(&reordered));
    assert_eq!(
        controls_digest(&ReadMatrixOptions::default()),
        Some(default_controls_digest())
    );
    reordered.empty_value = Some(NumericScalar::U64(u64::MAX));
    assert_ne!(controls_digest(&first), controls_digest(&reordered));
}

#[test]
fn finite_public_default_fails_before_missing_source_without_installed_evidence() {
    #[cfg(windows)]
    let absent = "C:\\readmatrix-not-opened.csv";
    #[cfg(not(windows))]
    let absent = "/readmatrix-not-opened.csv";
    let ledger = ManagedHostEffectLedger::new_with_epoch(1024, 7);
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
    let error = futures::executor::block_on(super::super::readmatrix_builtin(
        Some(runtime),
        runmat_value::Value::from(absent),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .expect_err("missing stage evidence must deny before source open");
    assert_eq!(
        error.identifier(),
        Some("RunMat:Placement:InsufficientResourceEvidence")
    );
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}
