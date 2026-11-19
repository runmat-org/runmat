use super::*;
use crate::context::host_effect::ManagedHostEffectLedger;
use crate::context::{
    ParallelCapability, RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
};
use crate::execution::RuntimeExecutionService;
use std::rc::Rc;

struct ManagedHost(ManagedHostEffectLedger);

impl RuntimeParallelService for ManagedHost {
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
fn pattern_concatenation_refuses_finite_workspace_and_preserves_cancellation() {
    let left = Value::from("Var");
    let right = pattern_object_in_context(None, r"\d").unwrap();
    let ledger = ManagedHostEffectLedger::new(1 << 20);
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new())).with_service_ports(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedHost(ledger.clone()))),
    );
    let failure = concatenate(Some(&runtime), &left, &right).unwrap_err();
    assert_eq!(
        failure.identifier(),
        Some("RunMat:Placement:InsufficientResourceEvidence"),
    );
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    let source = runmat_execution::cancellation::CancellationSource::new();
    let runtime = runtime.with_cancellation_token(source.token());
    runtime.set_error_namespace("PatternTest");
    source.cancel(runmat_execution::CancellationReason::User);
    let failure = concatenate(Some(&runtime), &left, &right).unwrap_err();
    assert_eq!(failure.identifier(), Some("PatternTest:Cancelled"));
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}
