use super::*;
use crate::context::host_effect::ManagedHostEffectLedger;
use crate::context::{
    ParallelCapability, RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
};
use futures::executor::block_on;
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

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn managed_scalar_care_retains_exact_outputs_and_rejects_underbudget() {
    // A=-1, B=Q=R=1: S=K=sqrt(2)-1 and the pole is -sqrt(2).
    let ledger = ManagedHostEffectLedger::new(1_000_000);
    let context = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
        );
    let request = ManagedRiccatiRequest::new(
        Value::Num(-1.0),
        Value::Num(1.0),
        Value::Num(1.0),
        Some(Value::Num(1.0)),
        None,
        LqrDomain::Continuous,
        RiccatiApi::Care,
        &context,
    )
    .unwrap();
    let (plan, _) = request.plan(3, &context).unwrap();
    let result = block_on(request.execute(Some(3), &context)).expect("managed CARE");
    let Value::OutputList(outputs) = result else {
        panic!("three outputs")
    };
    let Value::Tensor(solution) = &outputs[0] else {
        panic!("solution tensor")
    };
    let Value::Tensor(poles) = &outputs[1] else {
        panic!("pole tensor")
    };
    let Value::Tensor(gain) = &outputs[2] else {
        panic!("gain tensor")
    };
    let expected = 2.0_f64.sqrt() - 1.0;
    assert!((solution.as_f64_slice().unwrap()[0] - expected).abs() < 1.0e-8);
    assert!((gain.as_f64_slice().unwrap()[0] - expected).abs() < 1.0e-8);
    assert!((poles.as_f64_slice().unwrap()[0] + 2.0_f64.sqrt()).abs() < 1.0e-8);
    assert!(ledger.snapshot().live_claimed_bytes > 0);
    drop(outputs);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    let low =
        ManagedHostEffectLedger::new(plan.scratch_peak_bytes() + plan.retained_output_bytes() - 1);
    let low_context =
        RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
            .with_service_ports(
                RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(low.clone()))),
            );
    let request = ManagedRiccatiRequest::new(
        Value::Num(-1.0),
        Value::Num(1.0),
        Value::Num(1.0),
        Some(Value::Num(1.0)),
        None,
        LqrDomain::Continuous,
        RiccatiApi::Care,
        &low_context,
    )
    .unwrap();
    assert!(block_on(request.execute(Some(3), &low_context)).is_err());
    assert_eq!(low.snapshot().live_reserved_bytes, 0);
}
