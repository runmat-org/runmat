use super::*;
use crate::context::host_effect::ManagedHostEffectLedger;
use crate::context::{
    ParallelCapability, RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
};
use runmat_value::{IntegerStorage, Tensor};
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
fn runtime(ledger: &ManagedHostEffectLedger) -> RuntimeContext {
    RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
        )
}

#[test]
fn exact_vector_counts_keep_class_and_refund_after_output_drop() {
    let ledger = ManagedHostEffectLedger::new(1 << 20);
    let context = runtime(&ledger);
    let source = Value::Tensor(Tensor::from_f32(vec![3.0, 5.0], vec![2, 1]).unwrap());
    let counts =
        Value::Tensor(Tensor::new_integer(IntegerStorage::U64(vec![1, 2]), vec![2, 1]).unwrap());
    let result = dense(
        &context,
        &source,
        crate::call::FunctionArgumentView::from_slice(&[counts]),
    )
    .unwrap();
    let Value::Tensor(tensor) = &result else {
        panic!("native single output")
    };
    assert_eq!(tensor.shape(), &[3, 1]);
    assert_eq!(tensor.as_f32_slice(), Some([3.0, 5.0, 5.0].as_slice()));
    assert!(ledger.snapshot().live_claimed_bytes > 0);
    drop(result);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    let chars = CharArray::new_row("ab");
    let repeated = character(
        &context,
        &chars,
        crate::call::FunctionArgumentView::from_slice(&[Value::Num(2.0)]),
    )
    .unwrap();
    let Value::CharArray(output) = &repeated else {
        panic!("character output")
    };
    assert_eq!(output.shape(), &[1, 4]);
    assert_eq!(
        runmat_value::decode_utf16_code_units(output.data()).expect("valid UTF-16 fixture"),
        "aabb"
    );
    let selected = futures::executor::block_on(super::super::repelem_builtin(
        Some(runtime(&ledger)),
        Value::CharArray(CharArray::new_row("ab")),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(2.0)]),
    ))
    .unwrap();
    assert!(
        matches!(&selected, Value::CharArray(chars) if runmat_value::decode_utf16_code_units(chars.data()).expect("valid UTF-16 fixture") == "aabb")
    );
    assert!(ledger.snapshot().live_claimed_bytes > 0);
    drop((repeated, selected));
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);

    let denied = ManagedHostEffectLedger::new(0);
    assert!(dense(
        &runtime(&denied),
        &source,
        crate::call::FunctionArgumentView::from_slice(&[Value::Num(2.0)])
    )
    .is_err());
    assert!(character(
        &runtime(&denied),
        &chars,
        crate::call::FunctionArgumentView::from_slice(&[Value::Num(2.0)])
    )
    .is_err());
    assert_eq!(denied.snapshot().live_reserved_bytes, 0);
}
