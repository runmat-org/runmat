use super::*;
use crate::context::host_effect::ManagedHostEffectLedger;
use crate::context::{
    ParallelCapability, RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
};
use runmat_value::{IntegerStorage, SparseTensor, Tensor};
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
fn exact_integer_blocks_zero_fill_and_refund() {
    let ledger = ManagedHostEffectLedger::new(1 << 20);
    let context = runtime(&ledger);
    let left = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX, 3]), vec![2, 1]).unwrap(),
    );
    let right = Value::Int(runmat_value::IntValue::U64(7));
    let result = dense(
        &context,
        crate::call::FunctionArgumentView::from_slice(&[left, right]),
    )
    .unwrap();
    let Value::Tensor(tensor) = &result else {
        panic!("integer tensor output")
    };
    assert_eq!(tensor.shape(), &[3, 2]);
    assert_eq!(
        tensor.integer_storage(),
        Some(&IntegerStorage::U64(vec![u64::MAX, 3, 0, 0, 0, 7,]))
    );
    assert!(ledger.snapshot().live_claimed_bytes > 0);
    drop(result);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    let chars = character(
        &context,
        crate::call::FunctionArgumentView::from_slice(&[
            Value::CharArray(CharArray::new_row("ab")),
            Value::CharArray(CharArray::new_row("c")),
        ]),
    )
    .unwrap();
    let Value::CharArray(output) = &chars else {
        panic!("character output")
    };
    assert_eq!(output.shape(), &[2, 3]);
    assert_eq!(
        runmat_value::decode_utf16_code_units(output.data()).expect("valid UTF-16 fixture"),
        "ab   c"
    );
    let selected = futures::executor::block_on(super::super::blkdiag_builtin(
        Some(runtime(&ledger)),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::CharArray(CharArray::new_row("ab")),
            Value::CharArray(CharArray::new_row("c")),
        ]),
    ))
    .unwrap();
    assert!(
        matches!(&selected, Value::CharArray(chars) if runmat_value::decode_utf16_code_units(chars.data()).expect("valid UTF-16 fixture") == "ab   c")
    );
    assert!(ledger.snapshot().live_claimed_bytes > 0);
    drop((chars, selected));
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);

    let denied = ManagedHostEffectLedger::new(0);
    assert!(character(
        &runtime(&denied),
        crate::call::FunctionArgumentView::from_slice(&[Value::CharArray(CharArray::new_row("a"))])
    )
    .is_err());

    assert!(dense(
        &runtime(&denied),
        crate::call::FunctionArgumentView::from_slice(&[Value::Num(1.0)])
    )
    .is_err());
    assert_eq!(denied.snapshot().live_reserved_bytes, 0);

    let sparse_input =
        Value::SparseTensor(SparseTensor::new_f32(2, 1, vec![0, 1], vec![1], vec![4.25]).unwrap());
    let dense = Value::Tensor(Tensor::from_f32(vec![0.0, 7.5], vec![2, 1]).unwrap());
    let result = futures::executor::block_on(super::super::blkdiag_builtin(
        Some(runtime(&ledger)),
        crate::builtins::common::test_support::builtin_arguments(vec![
            sparse_input.clone(),
            dense.clone(),
        ]),
    ))
    .unwrap();
    let Value::SparseTensor(output) = &result else {
        panic!("sparse output");
    };
    assert_eq!((output.rows, output.cols), (4, 2));
    assert_eq!(&output.col_ptrs[..], &[0, 1, 2]);
    assert_eq!(&output.row_indices[..], &[1, 3]);
    assert_eq!(output.numeric_dtype(), Some(NumericDType::F32));
    assert_eq!(output.materialize_f64(), vec![4.25, 7.5]);
    assert!(ledger.snapshot().live_claimed_bytes > 0);
    drop(result);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert!(sparse(
        &runtime(&denied),
        crate::call::FunctionArgumentView::from_slice(&[sparse_input, dense])
    )
    .is_err());
    assert_eq!(denied.snapshot().live_reserved_bytes, 0);

    let complex_input = Value::SparseTensor(
        SparseTensor::new_complex_f32(2, 1, vec![0, 1], vec![0], vec![(2.0, -3.0)]).unwrap(),
    );
    let result = futures::executor::block_on(super::super::blkdiag_builtin(
        Some(runtime(&ledger)),
        crate::builtins::common::test_support::builtin_arguments(vec![
            complex_input.clone(),
            Value::Num(5.0),
        ]),
    ))
    .unwrap();
    let Value::SparseTensor(output) = &result else {
        panic!("complex sparse output");
    };
    assert_eq!(output.numeric_dtype(), Some(NumericDType::F32));
    assert_eq!(output.complex_at(0, 0), Some((2.0, -3.0)));
    assert_eq!(output.complex_at(2, 1), Some((5.0, 0.0)));
    drop(result);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    let result = futures::executor::block_on(super::super::blkdiag_builtin(
        Some(runtime(&ledger)),
        crate::builtins::common::test_support::builtin_arguments(vec![
            complex_input,
            Value::Complex(7.0, 1.0),
        ]),
    ))
    .unwrap();
    let Value::ComplexTensor(output) = &result else {
        panic!("dense complex output");
    };
    assert_eq!(output.numeric_dtype(), NumericDType::F32);
    assert_eq!(output.materialize_f64()[0], (2.0, -3.0));
    assert_eq!(output.materialize_f64()[5], (7.0, 1.0));
    drop(result);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}
