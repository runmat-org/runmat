use super::*;
use crate::context::host_effect::ManagedHostEffectLedger;
use crate::context::{
    ParallelCapability, RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
};
use crate::execution::RuntimeExecutionService;
use futures::executor::block_on;
use std::rc::Rc;

struct Parallel(ManagedHostEffectLedger);
impl RuntimeParallelService for Parallel {
    fn supports(&self, _: ParallelCapability) -> bool {
        false
    }
    fn placement_resources(&self) -> RuntimeParallelResources {
        let state = self.0.snapshot();
        RuntimeParallelResources {
            memory_available_bytes: Some(state.free_bytes()),
            epoch: state.epoch,
            ..Default::default()
        }
    }
    fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
        Some(self.0.clone())
    }
}

fn runtime() -> RuntimeContext {
    let ledger = ManagedHostEffectLedger::new(1_000_000);
    RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
        .with_service_ports(RuntimeServicePorts::default().with_parallel(Rc::new(Parallel(ledger))))
}

fn ordinary_runtime() -> RuntimeContext {
    RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
}

fn matrix() -> SparseTensor {
    SparseTensor::new(
        3,
        3,
        vec![0, 2, 5, 7],
        vec![0, 1, 0, 1, 2, 1, 2],
        vec![4.0, 1.0, 1.0, 3.0, 1.0, 1.0, 2.0],
    )
    .unwrap()
}

#[test]
fn public_nofill_retains_sparse_lower_pattern() {
    let runtime = runtime();
    let output = block_on(ichol_builtin(
        Some(runtime),
        Value::SparseTensor(matrix()),
        crate::execution::RootedValues::new(Vec::new())
            .unwrap()
            .into(),
    ))
    .unwrap();
    let Value::SparseTensor(output) = output else {
        panic!("sparse output")
    };
    assert_eq!((output.rows, output.cols), (3, 3));
    assert!(output.nnz() <= 5);
}

#[test]
fn public_nofill_publishes_under_ordinary_unbounded_policy() {
    let output = block_on(ichol_builtin(
        Some(ordinary_runtime()),
        Value::SparseTensor(matrix()),
        crate::execution::RootedValues::new(Vec::new())
            .unwrap()
            .into(),
    ))
    .unwrap();
    let Value::SparseTensor(output) = output else {
        panic!("sparse output")
    };
    assert_eq!((output.rows, output.cols), (3, 3));
    assert_eq!(output.numeric_dtype(), Some(NumericDType::F64));
}

#[test]
fn invalid_options_are_rejected_before_factor_allocation() {
    let mut options = runmat_value::UnboundedStructValueBuilder::new();
    options.fields.insert("type".into(), Value::from("other"));
    let args = crate::execution::RootedValues::new(vec![Value::Struct(options.finish())]).unwrap();
    let failure = block_on(ichol_builtin(
        Some(runtime()),
        Value::SparseTensor(matrix()),
        args.into(),
    ))
    .unwrap_err();
    assert_eq!(failure.identifier(), Some("RunMat:ichol:InvalidArgument"));
}

#[test]
fn threshold_upper_form_preserves_physical_single_class() {
    let sparse = SparseTensor::new_f32(
        3,
        3,
        vec![0, 1, 3, 5],
        vec![0, 0, 1, 1, 2],
        vec![4.0, 1.0, 3.0, 1.0, 2.0],
    )
    .unwrap();
    let mut options = runmat_value::UnboundedStructValueBuilder::new();
    options.fields.insert("type".into(), Value::from("ict"));
    options.fields.insert("droptol".into(), Value::Num(0.0));
    options.fields.insert("shape".into(), Value::from("upper"));
    let args = crate::execution::RootedValues::new(vec![Value::Struct(options.finish())]).unwrap();
    let output = block_on(ichol_builtin(
        Some(runtime()),
        Value::SparseTensor(sparse),
        args.into(),
    ))
    .unwrap();
    let Value::SparseTensor(output) = output else {
        panic!("sparse output")
    };
    assert_eq!(output.numeric_dtype(), Some(NumericDType::F32));
    for column in 0..output.cols {
        assert!(
            output.row_indices[output.col_ptrs[column]..output.col_ptrs[column + 1]]
                .iter()
                .all(|&row| row <= column)
        );
    }
}
