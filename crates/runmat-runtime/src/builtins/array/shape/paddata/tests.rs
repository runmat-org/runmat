use super::*;
use futures::executor::block_on;
use runmat_value::{IntValue, IntegerStorage, NumericDType, Tensor};

fn run(x: &Value, size: &Value, options: &[Value]) -> BuiltinResult<Value> {
    block_on(numeric::evaluate(
        None,
        x,
        size,
        controls::Options::parse(crate::call::FunctionArgumentView::from_slice(options))?,
    ))
}
#[test]
fn patterns_repeat_without_endpoint_or_side_ambiguity() {
    let x = Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap());
    for (pattern, expected) in [
        ("constant", vec![1., 2., 3., 0., 0., 0., 0., 0.]),
        ("edge", vec![1., 2., 3., 3., 3., 3., 3., 3.]),
        ("circular", vec![1., 2., 3., 1., 2., 3., 1., 2.]),
        ("flip", vec![1., 2., 3., 3., 2., 1., 1., 2.]),
        ("reflect", vec![1., 2., 3., 2., 1., 2., 3., 2.]),
    ] {
        let Value::Tensor(output) = run(
            &x,
            &Value::Num(8.0),
            &[Value::from("Pattern"), Value::from(pattern)],
        )
        .unwrap() else {
            panic!("tensor")
        };
        assert_eq!(output.shape(), &[1, 8]);
        assert_eq!(output.materialize_f64(), expected);
    }
    for (side, expected) in [
        ("leading", vec![0., 0., 0., 0., 0., 1., 2., 3.]),
        ("both", vec![0., 0., 1., 2., 3., 0., 0., 0.]),
    ] {
        let Value::Tensor(output) = run(
            &x,
            &Value::Num(8.0),
            &[Value::from("Side"), Value::from(side)],
        )
        .unwrap() else {
            panic!("tensor")
        };
        assert_eq!(output.materialize_f64(), expected);
    }
    let Value::Tensor(output) = run(
        &x,
        &Value::Num(8.0),
        &[
            Value::from("Side"),
            Value::from("both"),
            Value::from("Pattern"),
            Value::from("flip"),
        ],
    )
    .unwrap() else {
        panic!("tensor")
    };
    assert_eq!(output.materialize_f64(), [2., 1., 1., 2., 3., 3., 2., 1.]);
}
#[test]
fn size_vectors_dimensions_and_smaller_targets_preserve_existing_elements() {
    let x = Value::Tensor(Tensor::from_f32(vec![1., 2., 3., 4.], vec![2, 2]).unwrap());
    let size = Value::Tensor(Tensor::new(vec![3., 4.], vec![1, 2]).unwrap());
    let Value::Tensor(output) = run(&x, &size, &[]).unwrap() else {
        panic!("tensor")
    };
    assert_eq!(output.shape(), &[3, 4]);
    assert_eq!(output.numeric_dtype(), NumericDType::F32);
    assert_eq!(
        output.materialize_f64(),
        [1., 2., 0., 3., 4., 0., 0., 0., 0., 0., 0., 0.]
    );
    let options = [
        Value::from("Dimension"),
        Value::Tensor(Tensor::new(vec![3., 1.], vec![1, 2]).unwrap()),
    ];
    let Value::Tensor(output) = run(
        &x,
        &Value::Tensor(Tensor::new(vec![2., 3.], vec![1, 2]).unwrap()),
        &options,
    )
    .unwrap() else {
        panic!("tensor")
    };
    assert_eq!(output.shape(), &[3, 2, 2]);
    assert_eq!(&output.materialize_f64()[..6], &[1., 2., 0., 3., 4., 0.]);
    assert_eq!(run(&x, &Value::Num(1.), &[]).unwrap(), x);
    let Value::Tensor(page) = run(
        &x,
        &Value::Num(2.),
        &[Value::from("Dimension"), Value::Num(3.)],
    )
    .unwrap() else {
        panic!("tensor")
    };
    assert_eq!(page.shape(), &[2, 2, 2]);
    assert_eq!(page.materialize_f64(), [1., 2., 3., 4., 0., 0., 0., 0.]);
}
#[test]
fn padding_retains_native_integers_logical_and_missing_float_payloads() {
    for storage in [
        IntegerStorage::I8(vec![1, 2]),
        IntegerStorage::I16(vec![1, 2]),
        IntegerStorage::I32(vec![1, 2]),
        IntegerStorage::I64(vec![1, 2]),
        IntegerStorage::U8(vec![1, 2]),
        IntegerStorage::U16(vec![1, 2]),
        IntegerStorage::U32(vec![1, 2]),
        IntegerStorage::U64(vec![1, 2]),
    ] {
        let input = Tensor::new_integer(storage, vec![1, 2]).unwrap();
        let dtype = input.numeric_dtype();
        let Value::Tensor(output) =
            run(&Value::Tensor(input), &Value::Int(IntValue::U32(3)), &[]).unwrap()
        else {
            panic!("native integer")
        };
        assert_eq!(output.numeric_dtype(), dtype);
        assert_eq!(output.materialize_f64(), [1., 2., 0.]);
    }
    let base = (1u64 << 53) + 1;
    let x = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![base, u64::MAX]), vec![2, 1]).unwrap(),
    );
    let Value::Tensor(output) = run(
        &x,
        &Value::Num(4.),
        &[
            Value::from("FillValue"),
            Value::Int(IntValue::U64(u64::MAX - 1)),
        ],
    )
    .unwrap() else {
        panic!("tensor")
    };
    assert_eq!(
        output.integer_storage(),
        Some(&IntegerStorage::U64(vec![
            base,
            u64::MAX,
            u64::MAX - 1,
            u64::MAX - 1
        ]))
    );
    let Value::LogicalArray(logical) = run(&Value::Bool(true), &Value::Num(3.), &[]).unwrap()
    else {
        panic!("logical")
    };
    assert_eq!(&logical.shape[..], &[3, 1]);
    assert_eq!(&logical.data[..], &[1, 0, 0]);
    let x = Value::Tensor(Tensor::from_f32(vec![f32::NAN, 2.], vec![2, 1]).unwrap());
    let Value::Tensor(output) = run(&x, &Value::Num(3.), &[]).unwrap() else {
        panic!("single")
    };
    assert_eq!(output.numeric_dtype(), NumericDType::F32);
    assert!(output.materialize_f64()[0].is_nan());
    let empty = Value::Tensor(Tensor::new(vec![], vec![0, 1]).unwrap());
    let Value::Tensor(output) = run(&empty, &Value::Num(2.), &[]).unwrap() else {
        panic!("empty padding")
    };
    assert_eq!(output.shape(), &[2, 1]);
    assert_eq!(output.materialize_f64(), [0., 0.]);
    assert!(run(
        &empty,
        &Value::Num(2.),
        &[Value::from("Pattern"), Value::from("edge")]
    )
    .is_err());
}
#[test]
fn invalid_controls_fail_before_publication() {
    for (size, options) in [
        (Value::Num(-1.), vec![]),
        (Value::Num(1.5), vec![]),
        (Value::Num(f64::INFINITY), vec![]),
        (
            Value::Num(3.),
            vec![Value::from("Dimension"), Value::Num(0.)],
        ),
        (
            Value::Num(3.),
            vec![Value::from("Side"), Value::from("wrong")],
        ),
        (
            Value::Num(3.),
            vec![
                Value::from("FillValue"),
                Value::Num(0.),
                Value::from("Pattern"),
                Value::from("constant"),
            ],
        ),
        (
            Value::Tensor(Tensor::new(vec![3., 4.], vec![1, 2]).unwrap()),
            vec![
                Value::from("Dimension"),
                Value::Tensor(Tensor::new(vec![1., 1.], vec![1, 2]).unwrap()),
            ],
        ),
    ] {
        assert!(run(&Value::Num(1.), &size, &options).is_err());
    }
}

#[test]
fn floating_complex_padding_retains_both_components_and_promotes_complex_fill() {
    let input = Value::ComplexTensor(
        runmat_value::ComplexTensor::from_f32(vec![(1., 2.), (3., -4.)], vec![1, 2]).unwrap(),
    );
    let Value::ComplexTensor(output) = run(
        &input,
        &Value::Num(5.),
        &[Value::from("Pattern"), Value::from("flip")],
    )
    .unwrap() else {
        panic!("complex single")
    };
    assert_eq!(output.numeric_dtype(), NumericDType::F32);
    assert_eq!(
        output.materialize_f64(),
        [(1., 2.), (3., -4.), (3., -4.), (1., 2.), (1., 2.)]
    );
    let input = Value::Tensor(Tensor::from_f32(vec![1., 2.], vec![1, 2]).unwrap());
    let Value::ComplexTensor(output) = run(
        &input,
        &Value::Num(3.),
        &[Value::from("FillValue"), Value::Complex(3., 4.)],
    )
    .unwrap() else {
        panic!("promoted complex single")
    };
    assert_eq!(output.numeric_dtype(), NumericDType::F32);
    assert_eq!(output.materialize_f64(), [(1., 0.), (2., 0.), (3., 4.)]);
    assert!(run(
        &Value::Int(IntValue::U64(1)),
        &Value::Num(3.),
        &[Value::from("FillValue"), Value::Complex(3., 4.)]
    )
    .is_err());
}

use crate::context::{
    host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeParallelResources,
    RuntimeParallelService, RuntimeServicePorts,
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
fn managed_padding_retains_only_exact_final_output_and_releases_alias_claims() {
    let ledger = ManagedHostEffectLedger::new(1024 * 1024);
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
    let input = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1]).unwrap(),
    );
    let output = block_on(numeric::evaluate(
        Some(&runtime),
        &input,
        &Value::Num(4.),
        controls::Options::parse(crate::call::FunctionArgumentView::from_slice(&[])).unwrap(),
    ))
    .unwrap();
    let bytes = crate::context::host_allocation::HostAllocationPlan::retained_tensor_bytes(
        NumericDType::U64,
        &[4, 1],
    )
    .unwrap();
    assert_eq!(ledger.snapshot().live_reserved_bytes, bytes);
    let alias = output.clone();
    drop(output);
    assert_eq!(ledger.snapshot().live_reserved_bytes, bytes);
    drop(alias);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn managed_complex_padding_keeps_single_nan_payload_and_signed_zero() {
    let nan = f32::from_bits(0x7fc00123);
    let input = Value::ComplexTensor(
        runmat_value::ComplexTensor::from_f32(vec![(nan, -0.0)], vec![1, 1]).unwrap(),
    );
    let ledger = ManagedHostEffectLedger::new(1024 * 1024);
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
    let options = [Value::from("Pattern"), Value::from("edge")];
    let result = block_on(numeric::evaluate(
        Some(&runtime),
        &input,
        &Value::Num(4.),
        controls::Options::parse(crate::call::FunctionArgumentView::from_slice(&options)).unwrap(),
    ))
    .unwrap();
    let Value::ComplexTensor(output) = &result else {
        panic!("complex")
    };
    for index in 0..4 {
        let (runmat_value::NumericScalar::F32(real), runmat_value::NumericScalar::F32(imaginary)) =
            output.numeric_value_at(index).unwrap()
        else {
            panic!("single components")
        };
        assert_eq!(real.to_bits(), nan.to_bits());
        assert_eq!(imaginary.to_bits(), (-0.0f32).to_bits());
    }
    let bytes = crate::context::host_allocation::HostAllocationPlan::retained_complex_tensor_bytes(
        NumericDType::F32,
        &[4, 1],
    )
    .unwrap();
    assert_eq!(ledger.snapshot().live_reserved_bytes, bytes);
    drop(result);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}
#[test]
fn managed_padding_rolls_back_capacity_and_typed_turn_cancellation() {
    use crate::execution::{CpuCooperationPolicy, ExecutionServiceError, RuntimeExecutionService};
    use std::num::NonZeroU64;
    fn cancelled() -> crate::context::RuntimeServiceFuture<Result<(), ExecutionServiceError>> {
        Box::pin(async { Err(ExecutionServiceError::Cancelled) })
    }
    for cancel in [false, true] {
        let ledger = ManagedHostEffectLedger::new(if cancel { 1024 * 1024 } else { 1 });
        let execution = if cancel {
            RuntimeExecutionService::new().with_cpu_task_turn(
                CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
                cancelled,
            )
        } else {
            RuntimeExecutionService::new()
        };
        let runtime = RuntimeContext::new(Rc::new(execution)).with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
        let error = block_on(numeric::evaluate(
            Some(&runtime),
            &Value::Num(1.),
            &Value::Num(4.),
            controls::Options::parse(crate::call::FunctionArgumentView::from_slice(&[])).unwrap(),
        ))
        .unwrap_err();
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
        if cancel {
            assert!(crate::runtime_error::error_has_control_cancellation_origin(
                &error
            ));
        }
    }
}
