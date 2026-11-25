use super::*;
use crate::context::{
    host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeParallelResources,
    RuntimeParallelService, RuntimeServicePorts,
};
use runmat_execution::{cancellation::CancellationSource, CancellationReason};
struct Parallel(ManagedHostEffectLedger);
impl RuntimeParallelService for Parallel {
    fn supports(&self, _: ParallelCapability) -> bool {
        false
    }
    fn placement_resources(&self) -> RuntimeParallelResources {
        let snapshot = self.0.snapshot();
        RuntimeParallelResources {
            cpu_millicores_available: 1000,
            memory_available_bytes: Some(snapshot.free_bytes()),
            epoch: snapshot.epoch,
        }
    }
    fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
        Some(self.0.clone())
    }
}
fn runtime(capacity: u64) -> (RuntimeContext, ManagedHostEffectLedger, CancellationSource) {
    let ledger = ManagedHostEffectLedger::new_with_epoch(capacity, 1);
    let cancellation = CancellationSource::new();
    let runtime = RuntimeContext::with_cancellation(
        Rc::new(crate::execution::RuntimeExecutionService::new()),
        cancellation.token(),
    )
    .with_service_ports(
        RuntimeServicePorts::default().with_parallel(Rc::new(Parallel(ledger.clone()))),
    );
    (runtime, ledger, cancellation)
}
fn source() -> ObjectArray {
    ObjectArray::new(
        "ObjectArrayFixture",
        vec![Value::Object(runmat_value::ObjectInstance::new(
            "ObjectArrayFixture",
        ))],
        vec![1, 1],
    )
    .unwrap()
}
#[test]
fn admitted_slots_and_original_reshape_owners_have_exact_lifetimes() {
    let (runtime, ledger, _) = runtime(1 << 20);
    let source = source();
    let pointer = source.data().as_ptr();
    let output = copy_source(&source, Some(&runtime)).unwrap();
    let Value::ObjectArray(output_array) = output.value() else {
        panic!("array output")
    };
    assert_ne!(output_array.data().as_ptr(), pointer);
    assert_eq!(output_array.shape().as_ptr(), source.shape().as_ptr());
    assert_eq!(output_array.data(), source.data());
    let reframed = reshape(source.clone(), &[1, 1, 1], Some(&runtime)).unwrap();
    assert_eq!(reframed.data().as_ptr(), pointer);
    assert!(ledger.snapshot().live_reserved_bytes > 0);
    drop((output, reframed));
    assert!(
        ledger.snapshot().live_reserved_bytes > 0,
        "original alias retains promoted owners"
    );
    drop(source);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}
#[test]
fn denied_and_cancelled_destinations_do_not_publish_or_leak() {
    let source = source();
    let (denied, ledger, _) = runtime(1);
    assert!(copy_source(&source, Some(&denied)).is_err());
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    let (runtime, ledger, cancellation) = runtime(1 << 20);
    cancellation.cancel(CancellationReason::User);
    let error = copy_source(&source, Some(&runtime)).unwrap_err();
    assert!(error
        .identifier()
        .is_some_and(|identifier| identifier.ends_with(":Cancelled")));
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn intrinsic_half_read_uses_nd_index_plan_and_retains_only_admitted_output() {
    use crate::{
        builtins::common::shape::{value_dimensions_borrowed, value_numel},
        indexing::{
            object,
            plan::{build_index_plan, IndexPlan},
            selectors::SliceSelector,
            value,
        },
    };
    use runmat_value::{ComplexTensor, HalfArray, ObjectInstance};
    let source = Value::ComplexTensor(
        ComplexTensor::new(
            vec![(1.0, -0.0), (2.0, 0.0), (3.0, 0.0), (4.0, -0.0)],
            vec![2, 1, 2],
        )
        .unwrap(),
    );
    let base = Value::Object(ObjectInstance::new_half_unbounded(
        HalfArray::from_value_unbounded(&source).unwrap(),
    ));
    let shape = [2, 1, 2];
    assert_eq!(value_dimensions_borrowed(&base).unwrap().as_slice(), &shape);
    assert_eq!(futures::executor::block_on(value_numel(&base)).unwrap(), 4);
    assert_eq!(object::shape(&base).unwrap(), shape);
    assert_eq!(value::shape(&base).unwrap(), shape);

    let plan = build_index_plan(
        &[
            SliceSelector::Colon,
            SliceSelector::Scalar(1),
            SliceSelector::Scalar(2),
        ],
        3,
        &shape,
    )
    .unwrap();
    let (runtime, ledger, _) = runtime(1 << 20);
    let Value::Object(selected) =
        value::read_with_plan_in_context(Some(&runtime), base.clone(), &plan).unwrap()
    else {
        panic!("half selection must return the intrinsic object");
    };
    let half = selected.half_array().unwrap();
    assert_eq!(half.shape(), [2, 1]);
    assert_eq!(half.as_complex_slice().unwrap()[0].0.to_f64(), 3.0);
    assert_eq!(half.as_complex_slice().unwrap()[1].0.to_f64(), 4.0);
    assert_eq!(half.as_complex_slice().unwrap()[1].1.to_bits(), 0x8000);
    let retained = ledger.snapshot().live_reserved_bytes;
    assert!(retained > 0);
    {
        let args = [Value::Object(selected.clone())];
        let cast = |name| {
            futures::executor::block_on(crate::dispatcher::call_builtin_async_in_context(
                &runtime, name, &args,
            ))
            .unwrap()
        };
        let single = cast("single");
        let double = cast("double");
        let Value::ComplexTensor(single) = single.value() else {
            panic!("single(half) must retain complex storage");
        };
        let Value::ComplexTensor(double) = double.value() else {
            panic!("double(half) must retain complex storage");
        };
        assert_eq!(single.shape(), [2, 1]);
        assert_eq!(double.shape(), [2, 1]);
        assert_eq!(
            single.as_f32_slice().unwrap()[1].1.to_bits(),
            (-0.0_f32).to_bits()
        );
        assert_eq!(
            double.as_f64_slice().unwrap()[1].1.to_bits(),
            (-0.0_f64).to_bits()
        );
        assert!(ledger.snapshot().live_reserved_bytes > retained);
    }
    assert_eq!(ledger.snapshot().live_reserved_bytes, retained);
    let alias = selected.clone();
    drop(selected);
    assert_eq!(ledger.snapshot().live_reserved_bytes, retained);
    drop(alias);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    let scalar =
        futures::executor::block_on(crate::perform_indexing(&base, &[2.0, 1.0, 2.0])).unwrap();
    let Value::Object(scalar) = scalar else {
        panic!("half scalar");
    };
    assert_eq!(scalar.half_array().unwrap().shape(), [1, 1]);
    let empty_plan = IndexPlan::new(Vec::new(), vec![0, 1], vec![0], 1, shape.to_vec());
    let Value::Object(empty) = object::read_with_plan_in_context(None, &base, &empty_plan).unwrap()
    else {
        panic!("empty half");
    };
    assert_eq!(empty.half_array().unwrap().shape(), [0, 1]);
    assert!(!empty.half_array().unwrap().is_real());

    let wrong_source = IndexPlan::new(vec![0], vec![1, 1], vec![1], 1, vec![1, 4]);
    assert!(object::read_with_plan_in_context(Some(&runtime), &base, &wrong_source).is_err());
    assert!(object::assign_with_plan_in_context(
        Some(&runtime),
        base.clone(),
        &plan,
        Value::string("not numeric"),
    )
    .is_err());
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    let (denied, ledger, cancellation) = self::runtime(1);
    assert!(object::read_with_plan_in_context(Some(&denied), &base, &plan).is_err());
    cancellation.cancel(CancellationReason::User);
    assert!(object::read_with_plan_in_context(Some(&denied), &base, &plan).is_err());
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn intrinsic_half_indexed_writes_share_dense_growth_and_vector_deletion() {
    use crate::indexing::{
        object,
        plan::{build_assignment_plan, build_index_plan},
        selectors::SliceSelector,
    };
    use runmat_value::{ComplexTensor, HalfArray, ObjectInstance, Tensor};

    let (runtime, ledger, _) = runtime(1 << 20);
    let wrap = |source| {
        Value::Object(ObjectInstance::new_half_unbounded(
            HalfArray::from_value_unbounded(&source).unwrap(),
        ))
    };
    let real = wrap(Value::Tensor(
        Tensor::new(vec![1.0, 2.0, 3.0, -0.0], vec![2, 2]).unwrap(),
    ));
    let growth = build_assignment_plan(
        &[SliceSelector::Scalar(3), SliceSelector::Scalar(2)],
        2,
        &[2, 2],
    )
    .unwrap();
    let tie = 1.0 + 2.0_f64.powi(-11);
    let above = f64::from_bits(tie.to_bits() + 1);
    let updated = object::assign_with_plan_in_context(
        Some(&runtime),
        real.clone(),
        &growth,
        Value::Complex(above, -0.0),
    )
    .unwrap();
    let Value::Object(updated) = updated else {
        panic!("typed half growth");
    };
    let half = updated.half_array().unwrap();
    assert_eq!(half.shape(), [3, 2]);
    let slots = half.as_complex_slice().unwrap();
    assert_eq!(
        slots
            .iter()
            .map(|value| value.0.to_bits())
            .collect::<Vec<_>>(),
        [0x3c00, 0x4000, 0, 0x4200, 0x8000, 0x3c01]
    );
    assert_eq!(slots[5].1.to_bits(), 0x8000);
    let Value::Object(original) = &real else {
        unreachable!()
    };
    assert_eq!(original.half_array().unwrap().shape(), [2, 2]);
    assert!(original.half_array().unwrap().is_real());
    assert!(ledger.snapshot().live_reserved_bytes > 0);
    drop(updated);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    let vector = wrap(Value::ComplexTensor(
        ComplexTensor::new(
            vec![(1.0, -0.0), (2.0, 0.0), (3.0, -0.0), (4.0, 0.0)],
            vec![1, 4],
        )
        .unwrap(),
    ));
    let deletion = build_index_plan(
        &[SliceSelector::LinearIndices {
            values: vec![2, 2, 4].into(),
            output_shape: vec![1, 3].into(),
        }],
        1,
        &[1, 4],
    )
    .unwrap();
    let empty = Value::Tensor(Tensor::zeros(vec![0, 0]));
    let selected =
        object::delete_with_plan_in_context(Some(&runtime), vector.clone(), &deletion, &empty)
            .unwrap();
    let Value::Object(selected) = selected else {
        panic!("typed half deletion");
    };
    let half = selected.half_array().unwrap();
    assert_eq!(half.shape(), [1, 2]);
    assert_eq!(half.as_complex_slice().unwrap()[1].0.to_f64(), 3.0);
    assert_eq!(half.as_complex_slice().unwrap()[1].1.to_bits(), 0x8000);
    let Value::Object(original) = &vector else {
        unreachable!()
    };
    assert_eq!(original.half_array().unwrap().shape(), [1, 4]);
    drop(selected);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    let (denied, ledger, _) = self::runtime(1);
    assert!(
        object::assign_with_plan_in_context(Some(&denied), real, &growth, Value::Num(above))
            .is_err()
    );
    assert!(object::delete_with_plan_in_context(Some(&denied), vector, &deletion, &empty).is_err());
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn half_constructor_uses_original_managed_budget_across_a_pending_conversion_turn() {
    use crate::{
        dispatcher::call_builtin_async_with_outputs_in_context,
        execution::{
            half::{construct_with_budget, filled_with_budget},
            CpuCooperationBudget, CpuCooperationPolicy,
        },
    };
    use futures::executor::block_on;
    use runmat_value::{
        Binary16, ComplexTensor, ExactArrayStorage, HalfArray, IntValue, ObjectInstance,
    };
    use std::{
        future::Future,
        num::NonZeroU64,
        task::{Context, Poll},
    };

    let (runtime, ledger, cancellation) = runtime(1 << 20);
    let call = |arguments: &[Value], requested_outputs| {
        block_on(call_builtin_async_with_outputs_in_context(
            &runtime,
            "half",
            arguments,
            requested_outputs,
        ))
    };
    let input =
        Value::ComplexTensor(ComplexTensor::from_f32(vec![(1.0, -0.0); 6], vec![1, 2, 3]).unwrap());
    let args = std::slice::from_ref(&input);
    assert!(call(args, 2).is_err());
    assert!(call(&[], 1).is_err());
    let unissued = [Value::Object(ObjectInstance::new(
        runmat_types::standard::HALF,
    ))];
    assert_eq!(
        call(&unissued, 1).unwrap_err().identifier(),
        Some("RunMat:half:InvalidInput"),
    );
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    let value = call(args, 1).unwrap();
    let Value::Object(half) = value.value() else {
        panic!("intrinsic half");
    };
    let half = half.half_array().unwrap();
    assert_eq!(half.shape(), [1, 2, 3]);
    assert_eq!(half.as_complex_slice().unwrap()[5].1.to_bits(), 0x8000);
    for (name, extra) in [
        ("isobject", None),
        ("isnumeric", None),
        ("isa", Some(Value::from("half"))),
        ("isa", Some(Value::from("float"))),
    ] {
        let mut args = vec![value.value().clone()];
        args.extend(extra);
        let result = block_on(call_builtin_async_with_outputs_in_context(
            &runtime, name, &args, 1,
        ))
        .unwrap();
        assert_eq!(result.value(), &Value::Bool(true), "{name}");
    }
    assert!(ledger.snapshot().live_reserved_bytes > 0);
    let real_prototype = call(&[Value::Num(-1.0)], 1).unwrap();
    let before_empty = ledger.snapshot().live_reserved_bytes;
    let empty_args = [Value::Num(2.0), Value::Num(0.0), Value::Num(3.0)];
    let empty = block_on(call_builtin_async_with_outputs_in_context(
        &runtime,
        "half.empty",
        &empty_args,
        1,
    ))
    .unwrap();
    let Value::Object(object) = empty.value() else {
        panic!("half.empty must return the intrinsic object")
    };
    let array = object.half_array().unwrap();
    assert_eq!(array.shape(), [2, 0, 3]);
    assert!(array.as_real_slice().unwrap().is_empty());
    assert!(ledger.snapshot().live_reserved_bytes > before_empty);
    drop(empty);
    assert_eq!(ledger.snapshot().live_reserved_bytes, before_empty);
    assert_eq!(
        block_on(call_builtin_async_with_outputs_in_context(
            &runtime,
            "half.empty",
            &[Value::Num(3.0)],
            1,
        ))
        .unwrap_err()
        .identifier(),
        Some("RunMat:empty:NonEmptyShape")
    );
    let (denied_empty, empty_ledger, _) = self::runtime(1);
    assert!(block_on(call_builtin_async_with_outputs_in_context(
        &denied_empty,
        "half.empty",
        &empty_args,
        1,
    ))
    .is_err());
    assert_eq!(empty_ledger.snapshot().live_reserved_bytes, 0);
    for (builtin, expected_bits) in [
        ("zeros", Some(0)),
        ("ones", Some(0x3c00)),
        ("nan", None),
        ("inf", Some(0x7c00)),
    ] {
        let expected_fill = |entry: Binary16| {
            expected_bits.map_or_else(|| entry.is_nan(), |bits| entry.to_bits() == bits)
        };
        let prototype_bytes = ledger.snapshot().live_reserved_bytes;
        let class = runmat_value::CharArray::new_row("half");
        let size = runmat_value::Tensor::new(vec![2.0, 3.0, 4.0], vec![1, 3]).unwrap();
        for (args, shape, complex) in [
            (vec![Value::CharArray(class)], &[1, 1][..], false),
            (
                vec![Value::Num(2.0), Value::string("half")],
                &[2, 2][..],
                false,
            ),
            (
                vec![Value::Tensor(size), Value::string("half")],
                &[2, 3, 4][..],
                false,
            ),
            (
                vec![
                    Value::Num(2.0),
                    Value::Num(3.0),
                    Value::Num(1.0),
                    Value::string("like"),
                    real_prototype.value().clone(),
                ],
                &[2, 3][..],
                false,
            ),
            (
                vec![Value::string("like"), value.value().clone()],
                &[1, 1][..],
                true,
            ),
            (
                vec![
                    Value::Int(IntValue::I64(-2)),
                    Value::Num(3.0),
                    Value::string("like"),
                    value.value().clone(),
                ],
                &[0, 3][..],
                true,
            ),
            (
                vec![
                    Value::Num(2.0),
                    Value::Num(1.0),
                    Value::Num(4.0),
                    Value::string("like"),
                    value.value().clone(),
                ],
                &[2, 1, 4][..],
                true,
            ),
        ] {
            let fill = block_on(call_builtin_async_with_outputs_in_context(
                &runtime, builtin, &args, 1,
            ))
            .unwrap();
            let Value::Object(object) = fill.value() else {
                panic!("{builtin} did not produce a half object")
            };
            let array = object.half_array().unwrap();
            assert_eq!(array.shape(), shape);
            assert_eq!(array.is_real(), !complex);
            let len = shape.iter().product::<usize>();
            if complex {
                let entries = array.as_complex_slice().unwrap();
                assert_eq!(entries.len(), len);
                assert!(entries
                    .iter()
                    .all(|entry| expected_fill(entry.0) && entry.1.to_bits() == 0));
            } else {
                let entries = array.as_real_slice().unwrap();
                assert_eq!(entries.len(), len);
                assert!(entries.iter().copied().all(expected_fill));
            }
            assert!(ledger.snapshot().live_reserved_bytes > prototype_bytes);
            drop(fill);
            assert_eq!(ledger.snapshot().live_reserved_bytes, prototype_bytes);
        }
        let forged = [Value::string("like"), unissued[0].clone()];
        assert!(block_on(call_builtin_async_with_outputs_in_context(
            &runtime, builtin, &forged, 1
        ))
        .is_err());
        let exceeds_budget = [Value::Num(4096.0), Value::string("half")];
        assert!(block_on(call_builtin_async_with_outputs_in_context(
            &runtime,
            builtin,
            &exceeds_budget,
            1
        ))
        .is_err());
        assert_eq!(ledger.snapshot().live_reserved_bytes, prototype_bytes);
        let unsupported_gpu = [
            Value::Num(2.0),
            Value::string("half"),
            Value::string("gpuArray"),
        ];
        assert!(block_on(call_builtin_async_with_outputs_in_context(
            &runtime,
            builtin,
            &unsupported_gpu,
            1
        ))
        .is_err());
        assert_eq!(ledger.snapshot().live_reserved_bytes, prototype_bytes);
    }
    drop(real_prototype);
    let prototype_bytes = ledger.snapshot().live_reserved_bytes;
    for (args, shape, complex, bits) in [
        (vec![Value::from("half")], [1, 1], false, &[0x3c00][..]),
        (
            vec![
                Value::Tensor(runmat_value::Tensor::new(vec![3.0, 2.0], vec![1, 2]).unwrap()),
                Value::from("half"),
            ],
            [3, 2],
            false,
            &[0x3c00, 0, 0, 0, 0x3c00, 0][..],
        ),
        (
            vec![
                Value::Num(2.0),
                Value::Num(3.0),
                Value::from("like"),
                value.value().clone(),
            ],
            [2, 3],
            true,
            &[0x3c00, 0, 0, 0x3c00, 0, 0][..],
        ),
        (
            vec![
                Value::Num(0.0),
                Value::Num(2.0),
                Value::from("like"),
                value.value().clone(),
            ],
            [0, 2],
            true,
            &[][..],
        ),
    ] {
        let result = block_on(call_builtin_async_with_outputs_in_context(
            &runtime, "eye", &args, 1,
        ))
        .unwrap();
        let identity = crate::execution::half::prototype(result.value()).unwrap();
        assert_eq!(identity.shape(), shape);
        assert_eq!(identity.is_real(), !complex);
        if let Some(values) = identity.as_real_slice() {
            assert_eq!(values.len(), bits.len());
            assert!(values
                .iter()
                .zip(bits)
                .all(|(value, &bits)| value.to_bits() == bits));
        } else {
            let values = identity.as_complex_slice().unwrap();
            assert_eq!(values.len(), bits.len());
            assert!(values
                .iter()
                .zip(bits)
                .all(|(value, &bits)| { value.0.to_bits() == bits && value.1.to_bits() == 0 }));
        }
        assert!(ledger.snapshot().live_reserved_bytes > prototype_bytes);
        drop(result);
        assert_eq!(ledger.snapshot().live_reserved_bytes, prototype_bytes);
    }
    let forged = [Value::from("like"), unissued[0].clone()];
    assert!(block_on(call_builtin_async_with_outputs_in_context(
        &runtime, "eye", &forged, 1
    ))
    .is_err());
    drop(value);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    let bits = [0x8000, 0x0001, 0x7d42, 0x7bff];
    let binary16 = HalfArray::from_shared_real(
        SharedShape::new_unmanaged(vec![1, 2, 2]),
        ExactArrayStorage::shared_unbounded(bits.into_iter().map(Binary16::from_bits).collect()),
    )
    .unwrap();
    let existing = Value::Object(ObjectInstance::new_half_unbounded(binary16));
    let reconverted = call(&[existing], 1).unwrap();
    let Value::Object(result) = reconverted.value() else {
        panic!("an issued half operand converts to half");
    };
    let result = result.half_array().unwrap();
    assert_eq!(result.shape(), [1, 2, 2]);
    for (component, expected) in result.as_real_slice().unwrap().iter().zip(bits) {
        assert_eq!(component.to_bits(), expected);
    }
    drop(reconverted);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    for (source, expected) in [
        (Value::Bool(true), 0x3c00),
        (Value::Int(IntValue::U64(u64::MAX)), 0x7c00),
        (Value::Num(-0.0), 0x8000),
    ] {
        let value = call(&[source], 1).unwrap();
        let Value::Object(object) = value.value() else {
            panic!("intrinsic binary16 scalar");
        };
        let half = object.half_array().unwrap();
        assert_eq!(half.shape(), [1, 1]);
        assert_eq!(half.as_real_slice().unwrap()[0].to_bits(), expected);
    }

    // This value rounds down if conversion first goes through single.
    // The public constructor must round each original binary64 component.
    let above_tie = 1.0 + 2.0_f64.powi(-11) + 2.0_f64.powi(-40);
    let source = Value::ComplexTensor(
        ComplexTensor::new(vec![(above_tie, -above_tie)], vec![1, 1]).unwrap(),
    );
    let value = call(&[source], 1).unwrap();
    let widened = block_on(call_builtin_async_with_outputs_in_context(
        &runtime,
        "double",
        std::slice::from_ref(value.value()),
        1,
    ))
    .unwrap();
    let Value::ComplexTensor(widened_tensor) = widened.value() else {
        panic!("complex widening must keep both rounded components");
    };
    let pair = widened_tensor.as_f64_slice().unwrap()[0];
    let rounded = 1.0 + 2.0_f64.powi(-10);
    assert_eq!((pair.0, pair.1), (rounded, -rounded));
    drop(widened);
    drop(value);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    // Three dimension writes and one element fill the original quantum.
    // Cancel while the final typed payload is staged but not yet published.
    let budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(4).unwrap()),
        cancellation.token(),
        || Box::pin(futures::future::pending()),
    );
    let mut pending = std::pin::pin!(construct_with_budget(&runtime, &input, budget));
    let mut cx = Context::from_waker(futures::task::noop_waker_ref());
    assert!(pending.as_mut().poll(&mut cx).is_pending());
    assert!(ledger.snapshot().live_reserved_bytes > 0);
    cancellation.cancel(CancellationReason::User);
    let Poll::Ready(Err(error)) = pending.as_mut().poll(&mut cx) else {
        panic!("cancellation must retire the pending half output");
    };
    assert!(error
        .identifier()
        .is_some_and(|id| id.ends_with(":Cancelled")));
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    // The own-shape fill uses the same selected cooperative builder, and
    // managed reservations refund if it is canceled before publication.
    let (fill_runtime, fill_ledger, fill_cancellation) = self::runtime(1 << 20);
    let budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(4).unwrap()),
        fill_cancellation.token(),
        || Box::pin(futures::future::pending()),
    );
    let mut pending = std::pin::pin!(filled_with_budget(
        Some(&fill_runtime),
        &[1, 2, 3],
        true,
        Binary16::ONE,
        Some(budget),
    ));
    assert!(pending.as_mut().poll(&mut cx).is_pending());
    assert!(fill_ledger.snapshot().live_reserved_bytes > 0);
    fill_cancellation.cancel(CancellationReason::User);
    let Poll::Ready(Err(error)) = pending.as_mut().poll(&mut cx) else {
        panic!("cancellation must retire the pending filled array");
    };
    assert!(error
        .identifier()
        .is_some_and(|id| id.ends_with(":Cancelled")));
    assert_eq!(fill_ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn intrinsic_half_predicates_preserve_complex_storage_shape_and_managed_masks() {
    use crate::{call::FunctionArgumentView, dispatcher::call_builtin_async_in_context};
    use futures::executor::block_on;
    use runmat_value::{ComplexTensor, ObjectInstance, StringElement, Tensor};

    let (runtime, ledger, _) = runtime(1 << 20);
    let make_half = |source| {
        block_on(runtime.construct_half_value(
            FunctionArgumentView::from_slice(std::slice::from_ref(&source)),
            1,
        ))
        .unwrap()
    };
    let half = make_half(Value::ComplexTensor(
        ComplexTensor::new(
            vec![
                (-0.0, 0.0),
                (f64::INFINITY, f64::NAN),
                (f64::NAN, -0.0),
                (2.0_f64.powi(-24), -0.0),
            ],
            vec![2, 1, 2],
        )
        .unwrap(),
    ));
    let args = std::slice::from_ref(half.value());
    let call = |name| block_on(call_builtin_async_in_context(&runtime, name, args)).unwrap();
    let retained = ledger.snapshot().live_reserved_bytes;
    for (name, expected) in [
        ("isnan", [0, 1, 1, 0]),
        ("isinf", [0, 1, 0, 0]),
        ("isfinite", [1, 0, 0, 1]),
    ] {
        let result = call(name);
        let Value::LogicalArray(result) = result.value() else {
            panic!("{name}(half) must return a shaped logical mask");
        };
        assert_eq!(result.shape.as_slice(), [2, 1, 2]);
        assert_eq!(result.data.as_slice(), expected);
        assert!(ledger.snapshot().live_reserved_bytes > retained);
    }
    assert_eq!(ledger.snapshot().live_reserved_bytes, retained);
    assert_eq!(call("allfinite").value(), &Value::Bool(false));
    assert_eq!(call("isnumeric").value(), &Value::Bool(true));
    assert_eq!(call("isobject").value(), &Value::Bool(true));
    let isa = |value: &Value, class: &str| {
        block_on(call_builtin_async_in_context(
            &runtime,
            "isa",
            &[
                value.clone(),
                Value::String(StringElement::Text(class.into())),
            ],
        ))
        .unwrap()
    };
    for class in ["half", "numeric", "float"] {
        assert_eq!(isa(half.value(), class).value(), &Value::Bool(true));
    }
    assert_eq!(isa(half.value(), "integer").value(), &Value::Bool(false));
    let unissued = Value::Object(ObjectInstance::new(runmat_types::standard::HALF));
    assert_eq!(isa(&unissued, "numeric").value(), &Value::Bool(false));
    assert_eq!(isa(&unissued, "float").value(), &Value::Bool(false));

    let scalar = make_half(Value::Complex(1.0, -0.0));
    let args = std::slice::from_ref(scalar.value());
    let call = |name| block_on(call_builtin_async_in_context(&runtime, name, args)).unwrap();
    assert_eq!(call("isreal").value(), &Value::Bool(false));
    assert_eq!(call("isfinite").value(), &Value::Bool(true));
    let conversion_error = |input: &Value, reason: &str| {
        let error = block_on(call_builtin_async_in_context(
            &runtime,
            "logical",
            std::slice::from_ref(input),
        ))
        .unwrap_err();
        assert_eq!(
            error.identifier(),
            Some("RunMat:logical:ConversionNotPossible")
        );
        assert!(error.message().contains(reason), "{error}");
    };
    conversion_error(scalar.value(), "complex");
    let zero = make_half(Value::Num(-0.0));
    assert_eq!(
        block_on(call_builtin_async_in_context(
            &runtime,
            "logical",
            std::slice::from_ref(zero.value()),
        ))
        .unwrap()
        .value(),
        &Value::Bool(false),
    );
    drop(zero);

    let real = make_half(Value::Tensor(
        Tensor::new(
            vec![0.0, -0.0, 2.0_f64.powi(-24), f64::NEG_INFINITY],
            vec![2, 1, 2],
        )
        .unwrap(),
    ));
    let before = ledger.snapshot().live_reserved_bytes;
    let logical = block_on(call_builtin_async_in_context(
        &runtime,
        "logical",
        std::slice::from_ref(real.value()),
    ))
    .unwrap();
    let Value::LogicalArray(cast) = logical.value() else {
        panic!("logical conversion must retain the half dimensions");
    };
    assert_eq!(cast.shape.as_slice(), [2, 1, 2]);
    assert_eq!(cast.data.as_slice(), [0, 0, 1, 1]);
    assert!(ledger.snapshot().live_reserved_bytes > before);
    drop(logical);
    let nan = make_half(Value::Tensor(
        Tensor::new(vec![1.0, 0.0, f64::NAN, 2.0], vec![2, 2]).unwrap(),
    ));
    let before = ledger.snapshot().live_reserved_bytes;
    conversion_error(nan.value(), "NaN");
    assert_eq!(ledger.snapshot().live_reserved_bytes, before);
    drop(nan);

    let empty = make_half(Value::Tensor(Tensor::new(vec![], vec![0, 2, 3]).unwrap()));
    let args = std::slice::from_ref(empty.value());
    let call = |name| block_on(call_builtin_async_in_context(&runtime, name, args)).unwrap();
    assert_eq!(call("isreal").value(), &Value::Bool(true));
    assert_eq!(call("allfinite").value(), &Value::Bool(true));
    for name in ["isfinite", "logical"] {
        let result = call(name);
        let Value::LogicalArray(mask) = result.value() else {
            panic!("{name}: empty half must return a shaped logical mask");
        };
        assert_eq!(mask.shape.as_slice(), [0, 2, 3]);
        assert!(mask.data.as_slice().is_empty());
    }

    let (denied, denied_ledger, _) = self::runtime(1);
    assert!(block_on(call_builtin_async_in_context(
        &denied,
        "isfinite",
        std::slice::from_ref(half.value()),
    ))
    .is_err());
    assert!(block_on(call_builtin_async_in_context(
        &denied,
        "logical",
        std::slice::from_ref(real.value()),
    ))
    .is_err());
    assert_eq!(denied_ledger.snapshot().live_reserved_bytes, 0);
    drop((real, empty, scalar, half));
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn intrinsic_half_unary_signs_preserve_bits_and_charge_selected_output() {
    use crate::{
        context::host_allocation::HostAllocationPlan,
        dispatcher::call_builtin_async_in_context,
        unary_arithmetic::{evaluate_in_context, UnaryArithmeticOperation},
    };
    use futures::executor::block_on;
    use runmat_value::{Binary16, ComplexElement, ExactArrayStorage, HalfArray, ObjectInstance};

    let shape = SharedShape::new_unmanaged(vec![1, 2, 2]);
    let source_components = [
        ComplexElement(Binary16::ZERO, Binary16::from_bits(0x8000)),
        ComplexElement(Binary16::INFINITY, Binary16::from_bits(0x0001)),
        ComplexElement(Binary16::from_bits(0x7d13), Binary16::from_bits(0xfe62)),
        ComplexElement(Binary16::ONE, Binary16::ZERO),
    ];
    let source = Value::Object(ObjectInstance::new_half_unbounded(
        HalfArray::from_shared_complex(
            shape.clone(),
            ExactArrayStorage::shared_unbounded(source_components.to_vec()),
        )
        .unwrap(),
    ));
    let (denied, denied_ledger, _) = runtime(1);
    assert!(block_on(evaluate_in_context(
        Some(&denied),
        UnaryArithmeticOperation::Minus,
        source.clone(),
    ))
    .is_err());
    assert_eq!(denied_ledger.snapshot().live_claimed_bytes, 0);
    assert!(!shape.is_admitted());

    let shape_charge = HostAllocationPlan::retained_exact_output_bytes(
        shape.unclaimed_shared_bytes().unwrap().unwrap() as u64,
        1,
    )
    .unwrap();
    let (runtime, ledger, cancellation) = runtime(1 << 20);
    let args = std::slice::from_ref(&source);
    let positive = block_on(call_builtin_async_in_context(&runtime, "uplus", args)).unwrap();
    let Value::Object(original) = &source else {
        unreachable!()
    };
    let Value::Object(plus) = positive.value() else {
        panic!("unary plus must preserve half");
    };
    assert!(std::ptr::eq(
        plus.half_array().unwrap(),
        original.half_array().unwrap()
    ));
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);

    let result = block_on(call_builtin_async_in_context(&runtime, "uminus", args)).unwrap();
    let Value::Object(negated) = result.value() else {
        panic!("unary minus must preserve half");
    };
    let negated = negated.half_array().unwrap();
    assert_eq!(negated.shape(), [1, 2, 2]);
    assert_eq!(
        negated.shared_shape().shared_storage_identity(),
        shape.shared_storage_identity()
    );
    for (after, before) in negated
        .as_complex_slice()
        .unwrap()
        .iter()
        .zip(source_components)
    {
        assert_eq!(after.0.to_bits(), before.0.to_bits() ^ 0x8000);
        assert_eq!(after.1.to_bits(), before.1.to_bits() ^ 0x8000);
    }
    assert!(ledger.snapshot().live_claimed_bytes > shape_charge);
    drop(result);
    assert_eq!(ledger.snapshot().live_claimed_bytes, shape_charge);
    cancellation.cancel(CancellationReason::User);
    assert!(block_on(evaluate_in_context(
        Some(&runtime),
        UnaryArithmeticOperation::Plus,
        source.clone(),
    ))
    .is_err());
    drop((positive, source, shape));
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);

    let real = Value::Object(ObjectInstance::new_half_unbounded(
        HalfArray::from_value_unbounded(&Value::Num(-0.0)).unwrap(),
    ));
    let result = block_on(evaluate_in_context(
        None,
        UnaryArithmeticOperation::Minus,
        real,
    ))
    .unwrap();
    let Value::Object(negated) = result.value() else {
        panic!("ordinary unary minus must preserve real half");
    };
    assert_eq!(
        negated.half_array().unwrap().as_real_slice().unwrap()[0].to_bits(),
        0x0000
    );
}

#[test]
fn intrinsic_half_additive_broadcast_rounds_once_and_owns_selected_output() {
    use crate::dispatcher::call_builtin_async_in_context;
    use futures::executor::block_on;
    use runmat_value::{Binary16, ComplexElement, ExactArrayStorage, HalfArray, ObjectInstance};

    let real = |values: &[u16], shape: Vec<usize>| {
        Value::Object(ObjectInstance::new_half_unbounded(
            HalfArray::from_shared_real(
                SharedShape::new_unmanaged(shape),
                ExactArrayStorage::shared_unbounded(
                    values.iter().copied().map(Binary16::from_bits).collect(),
                ),
            )
            .unwrap(),
        ))
    };
    let args = [
        real(&[0x3c00, 0x3c01], vec![2, 1]),
        real(&[0x1000, 0x0001], vec![1, 1, 2]),
    ];
    let (selected, ledger, _) = runtime(1 << 20);
    let call =
        |name: &str, args: &[Value]| block_on(call_builtin_async_in_context(&selected, name, args));
    for (name, expected) in [
        ("plus", [0x3c00, 0x3c02, 0x3c00, 0x3c01]),
        ("minus", [0x3bff, 0x3c00, 0x3c00, 0x3c01]),
    ] {
        let result = call(name, &args).unwrap();
        let Value::Object(half) = result.value() else {
            panic!("binary16 arithmetic must preserve the half class");
        };
        let half = half.half_array().unwrap();
        assert_eq!(half.shape(), [2, 1, 2]);
        for (component, bits) in half.as_real_slice().unwrap().iter().zip(expected) {
            assert_eq!(component.to_bits(), bits);
        }
        assert!(ledger.snapshot().live_claimed_bytes > 0);
    }
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    let complex = Value::Object(ObjectInstance::new_half_unbounded(
        HalfArray::from_shared_complex(
            SharedShape::new_unmanaged(vec![1, 1]),
            ExactArrayStorage::shared_unbounded(vec![ComplexElement(
                Binary16::from_bits(0x7d13),
                Binary16::ONE,
            )]),
        )
        .unwrap(),
    ));
    let complex_args = [args[0].clone(), complex];
    let result = call("minus", &complex_args).unwrap();
    let Value::Object(half) = result.value() else {
        panic!("complex binary16 arithmetic must preserve the half class");
    };
    let half = half.half_array().unwrap();
    assert_eq!(half.shape(), [2, 1]);
    for component in half.as_complex_slice().unwrap() {
        assert_eq!(component.0.to_bits(), 0x7f13);
        assert_eq!(component.1.to_bits(), 0xbc00);
    }
    drop(result);
    let empty_args = [real(&[], vec![0, 1]), args[1].clone()];
    let result = call("plus", &empty_args).unwrap();
    let Value::Object(half) = result.value() else {
        panic!("empty binary16 arithmetic must preserve the half class");
    };
    let half = half.half_array().unwrap();
    assert_eq!(half.shape(), [0, 1, 2]);
    assert!(half.as_real_slice().unwrap().is_empty());
    drop(result);

    // A double operand is converted to half first; the result stays half.
    let mixed = [args[0].clone(), Value::Num(1.0)];
    let result = call("plus", &mixed).unwrap();
    let Value::Object(half) = result.value() else {
        panic!("mixed half/double arithmetic must produce half");
    };
    assert!(half.half_array().is_some());
    drop(result);
    let mixed = [args[0].clone(), Value::Bool(true)];
    assert_eq!(
        call("plus", &mixed).unwrap_err().identifier(),
        Some("RunMat:plus:InvalidInput")
    );
    let invalid = [args[0].clone(), real(&[0, 0, 0], vec![3, 1])];
    assert_eq!(
        call("minus", &invalid).unwrap_err().identifier(),
        Some("RunMat:minus:SizeMismatch")
    );
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    let (denied, ledger, _) = runtime(1);
    assert!(block_on(call_builtin_async_in_context(&denied, "plus", &args)).is_err());
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn intrinsic_half_complex_components_preserve_bits_shape_and_selected_claims() {
    use crate::dispatcher::call_builtin_async_in_context;
    use futures::executor::block_on;
    use runmat_value::{
        Binary16, ComplexElement, ExactArrayStorage, HalfArray, IntValue, NumericDType,
        ObjectInstance,
    };

    let shape = SharedShape::new_unmanaged(vec![1, 2, 2]);
    let bits = [
        (0x8000, 0),
        (0x7d13, 0xfe62),
        (0x7c00, 0x8001),
        (0x3c00, 0x8000),
    ];
    let source = Value::Object(ObjectInstance::new_half_unbounded(
        HalfArray::from_shared_complex(
            shape.clone(),
            ExactArrayStorage::shared_unbounded(
                bits.into_iter()
                    .map(|(re, im)| {
                        ComplexElement(Binary16::from_bits(re), Binary16::from_bits(im))
                    })
                    .collect(),
            ),
        )
        .unwrap(),
    ));
    let (runtime, ledger, _) = runtime(1 << 20);
    let call = |name: &str, input: &Value| {
        block_on(call_builtin_async_in_context(
            &runtime,
            name,
            std::slice::from_ref(input),
        ))
        .unwrap()
    };
    let real = call("real", &source);
    let imag = call("imag", &source);
    let conjugate = call("conj", &source);
    for (output, index) in [(&real, 0), (&imag, 1)] {
        let Value::Object(output) = output.value() else {
            panic!("half projection must keep its numeric class");
        };
        let output = output.half_array().unwrap();
        assert_eq!(output.shape(), [1, 2, 2]);
        assert_eq!(
            output.shared_shape().shared_storage_identity(),
            shape.shared_storage_identity()
        );
        for (component, (re, im)) in output.as_real_slice().unwrap().iter().zip(bits) {
            assert_eq!(component.to_bits(), if index == 0 { re } else { im });
        }
    }
    let Value::Object(output) = conjugate.value() else {
        panic!("half conjugate must keep its numeric class");
    };
    let output = output.half_array().unwrap();
    assert_eq!(output.shape(), [1, 2, 2]);
    for (component, (re, im)) in output.as_complex_slice().unwrap().iter().zip(bits) {
        assert_eq!(
            (component.0.to_bits(), component.1.to_bits()),
            (re, im ^ 0x8000)
        );
    }

    let Value::Object(real_input) = real.value() else {
        unreachable!()
    };
    let live = ledger.snapshot().live_claimed_bytes;
    for name in ["real", "conj"] {
        let output = call(name, real.value());
        let Value::Object(output) = output.value() else {
            panic!("real half is an identity for {name}");
        };
        assert!(std::ptr::eq(
            output.half_array().unwrap(),
            real_input.half_array().unwrap()
        ));
        assert_eq!(ledger.snapshot().live_claimed_bytes, live);
    }
    let zeros = call("imag", real.value());
    let Value::Object(output) = zeros.value() else {
        panic!("imag(real half) must be typed half zeros");
    };
    let output = output.half_array().unwrap();
    assert_eq!(output.shape(), [1, 2, 2]);
    assert!(output
        .as_real_slice()
        .unwrap()
        .iter()
        .all(|value| value.to_bits() == 0));

    // Exercise the registered constructor and sqrt, including array-wide
    // complexity promotion and exact binary16 rounding after root evaluation.
    let tensor = |values| Value::Tensor(runmat_value::Tensor::new(values, vec![1, 2, 2]).unwrap());
    for (radicands, real_bits, complex_bits) in [
        (
            tensor(vec![-0.0, 2.0, 2.0_f64.powi(-24), f64::INFINITY]),
            Some([0, 0x3da8, 0x0c00, 0x7c00]),
            None,
        ),
        (
            tensor(vec![4.0, -9.0, -0.0, f64::INFINITY]),
            None,
            Some([(0x4000, 0), (0, 0x4200), (0, 0), (0x7c00, 0)]),
        ),
        (
            Value::ComplexTensor(
                runmat_value::ComplexTensor::new(
                    vec![(3.0, -4.0), (3.0, 4.0), (4.0, -0.0), (-4.0, 0.0)],
                    vec![1, 2, 2],
                )
                .unwrap(),
            ),
            None,
            Some([(0x4000, 0xbc00), (0x4000, 0x3c00), (0x4000, 0), (0, 0x4000)]),
        ),
    ] {
        let input = call("half", &radicands);
        let Value::Object(input_half) = input.value() else {
            panic!("expected issued half radicands");
        };
        let retained = ledger.snapshot().live_claimed_bytes;
        let result = call("sqrt", input.value());
        let Value::Object(result_half) = result.value() else {
            panic!("sqrt must retain half");
        };
        let result_half = result_half.half_array().unwrap();
        assert_eq!(result_half.shape(), [1, 2, 2]);
        assert_eq!(
            result_half.shared_shape().shared_storage_identity(),
            input_half
                .half_array()
                .unwrap()
                .shared_shape()
                .shared_storage_identity()
        );
        if let Some(bits) = real_bits {
            for (value, expected) in result_half.as_real_slice().unwrap().iter().zip(bits) {
                assert_eq!(value.to_bits(), expected);
            }
        } else {
            for (value, expected) in result_half
                .as_complex_slice()
                .unwrap()
                .iter()
                .zip(complex_bits.unwrap())
            {
                assert_eq!((value.0.to_bits(), value.1.to_bits()), expected);
            }
        }
        assert!(ledger.snapshot().live_claimed_bytes > retained);
        drop(result);
        assert_eq!(ledger.snapshot().live_claimed_bytes, retained);
    }

    let scalar = Value::Object(ObjectInstance::new_half_unbounded(
        HalfArray::from_value_unbounded(&Value::Num(2.5)).unwrap(),
    ));
    let empty = Value::Object(ObjectInstance::new_half_unbounded(
        HalfArray::from_value_unbounded(&Value::Tensor(
            runmat_value::Tensor::new(vec![], vec![0, 2, 3]).unwrap(),
        ))
        .unwrap(),
    ));
    for (name, dtype, max) in [
        ("int8", NumericDType::I8, IntValue::I8(i8::MAX)),
        ("int16", NumericDType::I16, IntValue::I16(i16::MAX)),
        ("int32", NumericDType::I32, IntValue::I32(i32::MAX)),
        ("int64", NumericDType::I64, IntValue::I64(i64::MAX)),
        ("uint8", NumericDType::U8, IntValue::U8(u8::MAX)),
        ("uint16", NumericDType::U16, IntValue::U16(u16::MAX)),
        ("uint32", NumericDType::U32, IntValue::U32(u32::MAX)),
        ("uint64", NumericDType::U64, IntValue::U64(u64::MAX)),
    ] {
        let before = ledger.snapshot().live_claimed_bytes;
        let converted = call(name, &source);
        let Value::ComplexTensor(result) = converted.value() else {
            panic!("{name} must preserve complexity");
        };
        assert_eq!(result.shape(), [1, 2, 2]);
        assert_eq!(result.numeric_dtype(), dtype);
        let storage = result.integer_storage().unwrap();
        assert_eq!(storage.real().value_at(2), Some(max));
        assert!(storage
            .imag()
            .exact_values()
            .iter()
            .all(|value| value.to_i64() == 0));
        assert!(ledger.snapshot().live_claimed_bytes > before);
        let real = call(name, real.value());
        let Value::Tensor(result) = real.value() else {
            panic!("{name} must preserve a real array's shape");
        };
        assert_eq!(result.shape(), [1, 2, 2]);
        assert_eq!(result.numeric_dtype(), dtype);
        assert_eq!(
            result
                .integer_storage()
                .unwrap()
                .value_at(1)
                .unwrap()
                .to_i64(),
            0
        );
        let typed_empty = call(name, &empty);
        let Value::Tensor(result) = typed_empty.value() else {
            panic!("{name} must preserve a typed empty");
        };
        assert_eq!(result.shape(), [0, 2, 3]);
        assert_eq!(result.numeric_dtype(), dtype);
        let scalar = call(name, &scalar);
        let Value::Int(result) = scalar.value() else {
            panic!("{name} must return a typed scalar");
        };
        assert_eq!(NumericDType::from(result.integer_class()), dtype);
        assert_eq!(result.to_i64(), 3);
        drop((converted, real, typed_empty, scalar));
        assert_eq!(ledger.snapshot().live_claimed_bytes, before);
    }

    assert!(shape.is_admitted());
    drop((conjugate, real, imag, zeros, source, shape));
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn builtin_families_preserve_concrete_slots_under_managed_admission() {
    use runmat_types::standard::{
        DROPOUT_LAYER_CLASS, INPUT_LAYER_CLASS, UNIT_TEST_LOGGED_RECORD,
        UNIT_TEST_QUALIFICATION_RECORD,
    };
    for (family, first, second) in [
        (
            BuiltinObjectArrayFamily::Layer,
            INPUT_LAYER_CLASS,
            DROPOUT_LAYER_CLASS,
        ),
        (
            BuiltinObjectArrayFamily::DiagnosticRecord,
            UNIT_TEST_QUALIFICATION_RECORD,
            UNIT_TEST_LOGGED_RECORD,
        ),
    ] {
        assert_builtin_family_admission(family, first, second);
    }
}

fn assert_builtin_family_admission(
    family: BuiltinObjectArrayFamily,
    first: runmat_types::StaticClassIdentity,
    second: runmat_types::StaticClassIdentity,
) {
    let (runtime, ledger, _) = runtime(1 << 20);
    let a = Value::Object(runmat_value::ObjectInstance::new(first.owned()));
    let b = Value::Object(runmat_value::ObjectInstance::new(second.owned()));
    assert!(ObjectArray::new(
        family.root().owned(),
        vec![a.clone(), b.clone()],
        vec![2, 1]
    )
    .is_err());
    let mut destination = ObjectArrayConstruction::new(
        Some(&runtime),
        Class::BuiltinFamily(family, family.root()),
        2,
        &[2, 1],
        std::iter::empty(),
        false,
    )
    .unwrap();
    assert!(destination.push(Value::Num(1.0)).is_err());
    destination.push(a.clone()).unwrap();
    destination.push(b.clone()).unwrap();
    let result = destination.finish().unwrap();
    let Value::ObjectArray(array) = result.value() else {
        panic!("typed family array")
    };
    assert_eq!(array.builtin_family(), Some(family));
    assert_eq!(array.admitted_builtin_family(), Some(family));
    assert_eq!(array.data(), &[a, b.clone()]);
    let empty = select(array, std::iter::empty(), &[1, 0], Some(&runtime)).unwrap();
    let Value::ObjectArray(empty_array) = empty.value() else {
        panic!("typed empty family array")
    };
    assert_eq!(empty_array.builtin_family(), Some(family));
    assert!(empty_array.is_empty());
    let selected = select(array, [1, 1].into_iter(), &[1, 2], Some(&runtime)).unwrap();
    let Value::ObjectArray(array) = selected.value() else {
        panic!("typed concrete array")
    };
    assert!(array.class_name().is(second));
    assert_eq!(array.data(), &[b.clone(), b]);
    assert_eq!(array.admitted_builtin_family(), Some(family));
    if family == BuiltinObjectArrayFamily::DiagnosticRecord {
        let concrete_empty = select(array, std::iter::empty(), &[1, 0], Some(&runtime)).unwrap();
        let Value::ObjectArray(concrete_empty) = concrete_empty.value() else {
            panic!("concrete empty family array");
        };
        assert!(concrete_empty.class_name().is(second));
        assert!(crate::testing::admits_diagnostic_record_array(
            concrete_empty
        ));
        for class in [second, family.root()] {
            let nominal = ObjectArray::empty(class.owned(), vec![1, 0]).unwrap();
            assert!(!crate::testing::admits_diagnostic_record_array(&nominal));
            let nominal = select(&nominal, std::iter::empty(), &[1, 0], Some(&runtime)).unwrap();
            let Value::ObjectArray(nominal) = nominal.value() else {
                panic!("ordinary empty object array");
            };
            assert!(!crate::testing::admits_diagnostic_record_array(nominal));
        }
    }
    assert!(ledger.snapshot().live_reserved_bytes > 0);
    drop((result, selected, empty));
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}
