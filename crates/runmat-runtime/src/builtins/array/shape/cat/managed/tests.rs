use super::*;
use crate::context::host_effect::ManagedHostEffectLedger;
use crate::context::{
    ParallelCapability, RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
};
use runmat_value::{ComplexTensor, IntegerComplexStorage, IntegerStorage, LogicalArray, Tensor};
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
fn exact_dense_cat_categories_retain_claims_and_refund() {
    let ledger = ManagedHostEffectLedger::new(1 << 20);
    let context = runtime(&ledger);
    let single = Value::Tensor(Tensor::from_f32(vec![1.0, 2.0], vec![2, 1]).unwrap());
    let numerical_value = numeric(
        &context,
        1,
        FunctionArgumentView::from_slice(&[single.clone(), single]),
    )
    .unwrap();
    let Value::Tensor(numerical) = &numerical_value else {
        panic!("single tensor output")
    };
    assert_eq!(numerical.shape(), &[2, 2]);
    assert_eq!(
        numerical.as_f32_slice(),
        Some([1.0, 2.0, 1.0, 2.0].as_slice())
    );

    let logical_input = Value::LogicalArray(LogicalArray::new(vec![1, 0], vec![2, 1]).unwrap());
    let logical_value = logical(
        &context,
        1,
        FunctionArgumentView::from_slice(&[logical_input.clone(), logical_input]),
    )
    .unwrap();
    let Value::LogicalArray(logical) = &logical_value else {
        panic!("logical output")
    };
    assert_eq!(logical.data.as_slice(), &[1, 0, 1, 0]);

    let paired = Value::ComplexTensor(
        ComplexTensor::new_integer(
            IntegerComplexStorage::new(
                IntegerStorage::U64(vec![u64::MAX]),
                IntegerStorage::U64(vec![7]),
            )
            .unwrap(),
            vec![1, 1],
        )
        .unwrap(),
    );
    let complex_value = complex(
        &context,
        1,
        FunctionArgumentView::from_slice(&[paired.clone(), paired]),
    )
    .unwrap();
    let Value::ComplexTensor(complex_output) = &complex_value else {
        panic!("paired output")
    };
    let storage = complex_output
        .integer_storage()
        .expect("exact paired output");
    assert_eq!(
        storage.real(),
        &IntegerStorage::U64(vec![u64::MAX, u64::MAX])
    );
    assert_eq!(storage.imag(), &IntegerStorage::U64(vec![7, 7]));

    let characters = character(
        &context,
        1,
        FunctionArgumentView::from_slice(&[
            Value::CharArray(
                CharArray::from_code_units(
                    [0xD800, 0xDC00]
                        .map(runmat_value::Utf16CodeUnit::from_raw)
                        .to_vec(),
                    1,
                    2,
                )
                .unwrap(),
            ),
            Value::Num(65535.0),
        ]),
    )
    .unwrap();
    let Value::CharArray(chars) = &characters else {
        panic!("character output")
    };
    assert_eq!(chars.shape(), &[1, 3]);
    assert_eq!(
        chars
            .data()
            .iter()
            .map(|unit| unit.raw())
            .collect::<Vec<_>>(),
        vec![0xD800, 0xDC00, 0xFFFF]
    );
    assert_eq!(std::mem::size_of_val(chars.data()), 6);
    let rank_one = CharArray::from_unicode_scalars_with_shape(vec!['x', 'y'], vec![2]).unwrap();
    let empty = CharArray::from_unicode_scalars_with_shape(Vec::new(), Vec::new()).unwrap();
    let normalized = character(
        &context,
        1,
        FunctionArgumentView::from_slice(&[
            Value::CharArray(empty.clone()),
            Value::CharArray(rank_one.clone()),
            Value::CharArray(CharArray::new_row("z")),
        ]),
    )
    .unwrap();
    let Value::CharArray(normalized_chars) = &normalized else {
        panic!("normalized character output")
    };
    assert_eq!(normalized_chars.shape(), &[1, 3]);
    assert_eq!(
        runmat_value::decode_utf16_code_units(normalized_chars.data())
            .expect("valid UTF-16 fixture text"),
        "xyz"
    );
    let ordinary = super::super::cat_host_values(
        1,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::CharArray(empty),
            Value::CharArray(rank_one),
            Value::CharArray(CharArray::new_row("z")),
        ]),
        &super::super::LikeSpec::default(),
        None,
    )
    .unwrap();
    assert_eq!(ordinary, normalized);
    let char_alias = characters.clone();
    let selected = futures::executor::block_on(super::super::cat_builtin(
        Some(runtime(&ledger)),
        Value::Num(2.0),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::CharArray(
                CharArray::from_code_units(
                    [0xD800, 0xDC00]
                        .map(runmat_value::Utf16CodeUnit::from_raw)
                        .to_vec(),
                    1,
                    2,
                )
                .unwrap(),
            ),
            Value::Num(65535.0),
        ]),
    ))
    .unwrap();
    assert!(
        matches!(&selected, Value::CharArray(chars) if chars.data().iter().map(|unit|unit.raw()).collect::<Vec<_>>() == vec![0xD800,0xDC00,0xFFFF])
    );

    assert!(ledger.snapshot().live_claimed_bytes > 0);
    drop((
        numerical_value,
        logical_value,
        complex_value,
        characters,
        normalized,
        selected,
    ));
    assert!(ledger.snapshot().live_claimed_bytes > 0);
    drop(char_alias);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    let denied = ManagedHostEffectLedger::new(0);
    let denied_context = runtime(&denied);
    assert!(numeric(
        &denied_context,
        0,
        FunctionArgumentView::from_slice(&[Value::Num(1.0), Value::Num(2.0)])
    )
    .is_err());
    assert!(character(
        &denied_context,
        1,
        FunctionArgumentView::from_slice(&[Value::CharArray(CharArray::new_row("a"))])
    )
    .is_err());
    assert_eq!(denied.snapshot().live_reserved_bytes, 0);
}
