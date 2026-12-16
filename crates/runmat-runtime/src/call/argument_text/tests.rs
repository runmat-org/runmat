use super::*;
use crate::context::host_effect::ManagedHostEffectLedger;
use crate::context::{
    ParallelCapability, RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
};
use std::{cell::Cell, rc::Rc};

struct RotatingTextOwner {
    original: ManagedHostEffectLedger,
    replacement: ManagedHostEffectLedger,
    reads: Cell<usize>,
    switch_after: usize,
    initially_unbounded: bool,
}

impl RuntimeParallelService for RotatingTextOwner {
    fn supports(&self, _: ParallelCapability) -> bool {
        false
    }
    fn placement_resources(&self) -> RuntimeParallelResources {
        let reads = self.reads.get();
        let replaced = reads >= self.switch_after;
        let state = if replaced {
            &self.replacement
        } else {
            &self.original
        }
        .snapshot();
        self.reads.set(reads + 1);
        RuntimeParallelResources {
            memory_available_bytes: (!self.initially_unbounded || replaced)
                .then_some(state.free_bytes()),
            epoch: state.epoch,
            ..Default::default()
        }
    }
    fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
        Some(if self.reads.get() >= self.switch_after {
            self.replacement.clone()
        } else {
            self.original.clone()
        })
    }
}

fn text_context(owner: Rc<RotatingTextOwner>) -> RuntimeContext {
    RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(RuntimeServicePorts::default().with_parallel(owner))
}

#[test]
fn concatenation_never_reacquires_a_replacement_allocation_owner() {
    for (switch_after, initially_unbounded) in [(4, false), (1, true)] {
        let owner = Rc::new(RotatingTextOwner {
            original: ManagedHostEffectLedger::new(16_384),
            replacement: ManagedHostEffectLedger::new(16_384),
            reads: Cell::new(0),
            // Replace during acquisition/preflight, before anything is
            // admitted. Both ledgers stay current at the same epoch.
            switch_after,
            initially_unbounded,
        });
        let runtime = text_context(owner.clone());
        let error = copy_parts(&["a", "b"], Some(&runtime)).unwrap_err();
        assert_eq!(
            error.identifier(),
            Some("RunMat:parallel:InfrastructureFailure")
        );
        for ledger in [&owner.original, &owner.replacement] {
            let state = ledger.snapshot();
            assert_eq!(state.live_reserved_bytes, 0);
            assert_eq!(state.live_claimed_bytes, 0);
            assert_eq!(state.peak_reserved_bytes, 0);
        }
    }
}

#[test]
fn concatenation_retains_only_its_explicit_owner_under_a_foreign_context() {
    let owner = Rc::new(RotatingTextOwner {
        original: ManagedHostEffectLedger::new(16_384),
        replacement: ManagedHostEffectLedger::new(16_384),
        reads: Cell::new(0),
        switch_after: usize::MAX,
        initially_unbounded: false,
    });
    let foreign = Rc::new(RotatingTextOwner {
        original: ManagedHostEffectLedger::new(16_384),
        replacement: ManagedHostEffectLedger::new(16_384),
        reads: Cell::new(0),
        switch_after: usize::MAX,
        initially_unbounded: false,
    });
    let runtime = text_context(owner.clone());
    let foreign_runtime = text_context(foreign.clone());
    let _entered = foreign_runtime.enter();
    let result = copy_parts(&["é", "🙂"], Some(&runtime)).unwrap();
    assert_eq!(result.as_str(), "é🙂");
    let expected = HostAllocationPlan::retained_exact_output_bytes(
        Utf8Text::requested_bytes_for_capacity("é🙂".len()).unwrap() as u64,
        1,
    )
    .unwrap();
    assert_eq!(owner.original.snapshot().live_claimed_bytes, expected);
    assert_eq!(foreign.original.snapshot().live_reserved_bytes, 0);
    let alias = result.clone();
    drop(result);
    assert_eq!(owner.original.snapshot().live_claimed_bytes, expected);
    drop(alias);
    assert_eq!(owner.original.snapshot().live_claimed_bytes, 0);
    assert_eq!(owner.original.snapshot().live_reserved_bytes, 0);
}

#[test]
fn bounded_scalar_formatter_preserves_existing_conversion() {
    for value in [
        Value::Num(f64::from_bits(1)),
        Value::Num(-f64::from_bits(1)),
        Value::Num(f64::MAX),
        Value::Num(-0.0),
        Value::Num(f64::INFINITY),
        Value::Num(f64::NAN),
        Value::Bool(true),
        Value::Int(IntValue::I64(i64::MIN)),
        Value::Int(IntValue::U64(u64::MAX)),
    ] {
        let expected = String::try_from(&value).expect("existing scalar text conversion");
        assert_eq!(convert(&value, None).unwrap().as_str(), expected);
    }
}

#[test]
fn original_text_is_retained_and_unicode_characters_are_encoded() {
    let mut original = String::with_capacity(43);
    original.push_str("member");
    let pointer = original.as_ptr();
    let adopted = adopt_string(original, None).unwrap();
    assert_eq!(adopted.as_str(), "member");
    assert_eq!(adopted.as_str().as_ptr(), pointer);
    let text = Utf8Text::new("a🙂é".to_owned());
    let pointer = text.as_str().as_ptr();
    let retained = convert(&Value::String(text.into()), None).unwrap();
    assert_eq!(retained.as_str().as_ptr(), pointer);
    let characters =
        runmat_value::CharArray::from_unicode_scalars(vec!['a', '🙂', 'é'], 1, 4).unwrap();
    assert_eq!(characters.shape(), &[1, 4]);
    assert_eq!(
        convert(&Value::CharArray(characters), None)
            .unwrap()
            .as_str(),
        "a🙂é"
    );
    let column = runmat_value::CharArray::from_unicode_scalars(vec!['a', 'b'], 2, 1).unwrap();
    assert!(convert(&Value::CharArray(column), None).is_err());
    assert_eq!(
        copy_parts(&["a🙂", "", "é"], None).unwrap().as_str(),
        "a🙂é"
    );
    let malformed = runmat_value::CharArray::from_code_units(
        vec![runmat_value::Utf16CodeUnit::from_raw(0xD83D)],
        1,
        1,
    )
    .unwrap();
    let error = convert(&Value::CharArray(malformed), None).unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:ArgumentConversion"));
    assert!(std::error::Error::source(&error)
        .and_then(|source| source.downcast_ref::<runmat_value::Utf16DecodeError>())
        .is_some());
}
