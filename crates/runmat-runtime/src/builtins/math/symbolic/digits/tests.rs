use super::*;
use futures::executor::block_on;
use runmat_builtins::{
    BuiltinIntegerOutputClassRule, DIGITS_EXTENSIONS, DIGITS_INTEGER_CAPABILITIES,
};
use runmat_value::{IntegerStorage, LogicalArray, Tensor};
use std::sync::{Mutex, MutexGuard};

static DIGITS_TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_digits() -> MutexGuard<'static, ()> {
    let guard = DIGITS_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    set_current_digits_for_test(DEFAULT_DIGITS);
    guard
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn digits_gets_and_sets_default_precision() {
    let _guard = lock_digits();
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    assert_eq!(
        block_on(digits_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(Vec::new())
        ))
        .expect("digits"),
        Value::Num(32.0)
    );
    assert_eq!(
        block_on(digits_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(50.0)])
        ))
        .expect("digits"),
        Value::Num(32.0)
    );
    assert_eq!(
        block_on(digits_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(Vec::new())
        ))
        .expect("digits"),
        Value::Num(50.0)
    );
    assert_eq!(
        block_on(digits_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::from("default")])
        ))
        .expect("digits"),
        Value::Num(50.0)
    );
    assert_eq!(current_digits(), DEFAULT_DIGITS);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn digits_rounds_fractional_precision_and_enforces_public_bounds() {
    let _guard = lock_digits();
    assert_eq!(
        block_on(digits_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(2.5)])
        ))
        .expect("rounded precision"),
        Value::Num(DEFAULT_DIGITS as f64)
    );
    assert_eq!(current_digits(), 3);
    assert_eq!(
        block_on(digits_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(
                MAX_DIGITS as f64
            )])
        ))
        .expect("maximum"),
        Value::Num(3.0)
    );
    assert_eq!(current_digits(), MAX_DIGITS);
    let err = block_on(digits_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(1.0)]),
    ))
    .unwrap_err();
    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:digits:InvalidDigits")
    );
    assert_eq!(current_digits(), MAX_DIGITS);
    assert!(block_on(digits_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(
            MAX_DIGITS as f64 + 1.0
        )])
    ))
    .is_err());
    assert_eq!(current_digits(), MAX_DIGITS);
    set_current_digits_for_test(DEFAULT_DIGITS);
}

#[test]
fn digits_reads_typed_integer_tensor_storage_exactly() {
    let _guard = lock_digits();
    for storage in [
        IntegerStorage::I8(vec![40]),
        IntegerStorage::I16(vec![40]),
        IntegerStorage::I32(vec![40]),
        IntegerStorage::I64(vec![40]),
        IntegerStorage::U8(vec![40]),
        IntegerStorage::U16(vec![40]),
        IntegerStorage::U32(vec![40]),
        IntegerStorage::U64(vec![40]),
    ] {
        set_current_digits_for_test(DEFAULT_DIGITS);
        let precision = Tensor::new_integer(storage, vec![1, 1]).expect("precision");

        assert_eq!(
            block_on(digits_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![Value::Tensor(
                    precision
                )])
            ))
            .expect("digits"),
            Value::Num(DEFAULT_DIGITS as f64)
        );
        assert_eq!(current_digits(), 40);
    }
}

#[test]
fn digits_rejects_negative_typed_integer_tensor_storage() {
    let _guard = lock_digits();
    let precision =
        Tensor::new_integer(IntegerStorage::I16(vec![-1]), vec![1, 1]).expect("precision");

    let err = block_on(digits_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Tensor(precision)]),
    ))
    .unwrap_err();
    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:digits:InvalidDigits")
    );
    assert_eq!(current_digits(), DEFAULT_DIGITS);
}

#[test]
fn digits_rejects_logical_and_resident_controls_without_provider_access() {
    let _guard = lock_digits();
    let allocation = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            vec![1, 1],
            runmat_accelerate_api::NumericElementType::F64,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .expect("resident numeric digits control");
    let caller_alias = allocation.handle.clone();
    for value in [
        Value::Bool(true),
        Value::LogicalArray(LogicalArray::new(vec![1], vec![1, 1]).unwrap()),
        Value::GpuTensor(allocation.handle),
    ] {
        assert!(block_on(digits_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![value])
        ))
        .is_err());
        assert_eq!(current_digits(), DEFAULT_DIGITS);
    }
    assert_eq!(allocation.probe.retirements(), 0);
    caller_alias.allocation_lease().validate_live().unwrap();
    drop(caller_alias);
    assert_eq!(allocation.probe.retirements(), 1);
}

#[test]
fn digits_text_extensions_are_gated_in_matlab_mode() {
    let _guard = lock_digits();
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let default_err = block_on(digits_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::from("default")]),
    ))
    .unwrap_err();
    assert_eq!(
        default_err.identifier.as_deref(),
        Some("RunMat:compatibility:DigitsDefaultResetExtension")
    );
    let numeric_err = block_on(digits_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::from("50")]),
    ))
    .unwrap_err();
    assert_eq!(
        numeric_err.identifier.as_deref(),
        Some("RunMat:compatibility:DigitsNumericTextExtension")
    );
    assert_eq!(current_digits(), DEFAULT_DIGITS);
}

#[test]
fn digits_descriptor_declares_public_integer_contract() {
    assert_eq!(DIGITS_DESCRIPTOR.signatures.len(), 2);
    assert_eq!(DIGITS_EXTENSIONS.len(), 2);
    assert_eq!(DIGITS_INTEGER_CAPABILITIES.len(), 1);
    assert_eq!(
        DIGITS_INTEGER_CAPABILITIES[0].output_class,
        BuiltinIntegerOutputClassRule::Double
    );
}
