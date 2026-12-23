use super::*;
use crate::builtins::common::test_support;
use futures::executor::block_on;
use runmat_accelerate_api::{HostIntegerDataView, HostIntegerTensorView};
use runmat_value::{IntValue, IntegerStorage, Tensor};

#[test]
fn bounded_patterns_read_all_integer_classes_exactly() {
    for storage in [
        IntegerStorage::I8(vec![2]),
        IntegerStorage::I16(vec![2]),
        IntegerStorage::I32(vec![2]),
        IntegerStorage::I64(vec![2]),
        IntegerStorage::U8(vec![2]),
        IntegerStorage::U16(vec![2]),
        IntegerStorage::U32(vec![2]),
        IntegerStorage::U64(vec![2]),
    ] {
        let value = Value::Tensor(Tensor::new_integer(storage, vec![1, 1]).unwrap());
        assert_eq!(
            block_on(bounded_regex(
                crate::builtins::common::test_support::builtin_arguments(vec![value]),
                BoundedPatternKind::Letters,
            ))
            .unwrap(),
            r"\p{Alphabetic}{2}"
        );
    }
    assert_eq!(
        block_on(bounded_regex(
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Int(IntValue::U8(2)),
                Value::Int(IntValue::U64(4))
            ]),
            BoundedPatternKind::Wildcard,
        ))
        .unwrap(),
        ".{2,4}?"
    );
}

#[test]
fn bounded_patterns_validate_ranges_and_infinity() {
    assert_eq!(
        block_on(bounded_regex(
            crate::builtins::common::test_support::builtin_arguments(Vec::new()),
            BoundedPatternKind::Wildcard
        ))
        .unwrap(),
        ".*?"
    );
    assert_eq!(
        block_on(bounded_regex(
            crate::builtins::common::test_support::builtin_arguments(Vec::new()),
            BoundedPatternKind::Letters,
        ))
        .unwrap(),
        r"\p{Alphabetic}+"
    );
    assert_eq!(
        block_on(bounded_regex(
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Int(IntValue::U8(3)),
                Value::Num(f64::INFINITY)
            ]),
            BoundedPatternKind::Letters,
        ))
        .unwrap(),
        r"\p{Alphabetic}{3,}"
    );
    assert!(block_on(bounded_regex(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Int(IntValue::U8(4)),
            Value::Int(IntValue::U8(3))
        ]),
        BoundedPatternKind::Wildcard,
    ))
    .is_err());
    assert!(block_on(bounded_regex(
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(
            usize::MAX as f64
        )]),
        BoundedPatternKind::Wildcard,
    ))
    .is_err());
}

#[test]
fn bounded_patterns_gather_automatic_integer_counts_but_reject_explicit_counts() {
    test_support::with_test_provider(|provider| {
        let values = [3_u64];
        let handle = provider
            .upload_integer(&HostIntegerTensorView {
                data: HostIntegerDataView::U64(&values),
                shape: &[1, 1],
            })
            .expect("automatic integer count");
        let handle = handle
            .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Automatic)
            .expect("admit provenance view");
        assert_eq!(
            block_on(bounded_regex(
                crate::builtins::common::test_support::builtin_arguments(vec![Value::GpuTensor(
                    handle.clone()
                )]),
                BoundedPatternKind::Letters,
            ))
            .expect("automatic residency is transparent"),
            r"\p{Alphabetic}{3}"
        );

        let handle = handle
            .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
            .expect("admit provenance view");
        let error = block_on(bounded_regex(
            crate::builtins::common::test_support::builtin_arguments(vec![Value::GpuTensor(
                handle.clone(),
            )]),
            BoundedPatternKind::Letters,
        ))
        .expect_err("explicit gpuArray count is unsupported");
        assert_eq!(
            error.identifier(),
            Some("RunMat:lettersPattern:InvalidCount")
        );
        handle.release().expect("release fixture handle");
    });
}
