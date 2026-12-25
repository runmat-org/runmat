use super::*;
use runmat_value::IntegerStorage;

#[test]
fn wide_integer_ticks_compare_exactly_then_reject_graphics_collapse() {
    let base = 1_u64 << 63;
    let value = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![base, base + 1]), vec![1, 2])
            .expect("wide ticks"),
    );
    let error = ticks_from_value(&value, "xticks").expect_err("graphics collapse");
    assert!(error.message().contains("graphics coordinate domain"));
}

#[test]
fn integer_ticks_reject_native_ordering_failure() {
    let value = Value::Tensor(
        Tensor::new_integer(IntegerStorage::I64(vec![3, 2]), vec![1, 2]).expect("ordered ticks"),
    );
    let error = ticks_from_value(&value, "yticks").expect_err("ordering failure");
    assert!(error.message().contains("strictly increasing"));
}
