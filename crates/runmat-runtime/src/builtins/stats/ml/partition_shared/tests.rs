use super::PartitionLabel;
use runmat_value::IntValue;

#[test]
fn wide_integer_and_zero_labels_remain_exact() {
    assert_ne!(
        PartitionLabel::integer(&IntValue::U64((1u64 << 53) + 1)),
        PartitionLabel::integer(&IntValue::U64((1u64 << 53) + 2))
    );
    assert_eq!(PartitionLabel::number(-0.0), PartitionLabel::number(0.0));
    assert_eq!(PartitionLabel::number(f64::NAN), None);
}
