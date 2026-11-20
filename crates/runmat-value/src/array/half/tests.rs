use super::*;
use crate::{IntValue, ObjectInstance, ObjectPersistencePayloadKind};

#[test]
fn binary16_rounds_directly_at_normal_subnormal_and_overflow_midpoints() {
    assert_eq!(std::mem::size_of::<Binary16>(), 2);
    assert_eq!(std::mem::size_of::<ComplexElement<Binary16>>(), 4);
    let check_neighbors = |midpoint: f64, below: u16, tie: u16, above: u16| {
        let before = f64::from_bits(midpoint.to_bits() - 1);
        let after = f64::from_bits(midpoint.to_bits() + 1);
        for (value, bits) in [(before, below), (midpoint, tie), (after, above)] {
            assert_eq!(Binary16::from_f64(value).to_bits(), bits);
            assert_eq!(Binary16::from_f64(-value).to_bits(), bits | 0x8000);
        }
    };
    // Lowest, even significand; the above-tie binary64 ULP collapses
    // when a converter rounds through f32 or first truncates its fraction.
    check_neighbors(1.0 + 2.0_f64.powi(-11), 0x3c00, 0x3c00, 0x3c01);
    check_neighbors(1.0 + 3.0 * 2.0_f64.powi(-11), 0x3c01, 0x3c02, 0x3c02);
    check_neighbors(2.0_f64.powi(-25), 0x0000, 0x0000, 0x0001);
    check_neighbors(
        2.0_f64.powi(-14) - 2.0_f64.powi(-25),
        0x03ff,
        0x0400,
        0x0400,
    );
    check_neighbors(65_520.0, 0x7bff, 0x7c00, 0x7c00);
    assert_eq!(Binary16::from_f64(-0.0).to_bits(), 0x8000);
    assert_eq!(Binary16::from_f32(-0.0).to_bits(), 0x8000);
    assert_eq!(
        Binary16::from_numeric(NumericScalar::I32(65519)).to_bits(),
        0x7bff
    );
    assert_eq!(
        Binary16::from_numeric(NumericScalar::I64(i64::MIN)).to_bits(),
        0xfc00
    );
    assert_eq!(
        Binary16::from_numeric(NumericScalar::U64(u64::MAX)).to_bits(),
        0x7c00
    );
    assert_eq!(
        Binary16::from_f64(f64::from_bits(0xfff0_0000_0000_0001)).to_bits(),
        0xfe00
    );

    for bits in 0..=u16::MAX {
        let value = Binary16::from_bits(bits);
        if !value.is_nan() {
            assert_eq!(Binary16::from_f64(value.to_f64()).to_bits(), bits);
            assert_eq!(Binary16::from_f32(value.to_f32()).to_bits(), bits);
        }
    }
}

#[test]
fn half_arrays_preserve_shape_complexity_and_authoritative_numeric_inputs() {
    let real = HalfArray::from_value_unbounded(&Value::Tensor(
        Tensor::from_f32(vec![1.0, -0.0, f32::INFINITY, -2.0], vec![2, 1, 2]).unwrap(),
    ))
    .unwrap();
    assert_eq!(real.shape(), [2, 1, 2]);
    assert_eq!(
        real.as_real_slice()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        [0x3c00, 0x8000, 0x7c00, 0xc000],
    );
    let object = Value::Object(ObjectInstance::new_half_unbounded(real));
    let Value::Object(instance) = &object else {
        unreachable!()
    };
    assert!(instance.is_class(standard::HALF));
    assert_eq!(
        instance.persistence_payload_kind(),
        ObjectPersistencePayloadKind::Half
    );
    assert_eq!(instance.property_count(), 0);
    assert!(ObjectInstance::new(standard::HALF).half_array().is_none());
    let alias = HalfArray::from_value_unbounded(&object).unwrap();
    assert_eq!(
        instance
            .half_array()
            .unwrap()
            .as_real_slice()
            .unwrap()
            .as_ptr(),
        alias.as_real_slice().unwrap().as_ptr()
    );
    let logical = HalfArray::from_value_unbounded(&Value::LogicalArray(
        LogicalArray::new(vec![0, 1], vec![1, 2]).unwrap(),
    ))
    .unwrap();
    assert_eq!(
        logical.as_real_slice().unwrap(),
        [Binary16::ZERO, Binary16::ONE]
    );
    let integer = HalfArray::from_value_unbounded(&Value::Int(IntValue::U64(u64::MAX))).unwrap();
    assert_eq!(integer.shape(), [1, 1]);
    assert_eq!(integer.as_real_slice().unwrap()[0].to_bits(), 0x7c00);

    let complex = HalfArray::from_value_unbounded(&Value::ComplexTensor(
        ComplexTensor::new(vec![(2.0, -0.0), (3.0, 2.0_f64.powi(-24))], vec![1, 1, 2]).unwrap(),
    ))
    .unwrap();
    assert_eq!(complex.shape(), [1, 1, 2]);
    assert!(!complex.is_real());
    assert_eq!(complex.as_complex_slice().unwrap()[0].1.to_bits(), 0x8000);
    assert_eq!(complex.as_complex_slice().unwrap()[1].1.to_bits(), 1);
    let complex_empty = HalfArray::from_value_unbounded(&Value::ComplexTensor(
        ComplexTensor::new(vec![], vec![0, 3, 2]).unwrap(),
    ))
    .unwrap();
    assert_eq!(complex_empty.shape(), [0, 3, 2]);
    assert!(!complex_empty.is_real() && complex_empty.is_empty());
    assert_eq!(
        HalfArray::requested_bytes(&[usize::MAX, 2], false),
        Err(AllocationError::LayoutOverflow),
    );
}
