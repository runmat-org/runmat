use super::super::MemmapFormatPresentation;
use super::*;
use runmat_value::{IntegerStorage, NumericDType, Tensor};

#[test]
fn exact_uint64_encoder_does_not_round_through_double() {
    let format = MemmapFormat {
        dtype: MemmapDataType::Numeric(NumericDType::U64),
        shape: vec![1, 1],
        field: None,
        additional_fields: Vec::new(),
        presentation: MemmapFormatPresentation::TypeName,
    };
    let value = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1]).unwrap(),
    );
    let encoded = format.encode(&value, 1, None).unwrap();
    assert_eq!(encoded.as_slice(), &u64::MAX.to_le_bytes());
    assert_eq!(format.decode(&encoded, None).unwrap(), value);
}

#[test]
fn encoder_rejects_same_byte_count_with_changed_shape() {
    let format = MemmapFormat {
        dtype: MemmapDataType::Numeric(NumericDType::U16),
        shape: vec![2, 1],
        field: None,
        additional_fields: Vec::new(),
        presentation: MemmapFormatPresentation::TypeName,
    };
    let wrong_shape =
        Value::Tensor(Tensor::new_integer(IntegerStorage::U16(vec![1, 2]), vec![1, 2]).unwrap());
    let error = format.encode(&wrong_shape, 1, Some(1)).unwrap_err();
    assert!(error.message().contains("shape"));
}
