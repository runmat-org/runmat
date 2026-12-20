use super::*;
use futures::executor::block_on;
use runmat_value::{CellArray, IntegerStorage, Tensor};

#[test]
fn parse_dims_accepts_scalar() {
    let dims = block_on(parse_dims(&Value::Num(3.0), IndexingOperation::Ind2Sub))
        .expect("scalar dimension");
    assert_eq!(dims, vec![3]);
}

#[test]
fn parse_dims_accepts_vector() {
    let vector = Tensor::new(vec![2.0, 4.0], vec![1, 2]).expect("size vector");
    let dims = block_on(parse_dims(
        &Value::Tensor(vector),
        IndexingOperation::Sub2Ind,
    ))
    .expect("vector dimensions");
    assert_eq!(dims, vec![2, 4]);
}

#[test]
fn parse_dims_rejects_non_numeric() {
    let values = [
        Value::String("bad".to_string().into()),
        Value::Cell(
            CellArray::new(vec![Value::String("bad".to_string().into())], 1, 1)
                .expect("cell size vector"),
        ),
    ];
    for value in values {
        assert!(block_on(parse_dims(&value, IndexingOperation::Ind2Sub)).is_err());
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn parse_dims_preserves_typed_cell_dimensions_exactly() {
    let dims = block_on(parse_dims(
        &Value::Cell(
            CellArray::new(
                vec![
                    Value::Int(IntValue::U8(2)),
                    Value::Int(IntValue::U64(9_007_199_254_740_993)),
                ],
                1,
                2,
            )
            .expect("cell"),
        ),
        IndexingOperation::Ind2Sub,
    ))
    .expect("dimensions");

    assert_eq!(dims, vec![2, 9_007_199_254_740_993]);
    assert!(block_on(parse_dims(
        &Value::Cell(CellArray::new(vec![Value::Int(IntValue::I8(-1))], 1, 1).expect("cell"),),
        IndexingOperation::Ind2Sub,
    ))
    .is_err());
}

#[test]
#[cfg(target_pointer_width = "32")]
fn parse_dims_rejects_typed_cell_dimensions_outside_platform_range() {
    let value = Value::Cell(
        CellArray::new(
            vec![
                Value::Int(IntValue::U8(2)),
                Value::Int(IntValue::U64(9_007_199_254_740_993)),
            ],
            1,
            2,
        )
        .expect("cell"),
    );

    let err = block_on(parse_dims(&value, IndexingOperation::Ind2Sub))
        .expect_err("dimension must fit usize");
    assert!(err.to_string().contains("supported range"));
}

#[test]
fn parse_dims_reads_typed_integer_tensor_storage_exactly() {
    let scalar = Tensor::new_integer(IntegerStorage::U16(vec![7]), vec![1, 1]).expect("scalar dim");
    let dims = block_on(parse_dims(
        &Value::Tensor(scalar),
        IndexingOperation::Ind2Sub,
    ))
    .expect("scalar dims");
    assert_eq!(dims, vec![7]);

    let vector =
        Tensor::new_integer(IntegerStorage::U16(vec![2, 3]), vec![1, 2]).expect("vector dims");
    let dims = block_on(parse_dims(
        &Value::Tensor(vector),
        IndexingOperation::Ind2Sub,
    ))
    .expect("vector dims");
    assert_eq!(dims, vec![2, 3]);
}

#[test]
fn numeric_dimension_coercion_rejects_out_of_range_float_values() {
    assert!(coerce_positive_int(usize::MAX as f64, IndexingOperation::Ind2Sub).is_err());
    assert!(block_on(parse_dims(
        &Value::Num(usize::MAX as f64),
        IndexingOperation::Ind2Sub,
    ))
    .is_err());
    for invalid in [f64::NAN, f64::INFINITY, 0.0, -1.0, 1.5] {
        assert!(coerce_positive_int(invalid, IndexingOperation::Ind2Sub).is_err());
    }
    assert!(coerce_positive_integer(&IntValue::I64(-1), IndexingOperation::Ind2Sub).is_err());
    #[cfg(target_pointer_width = "32")]
    assert!(coerce_positive_integer(&IntValue::U64(u64::MAX), IndexingOperation::Ind2Sub).is_err());
    let vector = Value::Cell(
        CellArray::new(
            vec![Value::Int(IntValue::U16(2)), Value::Int(IntValue::U32(4))],
            1,
            2,
        )
        .expect("integer size vector"),
    );
    assert_eq!(
        block_on(parse_dims(&vector, IndexingOperation::Ind2Sub)).expect("integer dimensions"),
        vec![2, 4]
    );
}

#[test]
fn shared_dimension_preflight_retains_the_operation_error_owner() {
    for (operation, expected) in [
        (IndexingOperation::Ind2Sub, "RunMat:ind2sub:InvalidInput"),
        (IndexingOperation::Sub2Ind, "RunMat:sub2ind:InvalidInput"),
    ] {
        let error = block_on(parse_dims(&Value::Num(-1.0), operation))
            .expect_err("size vector must reject");
        assert_eq!(error.identifier(), Some(expected));
    }
}
