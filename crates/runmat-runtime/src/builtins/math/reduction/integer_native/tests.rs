use super::*;

#[test]
fn sum_preserves_uint64_bits_and_saturates() {
    let result =
        sum(&IntegerStorage::U64(vec![u64::MAX, 1, 5, 7]), &[2, 2], &[0]).expect("native sum");
    assert_eq!(
        result,
        Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX, 12]), vec![1, 2])
                .expect("expected tensor")
        )
    );
}

#[test]
fn sum_handles_multidimensional_reduction_and_out_of_bounds_dim() {
    let storage = IntegerStorage::I16(vec![10, 20, 30, 40]);
    assert_eq!(
        sum(&storage, &[2, 2], &[1]).expect("row reduction"),
        Value::Tensor(
            Tensor::new_integer(IntegerStorage::I16(vec![40, 60]), vec![2, 1])
                .expect("expected tensor")
        )
    );
    assert_eq!(
        sum(&storage, &[2, 2], &[]).expect("out of bounds"),
        Value::Tensor(Tensor::new_integer(storage, vec![2, 2]).expect("unchanged tensor"))
    );
}

#[test]
fn product_preserves_native_type_identity_and_saturates() {
    let result =
        product(&IntegerStorage::U8(vec![2, 200, 3, 2]), &[2, 2], &[0]).expect("native product");
    assert_eq!(
        result,
        Value::Tensor(
            Tensor::new_integer(IntegerStorage::U8(vec![255, 6]), vec![1, 2])
                .expect("expected tensor")
        )
    );
}

#[test]
fn extrema_preserves_uint64_and_matlab_dimension_indices() {
    let storage = IntegerStorage::U64(vec![u64::MAX - 1, u64::MAX, 3, 2]);
    let min = extrema(
        &storage,
        &[2, 2],
        vec![1, 2],
        &[0],
        &[true, false],
        &[1],
        false,
        false,
        ExtremaDirection::Min,
        ExtremaComparison::Natural,
    )
    .expect("min");
    assert_eq!(
        min.values,
        Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX - 1, 2]), vec![1, 2])
                .expect("values")
        )
    );
    assert_eq!(
        min.indices,
        Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap())
    );
}

#[test]
fn extrema_first_tie_indices_are_one_for_every_integer_class() {
    let prototypes = [
        IntegerStorage::I8(Vec::new()),
        IntegerStorage::I16(Vec::new()),
        IntegerStorage::I32(Vec::new()),
        IntegerStorage::I64(Vec::new()),
        IntegerStorage::U8(Vec::new()),
        IntegerStorage::U16(Vec::new()),
        IntegerStorage::U32(Vec::new()),
        IntegerStorage::U64(Vec::new()),
    ];

    for prototype in prototypes {
        let one = prototype.cast_exact_assignment(&IntValue::I8(1));
        let two = prototype.cast_exact_assignment(&IntValue::I8(2));
        for (values, direction, expected) in [
            (
                vec![one.clone(), one.clone(), two.clone()],
                ExtremaDirection::Min,
                one.clone(),
            ),
            (
                vec![two.clone(), two.clone(), one.clone()],
                ExtremaDirection::Max,
                two.clone(),
            ),
        ] {
            let storage = prototype
                .from_same_class_values(values)
                .expect("same-class storage");
            let result = extrema(
                &storage,
                &[3, 1],
                vec![1, 1],
                &[0],
                &[true, false],
                &[1],
                false,
                false,
                direction,
                ExtremaComparison::Natural,
            )
            .expect("extrema");
            assert_eq!(result.values, Value::Int(expected));
            assert_eq!(result.indices, Value::Num(1.0));
        }
    }
}

#[test]
fn extrema_absolute_comparison_handles_int64_minimum_without_overflow() {
    let storage = IntegerStorage::I64(vec![i64::MIN, -3, 3]);
    let result = extrema(
        &storage,
        &[3, 1],
        vec![1, 1],
        &[0],
        &[true, false],
        &[1],
        false,
        false,
        ExtremaDirection::Max,
        ExtremaComparison::Absolute,
    )
    .expect("max by absolute value");
    assert_eq!(result.values, Value::Int(IntValue::I64(i64::MIN)));
    assert_eq!(result.indices, Value::Num(1.0));
}

#[test]
fn cumulative_scans_preserve_class_direction_and_saturation() {
    let sum = cumulative(
        &IntegerStorage::U8(vec![250, 10, 2, 3]),
        &[2, 2],
        1,
        CumulativeDirection::Forward,
        CumulativeOperation::Sum,
    )
    .expect("cumsum");
    assert_eq!(
        sum,
        Value::Tensor(
            Tensor::new_integer(IntegerStorage::U8(vec![250, 255, 2, 5]), vec![2, 2]).expect("sum")
        )
    );

    let product = cumulative(
        &IntegerStorage::I8(vec![2, 100, 3, 2]),
        &[2, 2],
        1,
        CumulativeDirection::Reverse,
        CumulativeOperation::Product,
    )
    .expect("cumprod");
    assert_eq!(
        product,
        Value::Tensor(
            Tensor::new_integer(IntegerStorage::I8(vec![127, 100, 6, 2]), vec![2, 2])
                .expect("product")
        )
    );

    assert_eq!(
        cumulative(
            &IntegerStorage::U64(vec![u64::MAX, 1]),
            &[1, 2],
            3,
            CumulativeDirection::Forward,
            CumulativeOperation::Sum,
        )
        .expect("out-of-range dimension"),
        Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX, 1]), vec![1, 2])
                .expect("unchanged input")
        )
    );
}

#[test]
fn cumulative_arithmetic_saturates_forward_and_reverse_for_every_integer_class() {
    macro_rules! assert_scan {
        ($variant:ident, $input:expr, $expected:expr, $direction:expr, $operation:expr) => {{
            let result = cumulative(
                &IntegerStorage::$variant($input),
                &[3, 1],
                1,
                $direction,
                $operation,
            )
            .expect("cumulative scan");
            assert_eq!(
                result,
                Value::Tensor(
                    Tensor::new_integer(IntegerStorage::$variant($expected), vec![3, 1])
                        .expect("expected cumulative scan")
                )
            );
        }};
    }
    macro_rules! assert_signed_class {
        ($variant:ident, $ty:ty) => {{
            let max = <$ty>::MAX;
            assert_scan!(
                $variant,
                vec![max, 1, -1],
                vec![max, max, max - 1],
                CumulativeDirection::Forward,
                CumulativeOperation::Sum
            );
            assert_scan!(
                $variant,
                vec![max, 1, -1],
                vec![max, 0, -1],
                CumulativeDirection::Reverse,
                CumulativeOperation::Sum
            );
            assert_scan!(
                $variant,
                vec![max, 2, -1],
                vec![max, max, -max],
                CumulativeDirection::Forward,
                CumulativeOperation::Product
            );
            assert_scan!(
                $variant,
                vec![max, 2, -1],
                vec![<$ty>::MIN, -2, -1],
                CumulativeDirection::Reverse,
                CumulativeOperation::Product
            );
        }};
    }
    macro_rules! assert_unsigned_class {
        ($variant:ident, $ty:ty) => {{
            let max = <$ty>::MAX;
            assert_scan!(
                $variant,
                vec![max, 2, 0],
                vec![max, max, max],
                CumulativeDirection::Forward,
                CumulativeOperation::Sum
            );
            assert_scan!(
                $variant,
                vec![max, 2, 0],
                vec![max, 2, 0],
                CumulativeDirection::Reverse,
                CumulativeOperation::Sum
            );
            assert_scan!(
                $variant,
                vec![max, 2, 1],
                vec![max, max, max],
                CumulativeDirection::Forward,
                CumulativeOperation::Product
            );
            assert_scan!(
                $variant,
                vec![max, 2, 1],
                vec![max, 2, 1],
                CumulativeDirection::Reverse,
                CumulativeOperation::Product
            );
        }};
    }

    assert_signed_class!(I8, i8);
    assert_signed_class!(I16, i16);
    assert_signed_class!(I32, i32);
    assert_signed_class!(I64, i64);
    assert_unsigned_class!(U8, u8);
    assert_unsigned_class!(U16, u16);
    assert_unsigned_class!(U32, u32);
    assert_unsigned_class!(U64, u64);
}

#[test]
fn cumulative_arithmetic_preserves_all_integer_empty_shapes() {
    for storage in [
        IntegerStorage::I8(Vec::new()),
        IntegerStorage::I16(Vec::new()),
        IntegerStorage::I32(Vec::new()),
        IntegerStorage::I64(Vec::new()),
        IntegerStorage::U8(Vec::new()),
        IntegerStorage::U16(Vec::new()),
        IntegerStorage::U32(Vec::new()),
        IntegerStorage::U64(Vec::new()),
    ] {
        for direction in [CumulativeDirection::Forward, CumulativeDirection::Reverse] {
            for operation in [CumulativeOperation::Sum, CumulativeOperation::Product] {
                assert_eq!(
                    cumulative(&storage, &[0, 3], 1, direction, operation)
                        .expect("empty cumulative scan"),
                    Value::Tensor(
                        Tensor::new_integer(storage.clone(), vec![0, 3])
                            .expect("expected empty cumulative scan")
                    )
                );
            }
        }
    }
}
