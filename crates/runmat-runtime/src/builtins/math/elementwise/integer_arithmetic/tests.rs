use super::*;
use runmat_value::LogicalArray;

#[test]
fn logical_u8_is_not_integer_arithmetic_even_with_integer_physical_storage() {
    let owner = runmat_accelerate_api::test_support::TestAllocationOwner::new();
    let logical = owner.allocate_logical(vec![1], vec![1, 1]).unwrap();
    let resident = Value::GpuTensor(logical.handle.clone());
    assert_eq!(
        runmat_accelerate_api::handle_integer_type(&logical.handle),
        Some(runmat_accelerate_api::IntegerElementType::U8)
    );
    assert!(!value_is_integer(&resident));
    for other in [
        Value::Bool(true),
        Value::LogicalArray(LogicalArray::new(vec![1], vec![1, 1]).unwrap()),
        resident.clone(),
    ] {
        for (left, right) in [(&resident, &other), (&other, &resident)] {
            reject_integer_logical_operands(left, right, "plus").unwrap();
            validate_integer_binary_inputs(left, right, true, true, "plus").unwrap();
        }
    }
    for (left, right) in [
        (&resident, &Value::Int(IntValue::I64(2))),
        (&Value::Int(IntValue::I64(2)), &resident),
    ] {
        assert!(reject_integer_logical_operands(left, right, "plus")
            .unwrap_err()
            .contains("scalar double"));
    }
    drop(resident);
    logical.handle.release().unwrap();
    assert_eq!(logical.probe.retirements(), 1);
}

fn integer(storage: IntegerStorage, shape: Vec<usize>) -> Value {
    Value::Tensor(Tensor::new_integer(storage, shape).expect("integer tensor"))
}

fn integer_class_cases() -> [(IntValue, IntegerStorage); 8] {
    [
        (IntValue::I8(2), IntegerStorage::I8(vec![2, 3])),
        (IntValue::I16(2), IntegerStorage::I16(vec![2, 3])),
        (IntValue::I32(2), IntegerStorage::I32(vec![2, 3])),
        (IntValue::I64(2), IntegerStorage::I64(vec![2, 3])),
        (IntValue::U8(2), IntegerStorage::U8(vec![2, 3])),
        (IntValue::U16(2), IntegerStorage::U16(vec![2, 3])),
        (IntValue::U32(2), IntegerStorage::U32(vec![2, 3])),
        (IntValue::U64(2), IntegerStorage::U64(vec![2, 3])),
    ]
}

#[test]
fn every_integer_class_rejects_ordered_logical_scalar_and_array_arithmetic() {
    let logical_array =
        Value::LogicalArray(LogicalArray::new(vec![1], vec![1, 1]).expect("logical scalar"));
    for (scalar, storage) in integer_class_cases() {
        let scalar = Value::Int(scalar);
        let array = integer(storage, vec![1, 2]);
        let logical_scalar = Value::Bool(true);
        for (lhs, rhs) in [
            (&scalar, &logical_scalar),
            (&logical_scalar, &scalar),
            (&array, &logical_array),
            (&logical_array, &array),
        ] {
            let binary = try_integer_binary(lhs, rhs, IntegerBinaryOp::Add, "plus").unwrap_err();
            assert!(binary.contains("scalar double"));
            let remainder =
                try_integer_remainder(lhs, rhs, IntegerRemainderOp::Rem, "rem").unwrap_err();
            assert!(remainder.contains("scalar double"));
        }
    }
}

#[test]
fn integer_arithmetic_rejects_scalar_single_tensor_partner() {
    let single = Value::Tensor(Tensor::from_f32(vec![1.0], vec![1, 1]).unwrap());
    let error = try_integer_binary(
        &Value::Int(IntValue::I16(2)),
        &single,
        IntegerBinaryOp::Add,
        "plus",
    )
    .unwrap_err();

    assert!(error.contains("scalar double"));
}

#[test]
fn same_class_integer_arrays_saturate_and_keep_exact_storage() {
    let result = try_integer_binary(
        &integer(IntegerStorage::U64(vec![u64::MAX, 3]), vec![1, 2]),
        &integer(IntegerStorage::U64(vec![1, 4]), vec![1, 2]),
        IntegerBinaryOp::Add,
        "plus",
    )
    .expect("integer operation")
    .expect("integer path");
    assert_eq!(
        result,
        integer(IntegerStorage::U64(vec![u64::MAX, 7]), vec![1, 2])
    );
}

#[test]
fn same_class_integer_arrays_support_column_major_broadcasting() {
    let result = try_integer_binary(
        &integer(IntegerStorage::I16(vec![100, -100]), vec![2, 1]),
        &integer(IntegerStorage::I16(vec![1, 2, 3]), vec![1, 3]),
        IntegerBinaryOp::Subtract,
        "minus",
    )
    .expect("integer operation")
    .expect("integer path");
    assert_eq!(
        result,
        integer(
            IntegerStorage::I16(vec![99, -101, 98, -102, 97, -103]),
            vec![2, 3]
        )
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn rank_zero_wide_integer_tensor_broadcasts_over_rank_one_exactly() {
    let result = try_integer_binary(
        &integer(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![]),
        &integer(IntegerStorage::U64(vec![1, u64::MAX]), vec![2]),
        IntegerBinaryOp::Add,
        "plus",
    )
    .expect("integer operation")
    .expect("integer path");
    let Value::Tensor(result) = result else {
        panic!("expected integer tensor");
    };
    assert_eq!(result.shape(), &[2]);
    assert_eq!(
        result.integer_storage(),
        Some(&IntegerStorage::U64(vec![9_007_199_254_740_994, u64::MAX]))
    );
}

#[test]
fn scalar_double_is_rounded_saturated_and_keeps_integer_class() {
    let result = try_integer_binary(
        &integer(IntegerStorage::I8(vec![100, -100]), vec![1, 2]),
        &Value::Num(2.6),
        IntegerBinaryOp::Multiply,
        "times",
    )
    .expect("integer operation")
    .expect("integer path");
    assert_eq!(
        result,
        integer(IntegerStorage::I8(vec![127, -128]), vec![1, 2])
    );
}

#[test]
fn mixed_classes_and_nonscalar_double_are_rejected() {
    let mixed = try_integer_binary(
        &Value::Int(IntValue::I8(1)),
        &Value::Int(IntValue::I16(1)),
        IntegerBinaryOp::Add,
        "plus",
    )
    .expect_err("mixed classes must reject");
    assert!(mixed.contains("same integer class"));

    let nonscalar = try_integer_binary(
        &integer(IntegerStorage::I8(vec![1, 2]), vec![1, 2]),
        &Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).expect("double tensor")),
        IntegerBinaryOp::Add,
        "plus",
    )
    .expect_err("nonscalar double must reject");
    assert!(nonscalar.contains("scalar double"));
}

#[test]
fn exact_integer_division_rounds_saturates_and_preserves_uint64() {
    let result = try_integer_binary(
        &integer(IntegerStorage::U64(vec![u64::MAX, 3, 0]), vec![1, 3]),
        &integer(IntegerStorage::U64(vec![2, 2, 0]), vec![1, 3]),
        IntegerBinaryOp::Divide,
        "rdivide",
    )
    .expect("integer operation")
    .expect("integer path");
    assert_eq!(
        result,
        integer(IntegerStorage::U64(vec![1_u64 << 63, 2, 0]), vec![1, 3])
    );
}

#[test]
fn exact_signed_integer_division_rounds_negative_ties_and_zero_divisors() {
    let result = try_integer_binary(
        &integer(IntegerStorage::I8(vec![-3, 3, -4, 4, 0]), vec![1, 5]),
        &integer(IntegerStorage::I8(vec![2, 2, 0, 0, 0]), vec![1, 5]),
        IntegerBinaryOp::Divide,
        "rdivide",
    )
    .expect("integer operation")
    .expect("integer path");
    assert_eq!(
        result,
        integer(
            IntegerStorage::I8(vec![-2, 2, i8::MIN, i8::MAX, 0]),
            vec![1, 5]
        )
    );
}

#[test]
fn exact_integer_power_preserves_uint64_and_saturates() {
    let result = try_integer_binary(
        &integer(IntegerStorage::U64(vec![u64::MAX, 2, 0]), vec![1, 3]),
        &integer(IntegerStorage::U64(vec![1, 64, 0]), vec![1, 3]),
        IntegerBinaryOp::Power,
        "power",
    )
    .expect("integer operation")
    .expect("integer path");
    assert_eq!(
        result,
        integer(IntegerStorage::U64(vec![u64::MAX, u64::MAX, 1]), vec![1, 3])
    );
}

#[test]
fn signed_integer_power_rejects_negative_exponents() {
    let error = try_integer_binary(
        &integer(IntegerStorage::I8(vec![-2, 2, 0, -1]), vec![1, 4]),
        &integer(IntegerStorage::I8(vec![-1, -1, -1, -3]), vec![1, 4]),
        IntegerBinaryOp::Power,
        "power",
    )
    .expect_err("negative integer exponents must be rejected");
    assert!(error.contains("nonnegative integer values"));
}

#[test]
fn every_integer_base_class_rejects_invalid_scalar_double_exponents() {
    for (base, _) in integer_class_cases() {
        for exponent in [-1.0, 0.5, f64::INFINITY, f64::NAN] {
            let error = try_integer_binary(
                &Value::Int(base.clone()),
                &Value::Num(exponent),
                IntegerBinaryOp::Power,
                "power",
            )
            .expect_err("invalid scalar-double integer exponent");
            assert!(error.contains("nonnegative integer values"));
        }
    }
}

#[test]
fn every_signed_integer_exponent_class_rejects_negative_values() {
    let cases = [
        (
            Value::Int(IntValue::I8(2)),
            integer(IntegerStorage::I8(vec![2, -1]), vec![1, 2]),
        ),
        (
            Value::Int(IntValue::I16(2)),
            integer(IntegerStorage::I16(vec![2, -1]), vec![1, 2]),
        ),
        (
            Value::Int(IntValue::I32(2)),
            integer(IntegerStorage::I32(vec![2, -1]), vec![1, 2]),
        ),
        (
            Value::Int(IntValue::I64(2)),
            integer(IntegerStorage::I64(vec![2, -1]), vec![1, 2]),
        ),
    ];
    for (base, exponent) in cases {
        let error = try_integer_binary(&base, &exponent, IntegerBinaryOp::Power, "power")
            .expect_err("negative signed integer exponent");
        assert!(error.contains("nonnegative integer values"));
    }
}

#[test]
fn scalar_integer_exponents_do_not_round_uint64_inputs_through_f64() {
    let result = try_integer_binary(
        &integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1]),
        &Value::Num(1.0),
        IntegerBinaryOp::Power,
        "power",
    )
    .expect("integer operation")
    .expect("integer path");
    assert_eq!(result, Value::Int(IntValue::U64(u64::MAX)));
}

#[test]
fn large_integral_scalar_double_exponents_remain_valid_and_saturate_exactly() {
    let exponent = Value::Num(1.0e20);
    let cases = [
        (Value::Int(IntValue::I8(0)), Value::Int(IntValue::I8(0))),
        (Value::Int(IntValue::I16(1)), Value::Int(IntValue::I16(1))),
        (Value::Int(IntValue::I32(-1)), Value::Int(IntValue::I32(1))),
        (
            Value::Int(IntValue::I64(2)),
            Value::Int(IntValue::I64(i64::MAX)),
        ),
        (
            Value::Int(IntValue::U64(2)),
            Value::Int(IntValue::U64(u64::MAX)),
        ),
    ];
    for (base, expected) in cases {
        let result = try_integer_binary(&base, &exponent, IntegerBinaryOp::Power, "power").unwrap();
        assert_eq!(result, Some(expected));
    }
}

#[test]
fn integral_scalar_division_preserves_exact_uint64_values() {
    let result = try_integer_binary(
        &integer(IntegerStorage::U64(vec![u64::MAX, 3]), vec![1, 2]),
        &Value::Num(2.0),
        IntegerBinaryOp::Divide,
        "rdivide",
    )
    .expect("integer operation")
    .expect("integer path");
    assert_eq!(
        result,
        integer(IntegerStorage::U64(vec![1_u64 << 63, 2]), vec![1, 2])
    );

    let result = try_integer_binary(
        &Value::Num(2.0),
        &integer(IntegerStorage::U64(vec![u64::MAX, 2]), vec![1, 2]),
        IntegerBinaryOp::Divide,
        "ldivide",
    )
    .expect("integer operation")
    .expect("integer path");
    assert_eq!(result, integer(IntegerStorage::U64(vec![0, 1]), vec![1, 2]));
}

#[test]
fn integral_scalar_arithmetic_preserves_int64_and_uint64_bits() {
    let uint64 = Value::Int(IntValue::U64((1_u64 << 63) + 1));
    let uint64_add = try_integer_binary(&uint64, &Value::Num(1.0), IntegerBinaryOp::Add, "plus")
        .expect("integer operation")
        .expect("integer path");
    assert_eq!(uint64_add, Value::Int(IntValue::U64((1_u64 << 63) + 2)));

    let uint64_subtract = try_integer_binary(
        &Value::Int(IntValue::U64(u64::MAX)),
        &Value::Num(1.0),
        IntegerBinaryOp::Subtract,
        "minus",
    )
    .expect("integer operation")
    .expect("integer path");
    assert_eq!(uint64_subtract, Value::Int(IntValue::U64(u64::MAX - 1)));

    let uint64_multiply = try_integer_binary(
        &uint64,
        &Value::Num(1.0),
        IntegerBinaryOp::Multiply,
        "times",
    )
    .expect("integer operation")
    .expect("integer path");
    assert_eq!(uint64_multiply, uint64);

    let int64_add = try_integer_binary(
        &Value::Int(IntValue::I64(i64::MIN)),
        &Value::Num(1.0),
        IntegerBinaryOp::Add,
        "plus",
    )
    .expect("integer operation")
    .expect("integer path");
    assert_eq!(int64_add, Value::Int(IntValue::I64(i64::MIN + 1)));

    let int64_reverse_subtract = try_integer_binary(
        &Value::Num(1.0),
        &Value::Int(IntValue::I64(i64::MIN)),
        IntegerBinaryOp::Subtract,
        "minus",
    )
    .expect("integer operation")
    .expect("integer path");
    assert_eq!(int64_reverse_subtract, Value::Int(IntValue::I64(i64::MAX)));
}

#[test]
fn nonintegral_scalar_double_arithmetic_uses_extended_precision_for_64_bit_storage() {
    let base = (1_u64 << 53) + 1;
    let sum = try_integer_binary(
        &Value::Int(IntValue::U64(base)),
        &Value::Num(0.5),
        IntegerBinaryOp::Add,
        "plus",
    )
    .expect("integer operation")
    .expect("integer path");
    assert_eq!(sum, Value::Int(IntValue::U64(base + 1)));

    let product = try_integer_binary(
        &Value::Int(IntValue::U64(u64::MAX)),
        &Value::Num(0.5),
        IntegerBinaryOp::Multiply,
        "times",
    )
    .expect("integer operation")
    .expect("integer path");
    assert_eq!(product, Value::Int(IntValue::U64(1_u64 << 63)));

    let quotient = try_integer_binary(
        &Value::Int(IntValue::I64(7)),
        &Value::Num(2.5),
        IntegerBinaryOp::Divide,
        "rdivide",
    )
    .expect("integer operation")
    .expect("integer path");
    assert_eq!(quotient, Value::Int(IntValue::I64(3)));

    let reverse_subtract = try_integer_binary(
        &Value::Num(0.5),
        &Value::Int(IntValue::U64(base)),
        IntegerBinaryOp::Subtract,
        "minus",
    )
    .expect("integer operation")
    .expect("integer path");
    assert_eq!(reverse_subtract, Value::Int(IntValue::U64(0)));
}

#[test]
fn exact_remainder_preserves_integer_classes_and_matlab_sign_rules() {
    let rem = try_integer_remainder(
        &Value::Int(IntValue::I64(-7)),
        &Value::Int(IntValue::I64(4)),
        IntegerRemainderOp::Rem,
        "rem",
    )
    .expect("integer remainder")
    .expect("integer path");
    assert_eq!(rem, Value::Int(IntValue::I64(-3)));

    let modulus = try_integer_remainder(
        &Value::Int(IntValue::I64(-7)),
        &Value::Int(IntValue::I64(4)),
        IntegerRemainderOp::Mod,
        "mod",
    )
    .expect("integer modulus")
    .expect("integer path");
    assert_eq!(modulus, Value::Int(IntValue::I64(1)));

    let uint64 = try_integer_remainder(
        &Value::Int(IntValue::U64(u64::MAX)),
        &Value::Int(IntValue::U64(3)),
        IntegerRemainderOp::Rem,
        "rem",
    )
    .expect("integer remainder")
    .expect("integer path");
    assert_eq!(uint64, Value::Int(IntValue::U64(0)));
}

#[test]
fn exact_remainder_handles_zero_divisors_broadcasting_and_class_errors() {
    let rem_zero = try_integer_remainder(
        &Value::Int(IntValue::I8(-7)),
        &Value::Int(IntValue::I8(0)),
        IntegerRemainderOp::Rem,
        "rem",
    )
    .expect("integer remainder")
    .expect("integer path");
    assert_eq!(rem_zero, Value::Int(IntValue::I8(0)));

    let mod_zero = try_integer_remainder(
        &Value::Int(IntValue::I8(-7)),
        &Value::Int(IntValue::I8(0)),
        IntegerRemainderOp::Mod,
        "mod",
    )
    .expect("integer modulus")
    .expect("integer path");
    assert_eq!(mod_zero, Value::Int(IntValue::I8(-7)));

    let broadcast = try_integer_remainder(
        &integer(IntegerStorage::U64(vec![u64::MAX, 8]), vec![1, 2]),
        &Value::Int(IntValue::U64(3)),
        IntegerRemainderOp::Mod,
        "mod",
    )
    .expect("integer modulus")
    .expect("integer path");
    assert_eq!(
        broadcast,
        integer(IntegerStorage::U64(vec![0, 2]), vec![1, 2])
    );

    let error = try_integer_remainder(
        &Value::Int(IntValue::I8(1)),
        &Value::Int(IntValue::U8(1)),
        IntegerRemainderOp::Rem,
        "rem",
    )
    .expect_err("mixed classes must fail");
    assert!(error.contains("same integer class"));
}

#[test]
fn exact_remainder_supports_integral_scalar_double_without_64_bit_loss() {
    let rem = try_integer_remainder(
        &Value::Int(IntValue::U64(u64::MAX)),
        &Value::Num(2.0),
        IntegerRemainderOp::Rem,
        "rem",
    )
    .expect("integer remainder")
    .expect("integer path");
    assert_eq!(rem, Value::Int(IntValue::U64(1)));

    let modulus = try_integer_remainder(
        &Value::Num(4.0),
        &integer(IntegerStorage::I64(vec![-7, 7]), vec![1, 2]),
        IntegerRemainderOp::Mod,
        "mod",
    )
    .expect("integer modulus")
    .expect("integer path");
    assert_eq!(
        modulus,
        integer(IntegerStorage::I64(vec![-3, 4]), vec![1, 2])
    );

    let nonscalar = try_integer_remainder(
        &Value::Int(IntValue::I8(1)),
        &Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).expect("double tensor")),
        IntegerRemainderOp::Rem,
        "rem",
    )
    .expect_err("integer with nonscalar double must fail");
    assert!(nonscalar.contains("scalar double"));
}

#[test]
fn nonintegral_scalar_double_remainders_keep_smaller_integer_classes() {
    let rem = try_integer_remainder(
        &Value::Int(IntValue::I8(-7)),
        &Value::Num(2.5),
        IntegerRemainderOp::Rem,
        "rem",
    )
    .expect("integer remainder")
    .expect("integer path");
    assert_eq!(rem, Value::Int(IntValue::I8(-2)));

    let modulus = try_integer_remainder(
        &Value::Int(IntValue::I8(-7)),
        &Value::Num(2.5),
        IntegerRemainderOp::Mod,
        "mod",
    )
    .expect("integer modulus")
    .expect("integer path");
    assert_eq!(modulus, Value::Int(IntValue::I8(1)));

    let reverse = try_integer_remainder(
        &Value::Num(2.5),
        &Value::Int(IntValue::U16(2)),
        IntegerRemainderOp::Rem,
        "rem",
    )
    .expect("integer remainder")
    .expect("integer path");
    assert_eq!(reverse, Value::Int(IntValue::U16(1)));

    let rem_zero = try_integer_remainder(
        &Value::Int(IntValue::I8(7)),
        &Value::Num(0.0),
        IntegerRemainderOp::Rem,
        "rem",
    )
    .expect("integer remainder")
    .expect("integer path");
    assert_eq!(rem_zero, Value::Int(IntValue::I8(0)));

    let mod_zero = try_integer_remainder(
        &Value::Int(IntValue::I8(7)),
        &Value::Num(0.0),
        IntegerRemainderOp::Mod,
        "mod",
    )
    .expect("integer modulus")
    .expect("integer path");
    assert_eq!(mod_zero, Value::Int(IntValue::I8(7)));
}

#[test]
fn nonfinite_scalar_double_remainders_keep_64_bit_integer_paths() {
    let rem_infinity = try_integer_remainder(
        &Value::Int(IntValue::I64(i64::MAX)),
        &Value::Num(f64::INFINITY),
        IntegerRemainderOp::Rem,
        "rem",
    )
    .expect("integer remainder")
    .expect("integer path");
    assert_eq!(rem_infinity, Value::Int(IntValue::I64(i64::MAX)));

    let mod_infinity = try_integer_remainder(
        &Value::Int(IntValue::U64(u64::MAX)),
        &Value::Num(f64::INFINITY),
        IntegerRemainderOp::Mod,
        "mod",
    )
    .expect("integer modulus")
    .expect("integer path");
    assert_eq!(mod_infinity, Value::Int(IntValue::U64(u64::MAX)));

    let opposite_sign_modulus = try_integer_remainder(
        &Value::Int(IntValue::I64(-3)),
        &Value::Num(f64::INFINITY),
        IntegerRemainderOp::Mod,
        "mod",
    )
    .expect("integer modulus")
    .expect("integer path");
    assert_eq!(opposite_sign_modulus, Value::Int(IntValue::I64(i64::MAX)));

    let nan_remainder = try_integer_remainder(
        &Value::Int(IntValue::I64(3)),
        &Value::Num(f64::NAN),
        IntegerRemainderOp::Rem,
        "rem",
    )
    .expect("integer remainder")
    .expect("integer path");
    assert_eq!(nan_remainder, Value::Int(IntValue::I64(0)));

    let reverse_infinity = try_integer_remainder(
        &Value::Num(f64::INFINITY),
        &Value::Int(IntValue::U64(3)),
        IntegerRemainderOp::Mod,
        "mod",
    )
    .expect("integer modulus")
    .expect("integer path");
    assert_eq!(reverse_infinity, Value::Int(IntValue::U64(0)));
}

#[test]
fn nonintegral_scalar_double_remainders_use_extended_precision_for_64_bit_storage() {
    let remainder = try_integer_remainder(
        &Value::Int(IntValue::U64((1_u64 << 53) + 1)),
        &Value::Num(2.5),
        IntegerRemainderOp::Rem,
        "rem",
    )
    .expect("integer remainder")
    .expect("integer path");
    assert_eq!(remainder, Value::Int(IntValue::U64(1)));

    let modulus = try_integer_remainder(
        &Value::Int(IntValue::I64(-7)),
        &Value::Num(2.5),
        IntegerRemainderOp::Mod,
        "mod",
    )
    .expect("integer modulus")
    .expect("integer path");
    assert_eq!(modulus, Value::Int(IntValue::I64(1)));
}

#[test]
fn invalid_scalar_double_integer_exponents_are_rejected() {
    let square_root = try_integer_binary(
        &Value::Int(IntValue::I8(2)),
        &Value::Num(0.5),
        IntegerBinaryOp::Power,
        "power",
    )
    .expect_err("fractional exponent must be rejected");
    assert!(square_root.contains("nonnegative integer values"));

    let fractional = try_integer_binary(
        &Value::Int(IntValue::I64(7)),
        &Value::Num(2.5),
        IntegerBinaryOp::Power,
        "power",
    )
    .expect_err("fractional exponent must be rejected");
    assert!(fractional.contains("nonnegative integer values"));

    let complex_required = try_integer_binary(
        &Value::Int(IntValue::I8(-1)),
        &Value::Num(0.5),
        IntegerBinaryOp::Power,
        "power",
    )
    .expect_err("fractional exponent must be rejected");
    assert!(complex_required.contains("nonnegative integer values"));

    let inverse = try_integer_binary(
        &Value::Int(IntValue::U64(7)),
        &Value::Num(-1.0),
        IntegerBinaryOp::Power,
        "power",
    )
    .expect_err("negative exponent must be rejected");
    assert!(inverse.contains("nonnegative integer values"));

    let integer_exponent = try_integer_binary(
        &Value::Num(0.5),
        &Value::Int(IntValue::I16(-2)),
        IntegerBinaryOp::Power,
        "power",
    )
    .expect_err("negative integer exponent must be rejected");
    assert!(integer_exponent.contains("nonnegative integer values"));
}
