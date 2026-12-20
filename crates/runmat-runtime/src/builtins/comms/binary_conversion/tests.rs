use super::*;
use futures::executor::block_on;
use runmat_value::StringArray;

fn tensor(data: Vec<f64>, shape: Vec<usize>) -> Value {
    Value::Tensor(Tensor::new(data, shape).expect("tensor"))
}

fn single_tensor(data: Vec<f32>, shape: Vec<usize>) -> Value {
    Value::Tensor(Tensor::from_f32(data, shape).expect("single tensor"))
}

fn integer_tensor(storage: IntegerStorage, shape: Vec<usize>) -> Value {
    Value::Tensor(Tensor::new_integer(storage, shape).expect("integer tensor"))
}

fn bi2de(value: Value, rest: Vec<Value>) -> Value {
    block_on(super::bi2de_builtin(
        value,
        crate::builtins::common::test_support::builtin_arguments(rest),
    ))
    .expect("bi2de")
}

fn de2bi(value: Value, rest: Vec<Value>) -> Tensor {
    match block_on(super::de2bi_builtin(
        value,
        crate::builtins::common::test_support::builtin_arguments(rest),
    ))
    .expect("de2bi")
    {
        Value::Tensor(tensor) => tensor,
        other => panic!("expected Tensor, got {other:?}"),
    }
}

fn dec2bin(value: Value, rest: Vec<Value>) -> CharArray {
    match block_on(super::dec2bin_builtin(
        value,
        crate::builtins::common::test_support::builtin_arguments(rest),
    ))
    .expect("dec2bin")
    {
        Value::CharArray(chars) => chars,
        other => panic!("expected CharArray, got {other:?}"),
    }
}

fn dec2hex(value: Value, rest: Vec<Value>) -> CharArray {
    match block_on(super::dec2hex_builtin(
        value,
        crate::builtins::common::test_support::builtin_arguments(rest),
    ))
    .expect("dec2hex")
    {
        Value::CharArray(chars) => chars,
        other => panic!("expected CharArray, got {other:?}"),
    }
}

fn bin2dec(value: Value) -> Value {
    block_on(super::bin2dec_builtin(value)).expect("bin2dec")
}

fn hex2dec(value: Value) -> Value {
    block_on(super::hex2dec_builtin(value)).expect("hex2dec")
}

fn value_data(value: Value) -> Vec<f64> {
    match value {
        Value::Num(n) => vec![n],
        Value::Int(integer) => vec![integer.to_f64()],
        Value::Tensor(tensor) => tensor.materialize_f64(),
        other => panic!("expected numeric output, got {other:?}"),
    }
}

#[test]
fn paired_digit_conversions_preserve_numeric_input_classes() {
    let single = single_tensor(vec![1.0, 0.0, 1.0], vec![1, 3]);
    let Value::Tensor(single_result) = bi2de(single, vec![]) else {
        panic!("single result must retain single storage");
    };
    assert_eq!(single_result.numeric_dtype(), NumericDType::F32);
    assert_eq!(single_result.materialize_f64(), vec![5.0]);

    assert_eq!(
        bi2de(
            integer_tensor(IntegerStorage::U8(vec![1, 0, 1]), vec![1, 3]),
            vec![]
        ),
        Value::Int(IntValue::U8(5))
    );
    assert_eq!(
        bi2de(
            integer_tensor(IntegerStorage::U8(vec![1; 9]), vec![1, 9]),
            vec![]
        ),
        Value::Int(IntValue::U16(511))
    );
    let digits = de2bi(
        integer_tensor(IntegerStorage::I16(vec![2, 3]), vec![2, 1]),
        vec![Value::Num(3.0)],
    );
    assert_eq!(digits.numeric_dtype(), NumericDType::I16);
    assert_eq!(digits.materialize_f64(), vec![0.0, 1.0, 1.0, 1.0, 0.0, 0.0]);

    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    let unsigned = de2bi(Value::Int(IntValue::U64(u64::MAX)), vec![]);
    assert_eq!(unsigned.numeric_dtype(), NumericDType::U64);
    assert_eq!(unsigned.shape(), &[1, 64]);
    assert_eq!(unsigned.materialize_f64().iter().sum::<f64>(), 64.0);
    let nd = de2bi(tensor(vec![1.0, 2.0], vec![1, 1, 2]), vec![]);
    assert_eq!(nd.shape(), &[2, 2]);
    assert_eq!(nd.materialize_f64(), vec![1.0, 0.0, 0.0, 1.0]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn low_rank_digit_inputs_follow_conversion_matrix_geometry() {
    let Value::Tensor(empty) = bi2de(tensor(vec![1.0], vec![]), vec![]) else {
        panic!("rank-zero digit geometry has no matrix rows")
    };
    assert_eq!(empty.shape(), &[0, 1]);
    assert!(empty.materialize_f64().is_empty());
    assert_eq!(
        bi2de(tensor(vec![1.0, 0.0, 1.0], vec![3]), vec![]),
        Value::Num(5.0)
    );
    for shape in [vec![], vec![1]] {
        let digits = de2bi(tensor(vec![5.0], shape), vec![]);
        assert_eq!(digits.shape(), &[1, 3]);
        assert_eq!(digits.materialize_f64(), vec![1.0, 0.0, 1.0]);
    }
}

#[test]
fn empty_and_nd_digit_shapes_are_explicit() {
    let empty_digits = bi2de(tensor(vec![], vec![0, 3]), vec![]);
    let Value::Tensor(empty_decimals) = empty_digits else {
        panic!("empty digit matrix should return an empty column");
    };
    assert_eq!(empty_decimals.shape(), &[0, 1]);
    let empty_expansion = de2bi(tensor(vec![], vec![0, 3]), vec![]);
    assert_eq!(empty_expansion.shape(), &[0, 0]);
    let err = block_on(super::bi2de_builtin(
        tensor(vec![1.0, 0.0], vec![1, 1, 2]),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .expect_err("bi2de rejects N-D digit arrays");
    assert!(err.to_string().contains("vector or 2-D matrix"));
}

#[test]
fn extension_forms_reject_in_matlab_mode_before_conversion() {
    let _matlab = crate::compatibility::push_runmat_extensions_enabled(false);
    let err = block_on(super::bi2de_builtin(
        tensor(vec![1.0, 0.0, 1.0], vec![1, 3]),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Int(IntValue::U8(2))]),
    ))
    .expect_err("typed base should be mode gated");
    assert_eq!(
        err.identifier(),
        Some("RunMat:compatibility:Bi2deIntegerBaseExtension")
    );

    let err = block_on(super::de2bi_builtin(
        Value::Int(IntValue::U64(u64::MAX)),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .expect_err("wide integer should be mode gated");
    assert_eq!(
        err.identifier(),
        Some("RunMat:compatibility:De2biWideIntegerExtension")
    );

    let err = block_on(super::de2bi_builtin(
        Value::Bool(true),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .expect_err("logical data should be mode gated");
    assert_eq!(
        err.identifier(),
        Some("RunMat:compatibility:De2biLogicalInputExtension")
    );

    let err = block_on(super::de2bi_builtin(
        tensor(vec![1.0, 2.0], vec![1, 1, 2]),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .expect_err("N-D input should be mode gated");
    assert_eq!(err.identifier(), DE2BI_ND_INPUT_EXTENSION.error_identifier);
}

#[test]
fn resident_conversion_extension_rejects_before_provider_download() {
    use crate::builtins::common::{gpu_helpers, test_support};

    test_support::with_test_provider(|provider| {
        let digits = Tensor::new(vec![1.0, 0.0, 1.0], vec![1, 3]).unwrap();
        let handle = gpu_helpers::upload_tensor(provider, &digits).expect("upload");
        provider.reset_telemetry();
        let _matlab = crate::compatibility::push_runmat_extensions_enabled(false);
        let bi_error = block_on(super::bi2de_builtin(
            Value::GpuTensor(handle.clone()),
            crate::builtins::common::test_support::builtin_arguments(vec![]),
        ))
        .expect_err("resident input must reject");
        assert_eq!(
            bi_error.identifier(),
            BI2DE_GPU_INPUT_EXTENSION.error_identifier
        );
        let de_error = block_on(super::de2bi_builtin(
            Value::GpuTensor(handle.clone()),
            crate::builtins::common::test_support::builtin_arguments(vec![]),
        ))
        .expect_err("resident input must reject");
        assert_eq!(
            de_error.identifier(),
            DE2BI_GPU_INPUT_EXTENSION.error_identifier
        );
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
        drop(_matlab);
        let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
        assert_eq!(
            value_data(
                block_on(super::bi2de_builtin(
                    Value::GpuTensor(handle.clone()),
                    crate::builtins::common::test_support::builtin_arguments(vec![]),
                ))
                .expect("RunMat resident digit conversion")
            ),
            vec![5.0]
        );
        let expanded = block_on(super::de2bi_builtin(
            Value::GpuTensor(handle.clone()),
            crate::builtins::common::test_support::builtin_arguments(vec![]),
        ))
        .expect("RunMat resident decimal conversion");
        assert_eq!(value_data(expanded), vec![1.0, 0.0, 1.0]);
        assert!(provider.telemetry_snapshot().download_bytes > 0);
        handle.release().expect("release fixture handle");
    });
}

fn char_rows(chars: &CharArray) -> Vec<String> {
    (0..chars.rows)
        .map(|row| {
            let start = row * chars.cols;
            let end = start + chars.cols;
            runmat_value::decode_utf16_code_units(&chars.data()[start..end])
                .expect("valid text fixture")
        })
        .collect()
}

#[test]
fn bi2de_row_vector_defaults_to_right_msb() {
    assert_eq!(
        value_data(bi2de(tensor(vec![1.0, 0.0, 1.0, 0.0], vec![1, 4]), vec![])),
        vec![5.0]
    );
}

#[test]
fn bi2de_long_zero_padding_does_not_overflow() {
    let mut right_msb = vec![0.0; 140];
    right_msb[0] = 1.0;
    assert_eq!(
        value_data(bi2de(tensor(right_msb, vec![1, 140]), vec![])),
        vec![1.0]
    );

    let mut left_msb = vec![0.0; 140];
    left_msb[139] = 1.0;
    assert_eq!(
        value_data(bi2de(
            tensor(left_msb, vec![1, 140]),
            vec![Value::String("left-msb".to_string().into())],
        )),
        vec![1.0]
    );
}

#[test]
fn bi2de_left_msb_flag() {
    assert_eq!(
        value_data(bi2de(
            tensor(vec![1.0, 0.0, 1.0, 0.0], vec![1, 4]),
            vec![Value::from("left-msb")]
        )),
        vec![10.0]
    );
}

#[test]
fn bi2de_converts_each_matrix_row() {
    let out = bi2de(
        tensor(
            vec![
                1.0, 0.0, 1.0, // first column
                0.0, 1.0, 1.0, // second column
                1.0, 1.0, 0.0, // third column
            ],
            vec![3, 3],
        ),
        vec![],
    );
    let Value::Tensor(tensor) = out else {
        panic!("expected column vector")
    };
    assert_eq!(tensor.shape(), &[3, 1]);
    assert_eq!(tensor.materialize_f64(), vec![5.0, 6.0, 3.0]);
}

#[test]
fn bi2de_accepts_arbitrary_base() {
    assert_eq!(
        value_data(bi2de(
            tensor(vec![2.0, 1.0, 0.0], vec![1, 3]),
            vec![Value::Num(3.0)]
        )),
        vec![5.0]
    );
    assert_eq!(
        value_data(bi2de(
            tensor(vec![2.0, 1.0, 0.0], vec![1, 3]),
            vec![Value::Num(3.0), Value::from("left-msb")]
        )),
        vec![21.0]
    );
}

#[test]
fn bi2de_rejects_digits_outside_base() {
    let err = block_on(super::bi2de_builtin(
        tensor(vec![1.0, 2.0], vec![1, 2]),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .expect_err("invalid binary digit should fail");
    assert!(err.to_string().contains("digit values must be integers"));
    assert_eq!(err.identifier(), BI2DE_ERROR_INPUT.identifier);
}

#[test]
fn digit_conversion_errors_have_typed_operation_and_role_owners() {
    let digits = || tensor(vec![1.0], vec![1, 1]);
    for (input, controls, descriptor) in [
        (digits(), vec![Value::Num(1.0)], &BI2DE_ERROR_BASE),
        (digits(), vec![Value::from("sideways")], &BI2DE_ERROR_ORDER),
        (
            tensor(vec![1.0; 54], vec![1, 54]),
            vec![],
            &BI2DE_ERROR_RANGE,
        ),
    ] {
        let error = block_on(super::bi2de_builtin(
            input,
            crate::builtins::common::test_support::builtin_arguments(controls),
        ))
        .expect_err("bi2de domain error");
        assert_eq!(error.identifier(), descriptor.identifier);
    }
    for (input, controls, descriptor) in [
        (Value::Num(-1.0), vec![], &DE2BI_ERROR_INPUT),
        (Value::Num(0.0), vec![Value::Num(0.0)], &DE2BI_ERROR_WIDTH),
        (
            Value::Num(1.0),
            vec![tensor(vec![], vec![0, 0]), Value::Num(1.0)],
            &DE2BI_ERROR_BASE,
        ),
        (
            Value::Num(1.0),
            vec![Value::from("sideways")],
            &DE2BI_ERROR_ORDER,
        ),
        (
            Value::Num(0.0),
            vec![Value::Num((MAX_DE2BI_OUTPUT_ELEMENTS + 1) as f64)],
            &DE2BI_ERROR_RESOURCE,
        ),
    ] {
        let error = block_on(super::de2bi_builtin(
            input,
            crate::builtins::common::test_support::builtin_arguments(controls),
        ))
        .expect_err("de2bi domain error");
        assert_eq!(error.identifier(), descriptor.identifier);
    }
}

#[test]
fn de2bi_uses_minimum_width_right_msb() {
    let out = de2bi(tensor(vec![0.0, 1.0, 2.0, 5.0], vec![1, 4]), vec![]);
    assert_eq!(out.shape(), &[4, 3]);
    assert_eq!(
        out.materialize_f64(),
        vec![
            0.0, 1.0, 0.0, 1.0, // 2^0 column
            0.0, 0.0, 1.0, 0.0, // 2^1 column
            0.0, 0.0, 0.0, 1.0, // 2^2 column
        ]
    );
}

#[test]
fn de2bi_respects_width_base_and_left_msb() {
    let out = de2bi(
        tensor(vec![5.0, 21.0], vec![2, 1]),
        vec![Value::Num(4.0), Value::Num(3.0), Value::from("left-msb")],
    );
    assert_eq!(out.shape(), &[2, 4]);
    assert_eq!(
        out.materialize_f64(),
        vec![
            0.0, 0.0, // 3^3 column
            0.0, 2.0, // 3^2 column
            1.0, 1.0, // 3^1 column
            2.0, 0.0, // 3^0 column
        ]
    );
}

#[test]
fn de2bi_round_trips_with_bi2de() {
    let decimals = tensor(vec![0.0, 1.0, 2.0, 7.0, 15.0], vec![5, 1]);
    let bits = de2bi(
        decimals,
        vec![Value::Num(4.0), Value::Num(2.0), Value::from("right-msb")],
    );
    let back = bi2de(Value::Tensor(bits), vec![Value::Num(2.0)]);
    let Value::Tensor(back) = back else {
        panic!("expected tensor")
    };
    assert_eq!(back.materialize_f64(), vec![0.0, 1.0, 2.0, 7.0, 15.0]);
}

#[test]
fn de2bi_accepts_empty_width_placeholder_with_base_and_order() {
    let out = de2bi(
        tensor(vec![5.0, 21.0], vec![2, 1]),
        vec![
            tensor(vec![], vec![0, 0]),
            Value::Num(3.0),
            Value::from("left-msb"),
        ],
    );
    assert_eq!(out.shape(), &[2, 3]);
    assert_eq!(
        out.materialize_f64(),
        vec![
            0.0, 2.0, // 3^2 column
            1.0, 1.0, // 3^1 column
            2.0, 0.0, // 3^0 column
        ]
    );
}

#[test]
fn de2bi_rejects_too_small_width() {
    let err = block_on(super::de2bi_builtin(
        Value::Num(8.0),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(3.0)]),
    ))
    .expect_err("width too small should fail");
    assert!(err.to_string().contains("N is too small"));
}

#[test]
fn digit_conversions_reject_zero_width_and_fractional_values_exactly() {
    let width = block_on(super::de2bi_builtin(
        Value::Num(0.0),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(0.0)]),
    ))
    .expect_err("explicit zero width is invalid even for zero input");
    assert!(width.to_string().contains("N must be a positive integer"));

    let near_integer = 2.0 + 5e-10;
    let base = block_on(super::bi2de_builtin(
        tensor(vec![1.0], vec![1, 1]),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(near_integer)]),
    ))
    .expect_err("fractional base is invalid");
    assert!(base.to_string().contains("nonnegative integer"));

    let width = block_on(super::de2bi_builtin(
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(1.0 + 5e-10)]),
    ))
    .expect_err("fractional width is invalid");
    assert!(width.to_string().contains("nonnegative integer"));

    let data = block_on(super::de2bi_builtin(
        Value::Num(1.0 + 5e-10),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .expect_err("fractional data is invalid");
    assert!(data.to_string().contains("nonnegative integer"));
}

#[test]
fn de2bi_rejects_excessive_output_before_allocation() {
    let err = block_on(super::de2bi_builtin(
        Value::Num(0.0),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(
            (MAX_DE2BI_OUTPUT_ELEMENTS + 1) as f64,
        )]),
    ))
    .expect_err("oversized output should fail");
    assert!(err.to_string().contains("requested output"));
}

#[test]
fn dec2bin_converts_scalars_vectors_and_min_digits() {
    let raw = CharArray::from_code_units(
        [1, 2, 0xD800, 0xFFFF]
            .into_iter()
            .map(runmat_value::Utf16CodeUnit::from_raw)
            .collect(),
        2,
        2,
    )
    .unwrap();
    assert_eq!(
        char_rows(&dec2hex(Value::CharArray(raw), vec![])),
        ["0001", "D800", "0002", "FFFF"]
    );
    assert_eq!(char_rows(&dec2bin(Value::Num(23.0), vec![])), vec!["10111"]);
    assert_eq!(
        char_rows(&dec2bin(Value::Num(23.0), vec![Value::Num(8.0)])),
        vec!["00010111"]
    );
    assert_eq!(
        char_rows(&dec2bin(Value::Num(0.0), vec![Value::Num(0.0)])),
        vec!["0"]
    );
    assert_eq!(
        char_rows(&dec2bin(
            tensor(vec![1023.0, 122.0, 14.0], vec![1, 3]),
            vec![]
        )),
        vec!["1111111111", "0001111010", "0000001110"]
    );
}

#[test]
fn logical_min_digits_controls_are_admitted_for_both_radices() {
    for width in [
        Value::Bool(false),
        Value::Bool(true),
        Value::LogicalArray(LogicalArray::new(vec![1], vec![1, 1]).expect("logical scalar")),
    ] {
        assert_eq!(
            char_rows(&dec2bin(Value::Num(23.0), vec![width.clone()])),
            vec!["10111"]
        );
        assert_eq!(
            char_rows(&dec2hex(Value::Num(23.0), vec![width])),
            vec!["17"]
        );
    }
}

#[test]
fn dec2bin_floors_fractional_numeric_input() {
    assert_eq!(char_rows(&dec2bin(Value::Num(12.5), vec![])), vec!["1100"]);
    assert_eq!(
        char_rows(&dec2bin(Value::Num(-12.5), vec![])),
        vec!["11110011"]
    );
}

#[test]
fn dec2bin_uses_twos_complement_for_negative_values() {
    assert_eq!(
        char_rows(&dec2bin(Value::Num(-1.0), vec![])),
        vec!["11111111"]
    );
    assert_eq!(
        char_rows(&dec2bin(Value::Num(-16.0), vec![])),
        vec!["11110000"]
    );
    assert_eq!(
        char_rows(&dec2bin(Value::Num(-16.0), vec![Value::Num(12.0)])),
        vec!["111111110000"]
    );
    assert_eq!(
        char_rows(&dec2bin(
            tensor(vec![-1.0, 1.0], vec![1, 2]),
            vec![Value::Num(4.0)]
        )),
        vec!["11111111", "00000001"]
    );
}

#[test]
fn dec2bin_preserves_signed_integer_storage_width() {
    assert_eq!(
        char_rows(&dec2bin(Value::Int(IntValue::I16(-1)), vec![])),
        vec!["1111111111111111"]
    );
    assert_eq!(
        char_rows(&dec2hex(Value::Int(IntValue::I32(-1)), vec![])),
        vec!["FFFFFFFF"]
    );
}

#[test]
fn dec2bin_rejects_floating_two_to_sixty_four() {
    let err = block_on(super::dec2bin_builtin(
        Value::Num(MAX_FLOAT_DECIMAL_INPUT),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .expect_err("2^64 should fail");
    assert!(err
        .to_string()
        .contains("outside the supported integer range"));
}

#[test]
fn dec2bin_rejects_excessive_output_before_allocation() {
    let err = block_on(super::dec2bin_builtin(
        tensor(vec![1.0, 2.0], vec![1, 2]),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(
            (MAX_DECIMAL_TEXT_OUTPUT_CHARS + 1) as f64,
        )]),
    ))
    .expect_err("oversized output should fail");
    assert!(err.to_string().contains("requested output"));
}

#[test]
fn decimal_text_conversion_flattens_nd_and_preserves_empty_rows() {
    let nd = dec2bin(tensor(vec![1.0, 2.0, 3.0, 4.0], vec![1, 2, 2]), vec![]);
    assert_eq!(char_rows(&nd), vec!["001", "010", "011", "100"]);
    let empty = dec2hex(tensor(vec![], vec![0, 3]), vec![]);
    assert_eq!((empty.rows, empty.cols), (0, 1));
    assert!(empty.data().is_empty());
}

#[test]
fn invalid_decimal_text_control_rejects_before_resident_download() {
    use crate::builtins::common::{gpu_helpers, test_support};

    test_support::with_test_provider(|provider| {
        let tensor = Tensor::new(vec![23.0], vec![1, 1]).expect("fixture tensor");
        let handle = gpu_helpers::upload_tensor(provider, &tensor).expect("upload");
        provider.reset_telemetry();
        for conversion in [TextConversion::Dec2Bin, TextConversion::Dec2Hex] {
            for invalid_width in [
                Value::Num(-1.0),
                Value::LogicalArray(
                    LogicalArray::new(vec![0, 1], vec![1, 2]).expect("logical vector"),
                ),
            ] {
                let error = block_on(decimal_to_text_builtin(
                    Value::GpuTensor(handle.clone()),
                    crate::builtins::common::test_support::builtin_arguments(vec![invalid_width]),
                    conversion,
                ))
                .expect_err("invalid width must reject");
                assert!(error.to_string().contains("minDigits"));
                assert_eq!(error.context.builtin.as_deref(), Some(conversion.name()));
            }
        }
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
        assert!(block_on(decimal_to_text_builtin(
            Value::GpuTensor(handle.clone()),
            crate::builtins::common::test_support::builtin_arguments(vec![Value::Bool(true)]),
            TextConversion::Dec2Bin,
        ))
        .is_ok());
        assert!(provider.telemetry_snapshot().download_bytes > 0);
        handle.release().expect("release fixture handle");
    });
}

#[test]
fn dec2hex_converts_scalars_vectors_and_min_digits() {
    assert_eq!(char_rows(&dec2hex(Value::Num(1023.0), vec![])), vec!["3FF"]);
    assert_eq!(
        char_rows(&dec2hex(Value::Num(1023.0), vec![Value::Num(6.0)])),
        vec!["0003FF"]
    );
    assert_eq!(
        char_rows(&dec2hex(
            tensor(vec![1023.0, 122.0, 14.0], vec![1, 3]),
            vec![]
        )),
        vec!["3FF", "07A", "00E"]
    );
}

#[test]
fn dec2hex_uses_twos_complement_and_requires_integers() {
    assert_eq!(char_rows(&dec2hex(Value::Num(-1.0), vec![])), vec!["FF"]);
    assert_eq!(char_rows(&dec2hex(Value::Num(-16.0), vec![])), vec!["F0"]);
    assert_eq!(
        char_rows(&dec2hex(Value::Num(-16.0), vec![Value::Num(4.0)])),
        vec!["FFF0"]
    );

    let err = block_on(super::dec2hex_builtin(
        Value::Num(12.5),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .expect_err("fractional dec2hex input should fail");
    assert!(err.to_string().contains("integer values"));
}

#[test]
fn bin2dec_accepts_scalar_text_char_matrices_and_string_arrays() {
    assert_eq!(
        value_data(bin2dec(Value::CharArray(CharArray::new_row("10111")))),
        vec![23.0]
    );

    let chars =
        CharArray::from_unicode_scalars("111111111100011110100000001110".chars().collect(), 3, 10)
            .expect("char matrix");
    let Value::Tensor(out) = bin2dec(Value::CharArray(chars)) else {
        panic!("expected tensor");
    };
    assert_eq!(out.shape(), &[3, 1]);
    assert_eq!(out.materialize_f64(), vec![1023.0, 122.0, 14.0]);

    let strings = StringArray::new(
        vec!["1111111111".into(), "1111010".into(), "1110".into()],
        vec![1, 3],
    )
    .expect("string array");
    let Value::Tensor(out) = bin2dec(Value::StringArray(strings)) else {
        panic!("expected tensor");
    };
    assert_eq!(out.shape(), &[1, 3]);
    assert_eq!(out.materialize_f64(), vec![1023.0, 122.0, 14.0]);
}

#[test]
fn bin2dec_accepts_prefixes_suffixes_and_cell_text() {
    assert_eq!(value_data(bin2dec(Value::from("0b111"))), vec![7.0]);
    assert_eq!(value_data(bin2dec(Value::from("0b111s32"))), vec![7.0]);
    assert_eq!(value_data(bin2dec(Value::from("0b11111111s8"))), vec![-1.0]);
    assert_eq!(
        value_data(bin2dec(Value::from(
            "0b1111111111111111111111111111111111111111111111111111111111111111s64"
        ))),
        vec![-1.0]
    );

    let cell = CellArray::new(
        vec![
            Value::CharArray(CharArray::new_row("101")),
            Value::from("0b1000"),
        ],
        1,
        2,
    )
    .expect("cell");
    let Value::Tensor(out) = bin2dec(Value::Cell(cell)) else {
        panic!("expected tensor");
    };
    assert_eq!(out.shape(), &[2, 1]);
    assert_eq!(out.materialize_f64(), vec![5.0, 8.0]);
}

#[test]
fn bin2dec_rejects_invalid_digits_and_inexact_results() {
    let err = block_on(super::bin2dec_builtin(Value::from("102")))
        .expect_err("invalid digit should fail");
    assert!(err.to_string().contains("invalid digits"));

    let err = block_on(super::bin2dec_builtin(Value::from("10_10")))
        .expect_err("underscore separators should fail");
    assert!(err.to_string().contains("invalid digits"));

    let err = block_on(super::bin2dec_builtin(Value::from("0b100000000u8")))
        .expect_err("unsigned suffix overflow should fail");
    assert!(err.to_string().contains("does not fit in suffix width"));

    let err = block_on(super::bin2dec_builtin(Value::from(
        "100000000000000000000000000000000000000000000000000000",
    )))
    .expect_err("inexact binary value should fail");
    assert!(err
        .to_string()
        .contains("maximum exact integer supported by RunMat"));
}

#[test]
fn hex2dec_accepts_text_shapes_prefixes_and_suffixes() {
    assert_eq!(
        value_data(hex2dec(Value::CharArray(CharArray::new_row("3FF")))),
        vec![1023.0]
    );

    let strings = StringArray::new(vec!["3FF".into(), "7A".into(), "E".into()], vec![1, 3])
        .expect("string array");
    let Value::Tensor(out) = hex2dec(Value::StringArray(strings)) else {
        panic!("expected tensor");
    };
    assert_eq!(out.shape(), &[1, 3]);
    assert_eq!(out.materialize_f64(), vec![1023.0, 122.0, 14.0]);

    assert_eq!(value_data(hex2dec(Value::from("0xFF"))), vec![255.0]);
    assert_eq!(value_data(hex2dec(Value::from("0xFFs32"))), vec![255.0]);
    assert_eq!(value_data(hex2dec(Value::from("0xFFs8"))), vec![-1.0]);
}

#[test]
fn hex2dec_rejects_invalid_digits() {
    let err = block_on(super::hex2dec_builtin(Value::from("0x1G")))
        .expect_err("invalid digit should fail");
    assert!(err.to_string().contains("invalid digits"));

    let err = block_on(super::hex2dec_builtin(Value::from("0x100u8")))
        .expect_err("unsigned suffix overflow should fail");
    assert!(err.to_string().contains("does not fit in suffix width"));

    let err = block_on(super::hex2dec_builtin(Value::from("0x20000000000000")))
        .expect_err("inexact hex value should fail");
    assert!(err
        .to_string()
        .contains("maximum exact integer supported by RunMat"));
}

#[test]
fn singleton_string_arrays_scalarize_and_empty_arrays_keep_their_shape() {
    for (text, radix) in [
        ("101", TextConversion::Bin2Dec),
        ("A", TextConversion::Hex2Dec),
    ] {
        for shape in [vec![1], vec![1, 1, 1]] {
            let input = StringArray::new(vec![text.into()], shape).expect("singleton string");
            let output = block_on(text_to_decimal_builtin(Value::StringArray(input), radix))
                .expect("singleton conversion");
            assert!(matches!(output, Value::Num(_)));
        }
        let input = StringArray::new(vec![], vec![0, 2]).expect("empty string array");
        let Value::Tensor(output) =
            block_on(text_to_decimal_builtin(Value::StringArray(input), radix))
                .expect("empty conversion")
        else {
            panic!("empty string array must produce an empty tensor");
        };
        assert_eq!(output.shape(), &[0, 2]);
    }
}

#[test]
fn nested_text_cells_reject_multi_item_string_and_multirow_character_values() {
    let bad_string = Value::StringArray(
        StringArray::new(vec!["1".into(), "0".into()], vec![1, 2]).expect("two-item string array"),
    );
    let bad_char = Value::CharArray(
        CharArray::from_unicode_scalars("1010".chars().collect(), 2, 2)
            .expect("two-row char array"),
    );
    for nested in [bad_string, bad_char] {
        let cell = CellArray::new(vec![nested], 1, 1).expect("cell");
        for radix in [TextConversion::Bin2Dec, TextConversion::Hex2Dec] {
            let error = block_on(text_to_decimal_builtin(Value::Cell(cell.clone()), radix))
                .expect_err("nested non-scalar text must reject");
            assert!(error
                .to_string()
                .contains("cell array elements must be text"));
        }
    }
}

#[test]
fn bi2de_and_de2bi_scalar_integers_remain_exact() {
    assert_eq!(
        integer_to_nonnegative(&IntValue::U64(u64::MAX), DE2BI_INPUT_OWNER, "D").unwrap(),
        u128::from(u64::MAX)
    );
    assert_eq!(
        block_on(decimal_vector_from_value(Value::Int(IntValue::U64(
            u64::MAX
        ))))
        .unwrap(),
        (vec![u128::from(u64::MAX)], NumericDType::U64)
    );
    let digits = block_on(digit_matrix_from_value(
        Value::Int(IntValue::U8(1)),
        BI2DE_NAME,
    ))
    .unwrap();
    assert_eq!(digits.data, vec![1]);
    assert!(integer_to_nonnegative(&IntValue::I8(-1), DE2BI_INPUT_OWNER, "D").is_err());
    assert!(block_on(decimal_vector_from_value(Value::Int(IntValue::I8(-1)))).is_err());
}

#[test]
fn dec_text_min_digits_rejects_exact_integer_resource_overflow() {
    let too_wide = IntValue::U64(MAX_DECIMAL_TEXT_OUTPUT_CHARS as u64 + 1);
    let err = block_on(super::dec2bin_builtin(
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Int(too_wide)]),
    ))
    .expect_err("wide typed minDigits should reject before allocation");
    assert!(err.to_string().contains("requested output"));
    assert_eq!(err.identifier(), None);

    let width = Tensor::new_integer(
        IntegerStorage::U64(vec![MAX_DECIMAL_TEXT_OUTPUT_CHARS as u64 + 1]),
        vec![1, 1],
    )
    .unwrap();
    let err = block_on(super::dec2hex_builtin(
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Tensor(width)]),
    ))
    .expect_err("wide typed tensor minDigits should reject before allocation");
    assert!(err.to_string().contains("requested output"));
    assert_eq!(err.identifier(), None);
}

#[test]
fn bi2de_and_de2bi_typed_integer_tensors_remain_exact() {
    let digits = integer_tensor(IntegerStorage::U64(vec![1, 0, 1]), vec![1, 3]);
    assert_eq!(value_data(bi2de(digits, vec![])), vec![5.0]);

    let width = Tensor::new_integer(IntegerStorage::U16(vec![12]), vec![1, 1]).unwrap();
    assert_eq!(
        scalar_number(
            &Value::Tensor(width),
            NumericParseOwner::Digit(DigitError::De2biWidth),
            "N"
        )
        .unwrap(),
        12.0
    );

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
        let width = Tensor::new_integer(storage, vec![1, 1]).expect("typed width");
        assert_eq!(parse_width(&Value::Tensor(width)).unwrap(), Some(2));
    }

    let empty = Tensor::new_integer(IntegerStorage::U16(Vec::new()), vec![0, 1]).unwrap();
    assert!(is_empty_numeric(&Value::Tensor(empty)));

    assert_eq!(
        block_on(decimal_vector_from_value(integer_tensor(
            IntegerStorage::U64(vec![u64::MAX]),
            vec![1, 1],
        )))
        .unwrap(),
        (vec![u128::from(u64::MAX)], NumericDType::U64)
    );

    let err = block_on(super::de2bi_builtin(
        integer_tensor(IntegerStorage::I16(vec![-1]), vec![1, 1]),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .expect_err("negative signed integer tensor should fail");
    assert!(err.to_string().contains("nonnegative integer"));
}

#[test]
fn dec2bin_and_dec2hex_typed_integer_tensors_preserve_storage_width() {
    assert_eq!(
        char_rows(&dec2bin(
            integer_tensor(IntegerStorage::I16(vec![-1, 1]), vec![1, 2]),
            vec![],
        )),
        vec!["1111111111111111", "0000000000000001"]
    );
    assert_eq!(
        char_rows(&dec2hex(
            integer_tensor(IntegerStorage::I32(vec![-1, 255]), vec![1, 2]),
            vec![],
        )),
        vec!["FFFFFFFF", "000000FF"]
    );
    assert_eq!(
        char_rows(&dec2hex(
            integer_tensor(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1]),
            vec![],
        )),
        vec!["FFFFFFFFFFFFFFFF"]
    );
}

#[test]
fn binary_conversions_accept_native_single_storage() {
    assert_eq!(
        value_data(bi2de(
            single_tensor(vec![1.0, 0.0, 1.0], vec![1, 3]),
            vec![],
        )),
        vec![5.0]
    );
    assert_eq!(
        de2bi(single_tensor(vec![5.0], vec![1, 1]), vec![]).materialize_f64(),
        vec![1.0, 0.0, 1.0]
    );
    assert_eq!(
        char_rows(&dec2hex(single_tensor(vec![15.0], vec![1, 1]), vec![])),
        vec!["F"]
    );
}
