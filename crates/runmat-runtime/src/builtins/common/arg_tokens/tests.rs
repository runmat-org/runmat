use super::*;
use runmat_builtins::{LiteralValue, ResolveContext};
use runmat_value::{IntValue, IntegerStorage, NumericStorage, Tensor};

#[test]
fn borrowed_scalar_keywords_match_without_decoded_text_storage() {
    for value in [
        Value::from("CiRcUlAr"),
        Value::CharArray(runmat_value::CharArray::new_row("CiRcUlAr")),
    ] {
        assert!(scalar_keyword_eq(&value, "circular", "paddata").unwrap());
        assert!(!scalar_keyword_eq(&value, "edge", "paddata").unwrap());
        assert!(scalar_keyword_eq_exact(&value, "CiRcUlAr", "gpuDeviceCount").unwrap());
        assert!(!scalar_keyword_eq_exact(&value, "circular", "gpuDeviceCount").unwrap());
    }
    assert!(scalar_keyword_eq(&Value::Num(1.0), "edge", "paddata").is_err());
    assert!(scalar_keyword_eq(
        &Value::String(runmat_value::StringElement::Missing),
        "edge",
        "paddata"
    )
    .is_err());
}

#[test]
fn tokens_from_context_lowercases_strings() {
    let ctx = ResolveContext::new(vec![LiteralValue::String("OmItNaN".to_string())]);
    assert_eq!(
        tokens_from_context(&ctx),
        vec![ArgToken::String("omitnan".to_string())]
    );
}

#[test]
fn tokens_from_context_handles_vectors() {
    let ctx = ResolveContext::new(vec![LiteralValue::Vector(vec![
        LiteralValue::Number(1.0),
        LiteralValue::Bool(true),
    ])]);
    assert_eq!(
        tokens_from_context(&ctx),
        vec![ArgToken::Vector(vec![
            ArgToken::Number(1.0),
            ArgToken::Bool(true)
        ])]
    );
}

#[test]
fn tokens_from_values_handles_scalar_inputs() {
    let args = vec![
        Value::Num(2.0),
        Value::Int(IntValue::I32(3)),
        Value::Bool(true),
        Value::String("All".to_string().into()),
    ];
    assert_eq!(
        tokens_from_values(&args),
        vec![
            ArgToken::Number(2.0),
            ArgToken::Integer(IntValue::I32(3)),
            ArgToken::Bool(true),
            ArgToken::String("all".to_string()),
        ]
    );
}

#[test]
fn tokens_from_values_handles_vector_tensor() {
    let tensor = runmat_value::Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap();
    let args = vec![Value::Tensor(tensor)];
    assert_eq!(
        tokens_from_values(&args),
        vec![ArgToken::Vector(vec![
            ArgToken::Number(1.0),
            ArgToken::Number(2.0)
        ])]
    );
}

#[test]
fn tokens_from_values_reads_native_single_storage() {
    let tensor =
        Tensor::from_numeric_storage(NumericStorage::F32(vec![1.25, -2.5]), vec![1, 2]).unwrap();
    assert_eq!(
        tokens_from_values(&[Value::Tensor(tensor)]),
        vec![ArgToken::Vector(vec![
            ArgToken::Number(1.25),
            ArgToken::Number(-2.5),
        ])]
    );
}

#[test]
fn tokens_from_values_preserves_exact_integer_tensors() {
    let scalar = Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1]).unwrap();
    assert_eq!(
        tokens_from_values(&[Value::Tensor(scalar)]),
        vec![ArgToken::Integer(IntValue::U64(u64::MAX))]
    );

    let vector = Tensor::new_integer(
        IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX]),
        vec![1, 2],
    )
    .unwrap();
    assert_eq!(
        tokens_from_values(&[Value::Tensor(vector)]),
        vec![ArgToken::Vector(vec![
            ArgToken::Integer(IntValue::U64(9_007_199_254_740_993)),
            ArgToken::Integer(IntValue::U64(u64::MAX)),
        ])]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn tokens_from_values_preserves_low_rank_numeric_grammar() {
    let integer_scalar = Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), Vec::new())
        .expect("rank-zero integer");
    let integer_vector = Tensor::new_integer(
        IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX]),
        vec![2],
    )
    .expect("rank-one integers");
    let real_scalar = Tensor::new(vec![1.25], Vec::new()).expect("rank-zero real");
    let real_vector = Tensor::new(vec![1.25, -2.5], vec![2]).expect("rank-one reals");
    assert_eq!(
        tokens_from_values(&[
            Value::Tensor(integer_scalar),
            Value::Tensor(integer_vector),
            Value::Tensor(real_scalar),
            Value::Tensor(real_vector),
        ]),
        vec![
            ArgToken::Integer(IntValue::U64(u64::MAX)),
            ArgToken::Vector(vec![
                ArgToken::Integer(IntValue::U64(9_007_199_254_740_993)),
                ArgToken::Integer(IntValue::U64(u64::MAX)),
            ]),
            ArgToken::Number(1.25),
            ArgToken::Vector(vec![ArgToken::Number(1.25), ArgToken::Number(-2.5)]),
        ]
    );
}
