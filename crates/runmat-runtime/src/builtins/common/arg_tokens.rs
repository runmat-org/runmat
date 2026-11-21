use runmat_builtins::{LiteralValue, ResolveContext};
use runmat_types::NumericClass;
use runmat_value::{IntValue, Value};

use crate::builtins::common::tensor;

/// Compare a scalar option keyword without allocating a decoded text buffer.
pub(crate) fn scalar_keyword_eq(
    value: &Value,
    expected: &str,
    builtin: &'static str,
) -> crate::BuiltinResult<bool> {
    scalar_keyword_eq_impl(value, expected, builtin, true)
}

/// Compare a case-sensitive scalar option without allocating a text owner.
pub(crate) fn scalar_keyword_eq_exact(
    value: &Value,
    expected: &str,
    builtin: &'static str,
) -> crate::BuiltinResult<bool> {
    scalar_keyword_eq_impl(value, expected, builtin, false)
}

fn scalar_keyword_eq_impl(
    value: &Value,
    expected: &str,
    builtin: &'static str,
    fold_ascii_case: bool,
) -> crate::BuiltinResult<bool> {
    let text = match value {
        Value::String(text) => text.as_str(),
        Value::StringArray(array) if array.data().len() == 1 => array.data()[0].as_str(),
        Value::CharArray(array)
            if array.rows == 1 && array.shape().iter().skip(2).all(|&extent| extent == 1) =>
        {
            array.validate_layout().map_err(|message| {
                crate::runtime_error::semantic_error("InvalidArgument", message)
            })?;
            let fold = |unit: u16| {
                if fold_ascii_case && unit <= 127 {
                    (unit as u8).to_ascii_lowercase() as u16
                } else {
                    unit
                }
            };
            return Ok(array
                .data()
                .iter()
                .map(|unit| fold(unit.raw()))
                .eq(expected.encode_utf16().map(fold)));
        }
        _ => None,
    };
    text.map(|text| {
        if fold_ascii_case { text.eq_ignore_ascii_case(expected) } else { text == expected }
    }).ok_or_else(|| crate::runtime_error::semantic_error("InvalidArgument", format!("{builtin}: option keywords must be nonmissing text scalars or character row vectors")))
}

/// Runtime-only scalar keyword admission for array creators. Static literal
/// inference below remains speculative and cannot issue a runtime failure.
pub(crate) fn scalar_keyword_of(
    value: &Value,
    builtin: &'static str,
) -> crate::BuiltinResult<Option<String>> {
    match value {
        Value::String(text) => Ok(text.as_str().map(str::to_ascii_lowercase)),
        Value::StringArray(array) if array.data().len() == 1 => {
            Ok(array.data()[0].as_str().map(str::to_ascii_lowercase))
        }
        Value::CharArray(array) if array.rows == 1 => array
            .try_row_string()
            .map(|text| text.map(|text| text.to_ascii_lowercase()))
            .map_err(|source| {
                crate::runtime_error::semantic_error_with_source(
                    "InvalidArgument",
                    format!("{builtin} keyword contains malformed UTF-16"),
                    source,
                )
            }),
        _ => Ok(None),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ArgToken {
    Number(f64),
    Integer(IntValue),
    Bool(bool),
    String(String),
    Vector(Vec<ArgToken>),
    Unknown,
}

pub fn tokens_from_values<'a>(args: impl IntoIterator<Item = &'a Value>) -> Vec<ArgToken> {
    args.into_iter().map(token_from_value).collect()
}

pub fn tokens_from_context(ctx: &ResolveContext) -> Vec<ArgToken> {
    ctx.literal_args.iter().map(token_from_literal).collect()
}

fn token_from_literal(value: &LiteralValue) -> ArgToken {
    match value {
        LiteralValue::Number(num) => ArgToken::Number(*num),
        LiteralValue::Real { text, .. } => text
            .parse()
            .map(ArgToken::Number)
            .unwrap_or(ArgToken::Unknown),
        LiteralValue::Integer { text, class } => integer_literal(text, *class)
            .map(ArgToken::Integer)
            .unwrap_or(ArgToken::Unknown),
        LiteralValue::Bool(value) => ArgToken::Bool(*value),
        LiteralValue::Character(text)
        | LiteralValue::String(text)
        | LiteralValue::Keyword(text) => ArgToken::String(text.to_ascii_lowercase()),
        LiteralValue::Vector(values) => {
            ArgToken::Vector(values.iter().map(token_from_literal).collect())
        }
        LiteralValue::Matrix(rows) => ArgToken::Vector(
            rows.iter()
                .map(|row| ArgToken::Vector(row.iter().map(token_from_literal).collect()))
                .collect(),
        ),
        LiteralValue::Complex { .. }
        | LiteralValue::Symbolic(_)
        | LiteralValue::Empty
        | LiteralValue::Unknown => ArgToken::Unknown,
    }
}

fn integer_literal(text: &str, class: NumericClass) -> Option<IntValue> {
    Some(match class {
        NumericClass::Int8 => IntValue::I8(text.parse().ok()?),
        NumericClass::Int16 => IntValue::I16(text.parse().ok()?),
        NumericClass::Int32 => IntValue::I32(text.parse().ok()?),
        NumericClass::Int64 => IntValue::I64(text.parse().ok()?),
        NumericClass::UInt8 => IntValue::U8(text.parse().ok()?),
        NumericClass::UInt16 => IntValue::U16(text.parse().ok()?),
        NumericClass::UInt32 => IntValue::U32(text.parse().ok()?),
        NumericClass::UInt64 => IntValue::U64(text.parse().ok()?),
        NumericClass::Double | NumericClass::Single => return None,
    })
}

fn token_from_value(value: &Value) -> ArgToken {
    match value {
        Value::Num(num) => ArgToken::Number(*num),
        Value::Int(value) => ArgToken::Integer(value.clone()),
        Value::Bool(value) => ArgToken::Bool(*value),
        Value::String(text) => text
            .as_str()
            .map(|text| ArgToken::String(text.to_ascii_lowercase()))
            .unwrap_or(ArgToken::Unknown),
        Value::StringArray(arr) if arr.data().len() == 1 => arr.data()[0]
            .as_str()
            .map(|text| ArgToken::String(text.to_ascii_lowercase()))
            .unwrap_or(ArgToken::Unknown),
        Value::CharArray(arr) if arr.rows == 1 => arr
            .try_row_string()
            .ok()
            .flatten()
            .map(|text| ArgToken::String(text.to_ascii_lowercase()))
            .unwrap_or(ArgToken::Unknown),
        Value::Tensor(tensor) => {
            if let Some(storage) = tensor.integer_storage() {
                return token_from_integer_storage(storage, tensor.shape());
            }
            let values = tensor::tensor_values_f64_cow(tensor);
            token_from_tensor(values.as_ref(), tensor.shape())
        }
        Value::LogicalArray(arr) => token_from_logical(&arr.data, &arr.shape),
        _ => ArgToken::Unknown,
    }
}

fn token_from_integer_storage(storage: &runmat_value::IntegerStorage, shape: &[usize]) -> ArgToken {
    if storage.len() == 1 {
        return ArgToken::Integer(storage.value_at(0).expect("one-element integer storage"));
    }
    if is_vector_shape(shape) {
        return ArgToken::Vector(
            storage
                .exact_values()
                .into_iter()
                .map(ArgToken::Integer)
                .collect(),
        );
    }
    ArgToken::Unknown
}

fn token_from_tensor(data: &[f64], shape: &[usize]) -> ArgToken {
    if data.len() == 1 {
        return ArgToken::Number(data[0]);
    }
    if is_vector_shape(shape) {
        return ArgToken::Vector(data.iter().copied().map(ArgToken::Number).collect());
    }
    ArgToken::Unknown
}

fn token_from_logical(data: &[u8], shape: &[usize]) -> ArgToken {
    if data.len() == 1 {
        return ArgToken::Bool(data[0] != 0);
    }
    if is_vector_shape(shape) {
        return ArgToken::Vector(data.iter().map(|b| ArgToken::Bool(*b != 0)).collect());
    }
    ArgToken::Unknown
}

fn is_vector_shape(shape: &[usize]) -> bool {
    if shape.is_empty() {
        return false;
    }
    if shape.len() == 1 {
        return true;
    }
    if shape.len() == 2 {
        return shape[0] == 1 || shape[1] == 1;
    }
    false
}

#[cfg(test)]
mod tests {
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
            Tensor::from_numeric_storage(NumericStorage::F32(vec![1.25, -2.5]), vec![1, 2])
                .unwrap();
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
}
