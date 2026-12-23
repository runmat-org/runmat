use super::*;
use runmat_value::{IntegerStorage, Tensor};

#[test]
fn mode_text_rejects_character_pages_and_rows_without_changing_empty_policy() {
    for shape in [vec![2, 2], vec![1, 2, 2], vec![1, 1, 4]] {
        let chars = runmat_value::CharArray::from_unicode_scalars_with_shape(
            "flat".chars().collect(),
            shape,
        )
        .unwrap();
        assert_eq!(as_lower_str(&Value::CharArray(chars)).unwrap(), None);
    }
    for shape in [vec![1, 4], vec![1, 4, 1, 1]] {
        let chars = runmat_value::CharArray::from_unicode_scalars_with_shape(
            "FLAT".chars().collect(),
            shape,
        )
        .unwrap();
        assert_eq!(
            as_lower_str(&Value::CharArray(chars)).unwrap(),
            Some("flat".into())
        );
    }
    let empty =
        runmat_value::CharArray::from_unicode_scalars_with_shape(vec![], vec![0, 0]).unwrap();
    assert_eq!(
        as_lower_str(&Value::CharArray(empty)).unwrap(),
        Some(String::new())
    );
}

#[test]
fn scalar_and_hold_parsers_read_typed_integer_storage() {
    let scalar_tensor =
        Tensor::new_integer(IntegerStorage::U64(vec![4]), vec![1, 1]).expect("scalar");
    let scalar = Value::Tensor(scalar_tensor);
    let hold_tensor = Tensor::new_integer(IntegerStorage::U8(vec![1]), vec![1, 1]).expect("hold");
    let hold = Value::Tensor(hold_tensor);

    assert_eq!(scalar_from_value(&scalar, "subplot").expect("scalar"), 4);
    assert!(matches!(
        parse_hold_mode(&hold).expect("hold"),
        crate::builtins::plotting::state::HoldMode::On
    ));
}

#[test]
fn hold_parser_rejects_numeric_values_outside_documented_state_domain() {
    for value in [Value::Num(-1.0), Value::Num(2.0), Value::Num(f64::NAN)] {
        assert!(parse_hold_mode(&value).is_err());
    }
    let typed = Value::Int(IntValue::U64(u64::MAX));
    assert!(parse_hold_mode(&typed).is_err());
}

#[test]
fn scalar_parser_rejects_float_boundary_before_cast() {
    let boundary = if usize::BITS == 64 {
        usize::MAX as f64
    } else {
        (usize::MAX as f64) + 1.0
    };

    assert!(scalar_from_value(&Value::Num(boundary), "subplot").is_err());
    assert!(scalar_from_value(&Value::Num(1.5), "subplot").is_err());
}
