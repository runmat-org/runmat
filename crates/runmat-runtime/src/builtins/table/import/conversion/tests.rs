use super::*;
use runmat_value::IntegerStorage;

#[test]
fn text_import_preserves_typed_missing_without_reserving_display_literals() {
    let source = vec![
        ImportCell::Missing,
        ImportCell::Text("<missing>".into()),
        ImportCell::Text("<Missing>".into()),
        ImportCell::Empty,
    ];
    let Value::StringArray(output) =
        import_text_column(source, &ReadTableOptions::default(), TextImportType::String).unwrap()
    else {
        panic!("string column")
    };
    assert_eq!(
        output.data(),
        &[
            runmat_value::StringElement::Missing,
            "<missing>".into(),
            "<Missing>".into(),
            runmat_value::StringElement::Missing
        ]
    );
    assert_eq!(
        import_cell_value(ImportCell::Missing, &ReadTableOptions::default()),
        Value::String(runmat_value::StringElement::Missing)
    );
}

#[test]
fn import_numeric_column_materializes_unsigned_typed_integer_storage() {
    let values = vec![
        ImportCell::Number(-5.0),
        ImportCell::Text("42.4".into()),
        ImportCell::Text("999".into()),
        ImportCell::Empty,
    ];
    let out = import_numeric_column(values, &ReadTableOptions::default(), NumericDType::U8)
        .expect("uint8 import");
    let Value::Tensor(tensor) = out else {
        panic!("expected tensor, got {out:?}");
    };
    assert_eq!(tensor.shape(), &[4, 1]);
    assert_eq!(tensor.numeric_dtype(), NumericDType::U8);
    assert_eq!(
        tensor.integer_storage(),
        Some(&IntegerStorage::U8(vec![0, 42, u8::MAX, 0]))
    );
}

#[test]
fn import_numeric_column_materializes_signed_typed_integer_storage() {
    let values = vec![
        ImportCell::Text("-40000".into()),
        ImportCell::Number(-7.6),
        ImportCell::Logical(true),
        ImportCell::Number(40000.0),
    ];
    let out = import_numeric_column(values, &ReadTableOptions::default(), NumericDType::I16)
        .expect("int16 import");
    let Value::Tensor(tensor) = out else {
        panic!("expected tensor, got {out:?}");
    };
    assert_eq!(tensor.shape(), &[4, 1]);
    assert_eq!(tensor.numeric_dtype(), NumericDType::I16);
    assert_eq!(
        tensor.integer_storage(),
        Some(&IntegerStorage::I16(vec![i16::MIN, -8, 1, i16::MAX]))
    );
}

#[test]
fn import_numeric_column_parses_every_integer_text_class_without_f64_rounding() {
    let cases = [
        (NumericDType::I8, "-128", IntegerStorage::I8(vec![i8::MIN])),
        (
            NumericDType::I16,
            "-32768",
            IntegerStorage::I16(vec![i16::MIN]),
        ),
        (
            NumericDType::I32,
            "-2147483648",
            IntegerStorage::I32(vec![i32::MIN]),
        ),
        (
            NumericDType::I64,
            "-9223372036854775808",
            IntegerStorage::I64(vec![i64::MIN]),
        ),
        (NumericDType::U8, "255", IntegerStorage::U8(vec![u8::MAX])),
        (
            NumericDType::U16,
            "65535",
            IntegerStorage::U16(vec![u16::MAX]),
        ),
        (
            NumericDType::U32,
            "4294967295",
            IntegerStorage::U32(vec![u32::MAX]),
        ),
        (
            NumericDType::U64,
            "18446744073709551615",
            IntegerStorage::U64(vec![u64::MAX]),
        ),
    ];

    for (dtype, text, expected) in cases {
        let out = import_numeric_column(
            vec![ImportCell::Text(text.to_string())],
            &ReadTableOptions::default(),
            dtype,
        )
        .expect("integer import");
        let Value::Tensor(tensor) = out else {
            panic!("expected tensor");
        };
        assert_eq!(tensor.integer_storage(), Some(&expected), "{dtype:?}");
    }
}
