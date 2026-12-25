use super::*;
use runmat_value::{
    get_display_format, set_display_format, FormatMode, IntegerComplexStorage, NumericStorage,
    Tensor,
};

#[test]
fn syntax_admission_and_typed_execution_share_conversion_grammar() {
    for (format, value) in [
        ("%d", Value::Num(12.0)),
        ("%i", Value::Num(12.0)),
        ("%u", Value::Num(12.0)),
        ("%o", Value::Num(12.0)),
        ("%x", Value::Num(12.0)),
        ("%X", Value::Num(12.0)),
        ("%b", Value::Num(12.0)),
        ("%f", Value::Num(12.0)),
        ("%F", Value::Num(12.0)),
        ("%e", Value::Num(12.0)),
        ("%E", Value::Num(12.0)),
        ("%g", Value::Num(12.0)),
        ("%G", Value::Num(12.0)),
        ("%s", Value::from("value")),
        ("%c", Value::Num(65.0)),
    ] {
        validate_format_syntax(format).expect("admitted conversion");
        format_variadic(format, &[value]).expect("same conversion executes");
    }
    for invalid in ["%q", "%", "%10.2q"] {
        assert!(validate_format_syntax(invalid).is_err());
    }
    assert_eq!(
        format_variadic("%#x", &[Value::Num(255.0)]).unwrap(),
        "0xff"
    );
    assert_eq!(
        format_variadic("%#X", &[Value::Num(255.0)]).unwrap(),
        "0XFF"
    );
    assert_eq!(
        format_variadic("%.1e", &[Value::Num(12.0)]).unwrap(),
        "1.2e+01"
    );
    assert_eq!(
        format_variadic("%.1E", &[Value::Num(12.0)]).unwrap(),
        "1.2E+01"
    );
}

#[test]
fn floating_conversions_use_scientific_exponents_and_significant_digits() {
    for (spec, value, expected) in [
        ("%.1e", 8.8e8, "8.8e+08"),
        ("%e", 0.5, "5.000000e-01"),
        ("%E", 1234.5, "1.234500E+03"),
        ("%g", 20.0, "20"),
        ("%g", 1.0, "1"),
        ("%g", 0.0, "0"),
        ("%g", 1.0e6, "1e+06"),
        ("%.3g", 0.000123456, "0.000123"),
        ("%G", 1.0e-10, "1E-10"),
        ("%.6g", 999999.5, "1e+06"),
        ("%#g", 20.0, "20.0000"),
        ("%#.0e", 1.0, "1.e+00"),
        ("%#.0f", 1.0, "1."),
    ] {
        assert_eq!(
            format_variadic(spec, &[Value::Num(value)]).unwrap(),
            expected,
            "{spec}"
        );
    }
    assert_eq!(format_variadic("%g", &[Value::Num(-0.0)]).unwrap(), "-0");
}

#[test]
fn signed_decimal_does_not_truncate_or_clamp_incompatible_floating_values() {
    assert_eq!(
        format_variadic("%d", &[Value::Num(2.5)]).unwrap(),
        "2.500000e+00"
    );
    assert_eq!(format_variadic("%d", &[Value::Num(2.0)]).unwrap(), "2");
    assert_eq!(
        format_variadic("%d", &[Value::Num(1.0e300)]).unwrap(),
        "1.000000e+300"
    );
    assert_eq!(
        format_variadic("%d", &[Value::Num(i128::MIN as f64)]).unwrap(),
        i128::MIN.to_string()
    );
    assert!(format_variadic("%d", &[Value::Num(i128::MAX as f64)])
        .unwrap()
        .ends_with("e+38"));
    assert!(format_variadic("%d", &[Value::Num(f64::INFINITY)]).is_err());
    assert_eq!(
        format_variadic("%d", &[Value::Int(IntValue::I64(i64::MAX))]).unwrap(),
        i64::MAX.to_string()
    );
    assert_eq!(
        format_variadic("%+012.1d", &[Value::Num(2.5)]).unwrap(),
        "+00002.5e+00"
    );
}

#[test]
fn sole_string_query_uses_parsed_specifiers_not_text_scanning() {
    for format in ["%s", "[%10.2s]", "%% %hs"] {
        assert!(
            validate_format_syntax(format)
                .unwrap()
                .sole_string_conversion_without_star(),
            "{format}"
        );
    }
    for format in ["plain text", "%%", "%s %s", "%d%s", "%*s", "%.*s"] {
        assert!(
            !validate_format_syntax(format)
                .unwrap()
                .sole_string_conversion_without_star(),
            "{format}"
        );
    }
}

#[test]
fn format_variadic_supports_thousands_grouping_flag() {
    let out = format_variadic("%'d %'.2f", &[Value::Num(1234567.0), Value::Num(12345.5)])
        .expect("grouped formatting should succeed");
    assert_eq!(out, "1,234,567 12,345.50");
}

#[test]
fn format_variadic_consumes_i_flag_without_error() {
    let out = format_variadic("%Id", &[Value::Int(IntValue::I32(42))])
        .expect("I flag should be accepted as compatibility no-op");
    assert_eq!(out, "42");
}

#[test]
fn percent_s_numeric_and_complex_ignore_display_format() {
    let previous = get_display_format();
    set_display_format(FormatMode::Hex);
    let result = format_variadic(
        "%s %s",
        &[Value::Num(std::f64::consts::PI), Value::Complex(1.5, -2.0)],
    );
    set_display_format(previous);

    let out = result.expect("%s formatting should succeed");
    assert_eq!(out, "3.141592653589793 1.5-2i");
}

#[test]
fn typed_integer_tensors_keep_exact_values_through_formatting() {
    let tensor = runmat_value::Tensor::new_integer(
        IntegerStorage::U64(vec![u64::MAX, 1_u64 << 63]),
        vec![1, 2],
    )
    .expect("integer tensor");
    let flattened =
        futures::executor::block_on(flatten_arguments(&[Value::Tensor(tensor)], "sprintf"))
            .expect("flattened arguments");

    assert_eq!(
        format_variadic(
            "%u %x %s",
            &[
                flattened[0].clone(),
                flattened[0].clone(),
                flattened[1].clone()
            ]
        )
        .expect("formatted integer values"),
        format!("{} ffffffffffffffff {}", u64::MAX, 1_u64 << 63)
    );
}

#[test]
fn native_single_tensors_flatten_from_authoritative_storage() {
    let tensor = Tensor::from_numeric_storage(NumericStorage::F32(vec![1.25, -2.5]), vec![1, 2])
        .expect("single tensor");
    let flattened =
        futures::executor::block_on(flatten_arguments(&[Value::Tensor(tensor)], "sprintf"))
            .expect("flattened arguments");
    assert_eq!(flattened, vec![Value::Num(1.25), Value::Num(-2.5)]);
}

#[test]
fn typed_complex_integer_tensors_keep_exact_values_through_string_formatting() {
    let storage = IntegerComplexStorage::new(
        IntegerStorage::U64(vec![u64::MAX, 1_u64 << 63]),
        IntegerStorage::U64(vec![7, 0]),
    )
    .expect("matching complex integer storage");
    let tensor = runmat_value::ComplexTensor::new_integer(storage, vec![1, 2])
        .expect("complex integer tensor");
    let flattened = futures::executor::block_on(flatten_arguments(
        &[Value::ComplexTensor(tensor)],
        "sprintf",
    ))
    .expect("flattened arguments");

    assert_eq!(
        format_variadic("%s %s", &flattened).expect("formatted complex integer values"),
        format!("{}+7i {}", u64::MAX, 1_u64 << 63)
    );
}
