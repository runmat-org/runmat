use super::*;
use runmat_value::NumericScalar::*;

#[test]
fn class_precision_rounding_carry_and_nonfinite_text_are_bounded() {
    for (value, expected) in [
        (F64(1.693061224489796), "1.6930612244898"),
        (F32(1.2345679), "1.234568"),
        (F64(1e-20), "1e-20"),
        (F32(1e-8), "1e-08"),
        (F64(1e20), "1e+20"),
        (F64(9.999999999999996e14), "1e+15"),
        (F64(0.00009999999999999996), "0.0001"),
        (F32(9.999999e6), "9999999"),
        (F64(-0.0), "-0"),
        (F32(-0.0), "-0"),
        (F64(f64::NAN), "NaN"),
        (F64(f64::INFINITY), "Inf"),
        (F32(f32::NEG_INFINITY), "-Inf"),
        (I64(i64::MIN), "-9223372036854775808"),
        (U64(u64::MAX), "18446744073709551615"),
    ] {
        assert_eq!(format_delimited_numeric(value), expected, "{value:?}");
    }
}
