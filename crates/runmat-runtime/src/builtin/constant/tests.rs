use super::*;

#[test]
fn lookup_uses_exact_registered_names() {
    assert!(
        matches!(builtin_constant_value("pi"), Some(Value::Num(value))
            if value.to_bits() == std::f64::consts::PI.to_bits())
    );
    assert!(
        matches!(builtin_constant_value("NaN"), Some(Value::Num(value))
            if value.is_nan())
    );
    assert!(builtin_constant_value("PI").is_none());
    assert!(builtin_constant_value("definitely_missing_constant").is_none());
}
