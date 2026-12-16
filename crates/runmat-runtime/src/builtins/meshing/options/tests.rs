use super::*;

#[test]
fn generation_controls_preserve_wide_integers() {
    let settings = parse_settings(&[
        Value::String("MaximumElements".to_string().into()),
        Value::Int(runmat_value::IntValue::U64(u64::MAX)),
        Value::String("Seed".to_string().into()),
        Value::Int(runmat_value::IntValue::U64(42)),
    ])
    .expect("valid generation controls");
    assert_eq!(settings.limits.maximum_elements, u64::MAX);
    assert_eq!(settings.deterministic_seed, 42);
}

#[test]
fn generation_controls_reject_negative_integers() {
    let error = parse_settings(&[
        Value::String("Seed".to_string().into()),
        Value::Int(runmat_value::IntValue::I64(-1)),
    ])
    .expect_err("negative seed");
    assert_eq!(error.identifier(), Some("RunMat:meshing:InvalidInput"));
}

#[test]
fn generation_controls_reject_double_above_the_u64_domain() {
    let error = parse_settings(&[
        Value::String("MaximumElements".to_string().into()),
        Value::Num(u64::MAX as f64),
    ])
    .expect_err("2^64 is outside the u64 domain");
    assert_eq!(error.identifier(), Some("RunMat:meshing:InvalidInput"));
}
