use super::*;
use futures::executor::block_on;

#[test]
fn generator_policies_are_typed_portable_and_validate_bounds() {
    let domain = block_on(study_parameter_domain("load_scale".into())).unwrap();
    assert_eq!(
        domain_from_value("test", &domain).unwrap(),
        GeneratorDomain::StudyParameter {
            parameter_id: "load_scale".into(),
            quantity: None,
        }
    );
    let sampling = block_on(uniform_sampling(
        Value::Num(0.0),
        Value::Num(1.0),
        Value::Int(IntValue::U64(5)),
    ))
    .unwrap();
    assert_eq!(
        sampling_from_value("test", &sampling).unwrap(),
        SignalSamplingPolicy::Uniform {
            start: 0.0,
            end: 1.0,
            sample_count: 5
        }
    );
    for value in [domain, sampling] {
        let encoded = crate::execution::value_codec::encode_inline_value(&value).unwrap();
        assert_eq!(
            crate::execution::value_codec::decode_inline_value(&encoded).unwrap(),
            value
        );
    }
    assert!(block_on(uniform_sampling(
        Value::Num(1.0),
        Value::Num(0.0),
        Value::Int(IntValue::U64(1)),
    ))
    .is_err());
}
