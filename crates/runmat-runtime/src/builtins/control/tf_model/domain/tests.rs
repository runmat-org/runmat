use super::*;

#[test]
fn sample_domain_is_derived_once_from_validated_variable_and_ts() {
    assert_eq!(
        TfSampleDomain::parse(0.0, TfVariable::S, "tf").unwrap(),
        TfSampleDomain::Continuous
    );
    assert_eq!(
        TfSampleDomain::parse(0.25, TfVariable::Z, "tf")
            .unwrap()
            .period()
            .unwrap()
            .value(),
        0.25
    );
    assert_eq!(
        TfSampleDomain::parse(-1.0, TfVariable::ZInverse, "tf").unwrap(),
        TfSampleDomain::DiscreteUnspecified
    );
    assert!(TfSampleDomain::parse(-1.0, TfVariable::S, "tf").is_err());
    assert!(TfSampleDomain::parse(0.0, TfVariable::Q, "tf").is_err());
}
