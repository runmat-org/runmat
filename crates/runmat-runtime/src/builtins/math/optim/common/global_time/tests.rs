use super::*;
const POLICY: Policy = Policy {
    identity: BuiltinCatalogIdentity {
        name: "particleswarm",
    },
    error: &runmat_builtins::PARTICLESWARM_ERROR_INVALID_ARGUMENT,
};
#[test]
fn unit_preserving_limits_and_fractions() {
    let huge = TimeLimit::Days(f64::MAX).validate(POLICY).unwrap();
    assert!(matches!(huge, TimeLimit::Days(v) if v == f64::MAX));
    assert!(!huge.reached(Duration::MAX));
    assert!(huge.fraction(Duration::MAX).unwrap() > 0.0);
    assert_eq!(
        TimeLimit::Days(2.0).fraction(Duration::from_secs(86400)),
        Some(0.5)
    );
    assert_eq!(
        TimeLimit::Seconds(2.0).fraction(Duration::from_secs(1)),
        Some(0.5)
    );
    for limit in [TimeLimit::Days(-0.0), TimeLimit::Seconds(0.0)] {
        assert!(limit.reached(Duration::ZERO));
        assert_eq!(limit.fraction(Duration::ZERO), Some(1.0));
    }
    assert!(matches!(
        TimeLimit::Seconds(f64::INFINITY).validate(POLICY).unwrap(),
        TimeLimit::Unbounded
    ));
    assert_eq!(TimeLimit::Unbounded.fraction(Duration::MAX), None);
    assert!(TimeLimit::Seconds(f64::NAN).validate(POLICY).is_err());
    assert!(TimeLimit::Days(-1.0).validate(POLICY).is_err());
    assert!(parse(POLICY, &Value::Num(3.0))
        .unwrap()
        .reached(Duration::from_secs(3)));
}
