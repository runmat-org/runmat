use super::*;
use runmat_accelerate_api::{NumericalDomainEvidence as Evidence, PowerResultDomain};
use runmat_types::{RealUnaryClassification, RealUnaryPredicate};
#[test]
fn promoting_host_confirmation_requires_its_actual_operation_evidence() {
    let unary = BuiltinPreparationOperation::RealUnary(RealUnaryPredicate::Nonnegative);
    assert!(!numerical_evidence_belongs(unary, Evidence::Unknown));
    assert!(!numerical_evidence_belongs(
        BuiltinPreparationOperation::RealPower,
        Evidence::Unknown
    ));
    for classification in [
        RealUnaryClassification::Inside,
        RealUnaryClassification::Outside,
        RealUnaryClassification::Indeterminate,
    ] {
        assert!(numerical_evidence_belongs(
            unary,
            Evidence::RealUnary {
                predicate: RealUnaryPredicate::Nonnegative,
                classification
            }
        ));
        assert!(!numerical_evidence_belongs(
            unary,
            Evidence::RealUnary {
                predicate: RealUnaryPredicate::AtLeastOne,
                classification
            }
        ));
    }
    for domain in [PowerResultDomain::Real, PowerResultDomain::Complex] {
        assert!(numerical_evidence_belongs(
            BuiltinPreparationOperation::RealPower,
            Evidence::RealPower(domain)
        ));
        assert!(!numerical_evidence_belongs(
            unary,
            Evidence::RealPower(domain)
        ));
    }
}
