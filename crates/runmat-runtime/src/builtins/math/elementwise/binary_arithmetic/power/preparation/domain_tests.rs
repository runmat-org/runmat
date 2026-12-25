use super::*;
use runmat_value::Tensor;

#[test]
fn evidence_belongs_to_each_exact_pair_and_broadcast_layout() {
    let left = Value::Tensor(Tensor::new(vec![-4.0, 4.0], vec![1, 2]).unwrap());
    for (shape, expected) in [
        (vec![1, 2], PowerResultDomain::Real),
        (vec![2, 1], PowerResultDomain::Complex),
    ] {
        let right = Value::Tensor(Tensor::new(vec![2.0, 0.5], shape).unwrap());
        assert_eq!(
            classify(&[left.clone(), right]).unwrap(),
            NumericalDomainEvidence::RealPower(expected)
        );
    }
    let tiny = Value::Tensor(Tensor::from_f32(vec![-1e-30], vec![1, 1]).unwrap());
    let fraction = Value::Tensor(Tensor::new(vec![0.5], vec![1, 1]).unwrap());
    assert_eq!(
        classify(&[tiny, fraction]).unwrap(),
        NumericalDomainEvidence::RealPower(PowerResultDomain::Complex)
    );
}
