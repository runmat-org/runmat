use super::*;

#[test]
fn scalar_minimum_exponent_requires_one_coefficient() {
    assert_eq!(coefficient_count(1, i64::MIN.unsigned_abs()).unwrap(), 1);
}

#[test]
fn nonconstant_power_rejects_unrepresentable_coefficient_layout() {
    let error = coefficient_count(2, i64::MIN.unsigned_abs()).unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:tf:CoefficientCapacity"));
    let max_count = (isize::MAX as usize) / std::mem::size_of::<Complex64>();
    assert_eq!(
        coefficient_count(2, (max_count - 1) as u64).unwrap(),
        max_count
    );
    assert_eq!(
        coefficient_count(2, max_count as u64)
            .unwrap_err()
            .identifier(),
        Some("RunMat:tf:CoefficientCapacity")
    );
}

#[test]
fn valid_small_degree_power_is_admitted_without_allocation() {
    assert_eq!(coefficient_count(3, 4).unwrap(), 9);
}
