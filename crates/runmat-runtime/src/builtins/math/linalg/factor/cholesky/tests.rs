use super::*;

#[test]
fn empty_never_reads_input() {
    let factor = factor_upper(0, |_, _| panic!("empty matrix read")).unwrap();
    assert_eq!(factor.info, 0);
    assert!(factor.upper.is_empty());
}

#[test]
fn real_positive_definite_factor() {
    let data = [4.0, 2.0, 2.0, 5.0];
    let factor = factor_upper(2, |r, c| Complex64::new(data[r * 2 + c], 0.0)).unwrap();
    assert_eq!(factor.info, 0);
    assert_eq!(
        factor.upper,
        vec![
            Complex64::new(2.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(2.0, 0.0),
        ]
    );
}

#[test]
fn complex_hermitian_factor() {
    let data = [
        Complex64::new(4.0, 0.0),
        Complex64::new(0.0, 2.0),
        Complex64::new(0.0, -2.0),
        Complex64::new(5.0, 0.0),
    ];
    let factor = factor_upper(2, |r, c| data[r * 2 + c]).unwrap();
    assert_eq!(factor.info, 0);
    assert_eq!(factor.upper[1], Complex64::new(0.0, 1.0));
    assert_eq!(factor.upper[3], Complex64::new(2.0, 0.0));
}

#[test]
fn failed_minor_keeps_existing_partial_factor() {
    let data = [4.0, 2.0, 2.0, 0.0];
    let factor = factor_upper(2, |r, c| Complex64::new(data[r * 2 + c], 0.0)).unwrap();
    assert_eq!(factor.info, 2);
    assert_eq!(factor.upper[0], Complex64::new(2.0, 0.0));
    assert_eq!(factor.upper[3], Complex64::new(0.0, 0.0));
}

#[test]
fn nonfinite_and_nonhermitian_inputs_fail() {
    for data in [[1.0, 0.0, 1.0, 1.0], [1.0, f64::NAN, f64::NAN, 1.0]] {
        assert_ne!(
            factor_upper(2, |r, c| Complex64::new(data[r * 2 + c], 0.0))
                .unwrap()
                .info,
            0
        );
    }
}

#[test]
fn overflow_is_rejected_before_access() {
    assert!(matches!(
        factor_upper(usize::MAX, |_, _| panic!("overflow input read")),
        Err(CholeskyError::SizeOverflow)
    ));
}

#[test]
fn positive_diagonal_matrices_are_scale_independent() {
    for scale in [1.0e-26, 1.0, 1.0e26] {
        let factor = factor_upper(2, |r, c| {
            Complex64::new(if r == c { scale } else { 0.0 }, 0.0)
        })
        .unwrap();
        assert_eq!(factor.info, 0);
        assert_eq!(factor.upper[0].re, scale.sqrt());
        assert_eq!(factor.upper[3].re, scale.sqrt());
    }
}
