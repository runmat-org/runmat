use super::{cholesky_stage_scales, complex_scale_root, ManagedSparseScalar};
use runmat_value::ComplexElement;

#[test]
fn complex_product_keeps_finite_cross_term_cancellation() {
    let first = ComplexElement(1.0e308_f64, 5.0e307)
        .scaled_complex((1.8, 0.4))
        .expect("finite coefficient");
    assert!((first.0 / 1.6e308 - 1.0).abs() < 1.0e-15);
    assert!((first.1 / 1.3e308 - 1.0).abs() < 1.0e-15);
    let second = ComplexElement(5.0e307_f64, 1.0e308)
        .scaled_complex((0.4, 1.8))
        .expect("finite coefficient");
    assert!((second.0 / -1.6e308 - 1.0).abs() < 1.0e-15);
    assert!((second.1 / 1.3e308 - 1.0).abs() < 1.0e-15);
}

#[test]
fn native_single_coefficient_multiplies_before_narrowing() {
    let coefficient = (1.0e30_f32)
        .scaled_complex((1.0e-40, 0.0))
        .expect("physical single coefficient");
    assert!((f64::from(coefficient) / 1.0e-10 - 1.0).abs() < 1.0e-6);
    assert_eq!((1.0e-30_f32).scaled_complex((1.0e-30, 0.0)), Some(0.0));
    assert_eq!((1.0e-308_f64).scaled_complex((1.0e-308, 0.0)), Some(0.0));
}

#[test]
fn cholesky_root_splits_extreme_and_complex_scales_without_modulus_overflow() {
    for scale in [
        (1.0e308, 0.0),
        (1.0e-309, 0.0),
        (1.0, 1.0),
        (-1.0, 0.0),
        (1.0e308, 1.0e308),
    ] {
        let root = complex_scale_root(scale).expect("finite nonzero root");
        let square = ComplexElement(root.0, root.1)
            .scaled_complex(root)
            .expect("finite root square");
        let real_error = (square.0 - scale.0).abs() / scale.0.abs().max(1.0e-309);
        let imag_error = (square.1 - scale.1).abs() / scale.1.abs().max(1.0e-309);
        assert!(real_error < 1.0e-14, "{scale:?}: {root:?}: {square:?}");
        assert!(imag_error < 1.0e-14, "{scale:?}: {root:?}: {square:?}");
    }
    assert!(complex_scale_root((0.0, 0.0)).is_none());
    assert!(complex_scale_root((f64::INFINITY, 0.0)).is_none());
    assert_eq!(
        cholesky_stage_scales((-1.0e308, 1.0e-300), false),
        Some(((-1.0e308, 1.0e-300), (1.0, 0.0)))
    );
    assert_eq!(
        cholesky_stage_scales((-1.0, 0.0), true),
        Some(((1.0, 0.0), (-1.0, 0.0)))
    );
}
