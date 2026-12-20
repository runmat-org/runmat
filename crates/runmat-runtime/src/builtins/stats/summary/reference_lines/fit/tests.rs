use super::*;

#[test]
fn large_finite_observations_do_not_overflow_sums() {
    let (slope, intercept) = least_squares_coefficients(
        &[1.0e150, 2.0e150, 3.0e150],
        &[2.0e150, 4.0e150, 6.0e150],
        ReferenceLineOwner::Lsline,
    )
    .unwrap()
    .unwrap();
    assert!((slope - 2.0).abs() < 1.0e-12);
    assert!(intercept.abs() < 1.0e136);
}

#[test]
fn tiny_nonconstant_x_is_not_treated_as_constant() {
    let (slope, intercept) = least_squares_coefficients(
        &[1.0e-100, 2.0e-100, 3.0e-100],
        &[1.0, 2.0, 3.0],
        ReferenceLineOwner::Lsline,
    )
    .unwrap()
    .unwrap();
    assert!((slope / 1.0e100 - 1.0).abs() < 1.0e-12);
    assert!(intercept.abs() < 1.0e-12);
}

#[test]
fn finite_slope_survives_overflowing_intermediate_product() {
    let (slope, intercept) = least_squares_coefficients(
        &[4.0e307, 5.0e307, 6.0e307],
        &[0.0, 3.0e307, 6.0e307],
        ReferenceLineOwner::Lsline,
    )
    .unwrap()
    .unwrap();
    assert!((slope - 3.0).abs() < 1.0e-12);
    assert!((intercept / -1.2e308 - 1.0).abs() < 1.0e-12);
}

#[test]
fn adjacent_large_finite_x_values_retain_their_spacing() {
    let base = 1.0e308_f64;
    let next = f64::from_bits(base.to_bits() + 1);
    let spacing = next - base;
    let x = [
        base,
        next,
        f64::from_bits(base.to_bits() + 2),
        f64::from_bits(base.to_bits() + 3),
    ];
    let (slope, intercept) =
        least_squares_coefficients(&x, &[0.0, 1.0, 2.0, 3.0], ReferenceLineOwner::Lsline)
            .unwrap()
            .unwrap();
    assert!((slope * spacing - 1.0).abs() < 1.0e-12);
    assert!(intercept.is_finite());
}

#[test]
fn opposite_signed_extrema_use_finite_absolute_scale_fallback() {
    let (slope, intercept) = least_squares_coefficients(
        &[-f64::MAX, f64::MAX],
        &[f64::MAX, -f64::MAX],
        ReferenceLineOwner::Lsline,
    )
    .unwrap()
    .unwrap();
    assert!((slope + 1.0).abs() < 1.0e-12);
    assert!(intercept.abs() < 1.0e292);
}

#[test]
fn mismatched_plot_coordinates_are_not_silently_truncated() {
    let error = least_squares_coefficients(&[1.0, 2.0], &[1.0], ReferenceLineOwner::Lsline)
        .expect_err("partial XY sources are invalid");
    assert!(error.message().contains("different lengths"));
}
