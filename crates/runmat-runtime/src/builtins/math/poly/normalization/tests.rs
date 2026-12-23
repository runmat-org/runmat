use super::*;

#[test]
fn extreme_finite_samples_have_finite_analytic_center_scale_and_coordinates() {
    let maximum = f64::MAX;
    let values = [maximum, -maximum, -maximum, -maximum, -maximum];
    let mean = sample_mean(&values).expect("finite mean");
    assert!((mean / maximum + 0.6).abs() < 1.0e-14);
    let scale = sample_scale(&values, mean).expect("finite sample scale");
    assert!((scale / maximum - 0.8_f64.sqrt()).abs() < 1.0e-14);
    assert!((standardize(maximum, mean, scale).unwrap() - 1.6 / 0.8_f64.sqrt()).abs() < 1.0e-14);
    assert!((standardize(-maximum, mean, scale).unwrap() + 0.4 / 0.8_f64.sqrt()).abs() < 1.0e-14);
}

#[test]
fn small_and_constant_samples_do_not_use_absolute_zero_cutoffs() {
    let small = [1.0e-14, 2.0e-14, 3.0e-14];
    let mean = sample_mean(&small).unwrap();
    assert!((sample_scale(&small, mean).unwrap() - 1.0e-14).abs() < 1.0e-29);
    assert_eq!(sample_scale(&[2.0, 2.0], 2.0), Some(1.0));
    assert_eq!(sample_scale(&[0.0, 0.0], 0.0), Some(1.0));
}
