use super::*;

#[test]
fn frequency_uses_engineering_units_from_the_largest_value() {
    assert_eq!(frequency_axis(&[0.0, 500.0], true).label, "Frequency (Hz)");
    let khz = frequency_axis(&[0.0, 5000.0], true);
    assert_eq!(khz.label, "Frequency (kHz)");
    assert_eq!(khz.scale, 1e-3);
    assert_eq!(frequency_axis(&[0.0, 0.25], true).label, "Frequency (mHz)");
    assert_eq!(frequency_axis(&[0.0], true).label, "Frequency (Hz)");
}

#[test]
fn normalized_frequency_is_in_units_of_pi() {
    let axis = frequency_axis(&[0.0, std::f64::consts::PI], false);
    assert!((std::f64::consts::PI * axis.scale - 1.0).abs() < 1e-15);
    assert!(axis.label.starts_with("Normalized Frequency"));
}

#[test]
fn time_uses_engineering_units_or_samples() {
    assert_eq!(time_axis(&[0.064, 1.9], true).label, "Time (s)");
    assert_eq!(time_axis(&[0.001, 0.5], true).label, "Time (ms)");
    assert_eq!(time_axis(&[1.0, 120.0], true).label, "Time (mins)");
    assert_eq!(time_axis(&[64.0, 900.0], false).label, "Samples");
}
