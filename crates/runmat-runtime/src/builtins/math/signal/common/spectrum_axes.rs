//! Axis scaling and labels shared by the zero-output spectral plots
//! (periodogram, pwelch, spectrogram). MATLAB draws normalized frequency in
//! units of pi rad/sample, and sampled frequency and time in engineering
//! units (Hz, kHz, ...; s, ms, ...) chosen from the largest value on the axis.

/// One plotted axis: multiply the data by `scale` and label it `label`.
pub(crate) struct SpectrumAxis {
    pub(crate) scale: f64,
    pub(crate) label: String,
}

const FREQUENCY_UNITS: [(f64, &str); 5] = [
    (1e-3, "mHz"),
    (1.0, "Hz"),
    (1e3, "kHz"),
    (1e6, "MHz"),
    (1e9, "GHz"),
];

const TIME_UNITS: [(f64, &str); 6] = [
    (1e-9, "ns"),
    (1e-6, "\u{3bc}s"),
    (1e-3, "ms"),
    (1.0, "s"),
    (60.0, "mins"),
    (3600.0, "hrs"),
];

/// The unit whose size is the largest one not above `largest`; the first
/// unit when every value is smaller, and the base unit when the axis is empty
/// or zero.
fn pick(units: &[(f64, &'static str)], base: usize, largest: f64) -> (f64, &'static str) {
    if !largest.is_finite() || largest <= 0.0 {
        return units[base];
    }
    units
        .iter()
        .rev()
        .find(|(size, _)| largest >= *size)
        .copied()
        .unwrap_or(units[0])
}

fn largest_magnitude(values: &[f64]) -> f64 {
    values
        .iter()
        .filter(|value| value.is_finite())
        .fold(0.0_f64, |largest, value| largest.max(value.abs()))
}

/// Frequency axis for `frequencies` in Hz (sampled) or rad/sample.
pub(crate) fn frequency_axis(frequencies: &[f64], sampled: bool) -> SpectrumAxis {
    if !sampled {
        return SpectrumAxis {
            scale: 1.0 / std::f64::consts::PI,
            label: "Normalized Frequency (\u{d7}\u{3c0} rad/sample)".to_string(),
        };
    }
    let (size, unit) = pick(&FREQUENCY_UNITS, 1, largest_magnitude(frequencies));
    SpectrumAxis {
        scale: 1.0 / size,
        label: format!("Frequency ({unit})"),
    }
}

/// Time axis for segment times in seconds (sampled) or samples.
pub(crate) fn time_axis(times: &[f64], sampled: bool) -> SpectrumAxis {
    if !sampled {
        return SpectrumAxis {
            scale: 1.0,
            label: "Samples".to_string(),
        };
    }
    let (size, unit) = pick(&TIME_UNITS, 3, largest_magnitude(times));
    SpectrumAxis {
        scale: 1.0 / size,
        label: format!("Time ({unit})"),
    }
}

/// Density label: dB per Hz when sampled, per rad/sample otherwise.
pub(crate) fn density_label(sampled: bool) -> &'static str {
    if sampled {
        "Power/Frequency (dB/Hz)"
    } else {
        "Power/Frequency (dB/(rad/sample))"
    }
}

#[cfg(test)]
mod tests {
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
}
