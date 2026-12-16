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
mod tests;
