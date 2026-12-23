//! Finite host sample dispersion shared by statistical graphics.

/// Sample standard deviation of finite observations, multiplied by a finite
/// nonnegative factor. `None` means fewer than two observations, a non-finite
/// input, or an invalid factor; each caller owns its policy for that case.
/// Apply the factor before rescaling so a finite bandwidth need not overflow
/// in an intermediate standard deviation.
#[cfg(any(feature = "plot-core", test))]
pub(crate) fn finite_sample_std_scaled(values: &[f64], factor: f64) -> Option<f64> {
    if values.len() < 2
        || !factor.is_finite()
        || factor < 0.0
        || values.iter().any(|value| !value.is_finite())
    {
        return None;
    }
    let scale = values
        .iter()
        .fold(0.0_f64, |current, value| current.max(value.abs()));
    if scale == 0.0 {
        return Some(0.0);
    }

    // Center differences before scaling so adjacent, large-magnitude values
    // do not collapse when each observation is divided independently.
    let reference = values[0];
    let mut mean = 0.0;
    let mut squared_deviations = 0.0;
    for (index, value) in values.iter().copied().enumerate() {
        let difference = value - reference;
        let normalized = if difference.is_finite() {
            difference / scale
        } else {
            // Opposite-sign extremes can overflow their raw difference even
            // when the final sample deviation is representable.
            value / scale - reference / scale
        };
        let count = (index + 1) as f64;
        let change = normalized - mean;
        mean += change / count;
        squared_deviations += change * (normalized - mean);
    }
    let normalized_std = (squared_deviations.max(0.0) / (values.len() - 1) as f64).sqrt();
    Some(scale * (normalized_std * factor))
}

#[cfg(test)]
mod tests;
