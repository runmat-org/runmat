//! How a view colours a stored field: the value of each node or element, and the range of them.
#[cfg(feature = "plot-core")]
mod stored;
#[cfg(feature = "plot-core")]
pub(in crate::analysis) use stored::drawn_range;
#[cfg(all(test, feature = "plot-core"))]
pub(in crate::analysis) use stored::tests;

/// The magnitude a view colours one value set by: a scalar itself, else the root of the summed
/// squares of its components. The components of a complex field are their amplitudes.
pub(in crate::analysis) fn set_magnitude(set: &[f64]) -> f64 {
    match set {
        [value] => *value,
        set => set.iter().map(|value| value * value).sum::<f64>().sqrt(),
    }
}

/// The value one node or element is coloured by: the mean magnitude of its value sets.
pub(in crate::analysis) fn drawn_value(sets: &[f64], components: usize) -> f64 {
    let magnitudes = sets.chunks_exact(components).map(set_magnitude);
    magnitudes.sum::<f64>() / (sets.len() / components) as f64
}

/// The amplitudes of complex values stored as (re, im) pairs.
pub(in crate::analysis) fn amplitudes(pairs: &[f64]) -> impl Iterator<Item = f64> + '_ {
    pairs.chunks_exact(2).map(|pair| pair[0].hypot(pair[1]))
}
