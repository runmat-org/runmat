//! Stable finite affine coordinates shared by numerical proposal owners.
//! Callers own endpoint/weight domains and the disposition of undefined
//! proposals. Endpoint weights preserve the selected endpoint's exact bits.
pub(crate) fn interpolate(a: f64, b: f64, weight: f64) -> Option<f64> {
    let value = if weight == 0.0 {
        a
    } else if weight == 1.0 {
        b
    } else if (b - a).is_finite() {
        a + weight * (b - a)
    } else {
        (1.0 - weight) * a + weight * b
    };
    value.is_finite().then_some(value)
}

#[cfg(test)]
mod tests;
