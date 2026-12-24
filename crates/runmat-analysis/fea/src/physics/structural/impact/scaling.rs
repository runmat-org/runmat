//! Optional mass scaling: the largest step reachable by adding a limited mass to the elements
//! that hold it back.
use super::block::ElementBlock;
use super::material::ImpactMaterial;

/// Adds at most `limit` times the total mass. Returns the mass added, kg.
///
/// An element of step `s` and mass `m` needs `m (t^2 / s^2 - 1)` more to reach a step `t`, so
/// the added mass grows with `t` and bisection finds the largest step inside the limit.
pub(super) fn add_mass(
    blocks: &mut [ElementBlock],
    materials: &[ImpactMaterial],
    limit: f64,
) -> f64 {
    if limit <= 0.0 {
        return 0.0;
    }
    let mut elements: Vec<(f64, f64)> = Vec::new();
    for block in blocks.iter() {
        for local in 0..block.len() {
            elements.push((block.element_step(local, materials), block.mass[local]));
        }
    }
    let total: f64 = elements.iter().map(|entry| entry.1).sum();
    let needed = |step: f64| -> f64 {
        elements
            .iter()
            .filter(|entry| entry.0 < step)
            .map(|entry| entry.1 * ((step / entry.0).powi(2) - 1.0))
            .sum()
    };
    let mut low = elements
        .iter()
        .map(|entry| entry.0)
        .fold(f64::INFINITY, f64::min);
    let mut high = elements.iter().map(|entry| entry.0).fold(0.0, f64::max);
    if needed(high) <= limit * total {
        low = high;
    }
    while high - low > 1e-6 * high {
        let middle = 0.5 * (low + high);
        if needed(middle) <= limit * total {
            low = middle;
        } else {
            high = middle;
        }
    }
    let mut added = 0.0;
    for block in blocks {
        for local in 0..block.len() {
            let step = block.element_step(local, materials);
            if step < low {
                let factor = (low / step).powi(2);
                added += block.mass[local] * (factor - 1.0);
                block.scale_mass(local, factor);
            }
        }
    }
    added
}
