//! Penalty contact and ties for explicit steps.
//!
//! A penalty spring between masses is stable when its frequency, added to that of the
//! elements, stays inside the central-difference limit. Every stiffness here is therefore
//! derived from the nodal masses and the step. Elements use at most `0.9^2 * 4 = 3.24` of the
//! limit 4 in `omega^2 dt^2`; the floor adds at most [`FLOOR_SHARE`] and all interfaces
//! together at most [`INTERFACE_SHARE`].
pub(super) mod facets;
pub(super) mod floor;
pub(super) mod interface;
pub(super) mod search;

use super::tensor::{add_scaled, dot, norm, scaled};

pub(super) const FLOOR_SHARE: f64 = 0.25;
pub(super) const INTERFACE_SHARE: f64 = 0.4;

/// Result of one Coulomb friction update.
pub(super) struct Friction {
    pub traction: [f64; 3],
    pub dissipated: f64,
    pub stored: f64,
}

/// Tangential force on a node after a relative motion `slip`. The spring sticks up to the cone
/// `limit` and slides on it; the excess is dissipated.
#[inline]
pub(super) fn friction(
    previous: [f64; 3],
    normal: [f64; 3],
    slip: [f64; 3],
    stiffness: f64,
    limit: f64,
) -> Friction {
    let trial = add_scaled(previous, -stiffness, slip);
    let trial = add_scaled(trial, -dot(trial, normal), normal);
    let size = norm(trial);
    let (traction, dissipated) = if size > limit {
        (
            scaled(trial, limit / size),
            limit * (size - limit) / stiffness,
        )
    } else {
        (trial, 0.0)
    };
    let held = size.min(limit);
    Friction {
        traction,
        dissipated,
        stored: 0.5 * held * held / stiffness,
    }
}
