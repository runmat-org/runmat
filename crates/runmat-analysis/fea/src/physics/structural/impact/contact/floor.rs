//! Rigid plane with Coulomb friction.
use super::super::model::RigidFloor;
use super::super::tensor::{add_scaled, dot, scaled};
use super::friction;

/// Contact of one node with the plane.
pub(in super::super) struct FloorContact {
    pub normal_force: f64,
    pub force: [f64; 3],
    pub stored: f64,
    pub dissipated: f64,
}

impl RigidFloor {
    /// Force on a node at `x` that moved by `step` since the last evaluation. `tangent` holds
    /// its friction force between calls.
    #[inline]
    pub(in super::super) fn contact(
        &self,
        x: [f64; 3],
        step: [f64; 3],
        stiffness: f64,
        tangent: &mut [f64; 3],
    ) -> Option<FloorContact> {
        let gap = dot(self.normal, x) - self.offset;
        if gap >= 0.0 {
            // A node that lifts off gives up the energy of its tangential spring.
            let held = dot(*tangent, *tangent);
            if held > 0.0 {
                *tangent = [0.0; 3];
                return Some(FloorContact {
                    normal_force: 0.0,
                    force: [0.0; 3],
                    stored: 0.0,
                    dissipated: 0.5 * held / stiffness,
                });
            }
            return None;
        }
        let normal_force = -stiffness * gap;
        let slide = friction(
            *tangent,
            self.normal,
            step,
            stiffness,
            self.friction * normal_force,
        );
        *tangent = slide.traction;
        Some(FloorContact {
            normal_force,
            force: add_scaled(slide.traction, 1.0, scaled(self.normal, normal_force)),
            stored: 0.5 * stiffness * gap * gap + slide.stored,
            dissipated: slide.dissipated,
        })
    }
}
