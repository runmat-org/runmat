//! What a static structural solve applied and what held the structure: the integrated force of
//! every load, the reaction of every constraint and every connector to ground, the selection each
//! one resolved to, and the balance between applied load and reactions.
use serde::{Deserialize, Serialize};

/// Applied loads, support reactions and their force balance for one static structural step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StructuralLoadBalance {
    pub loads: Vec<StructuralAppliedLoad>,
    /// Every constraint, then every connector that holds the structure to ground.
    pub supports: Vec<StructuralSupportReaction>,
    /// Sum of the loads' net forces, in newtons.
    pub applied_force_n: [f64; 3],
    /// Sum of the support reactions (force the supports exert on the structure), in newtons.
    pub reaction_force_n: [f64; 3],
    /// `applied_force_n + reaction_force_n`; zero for a balanced solve.
    pub residual_force_n: [f64; 3],
    /// `|residual_force_n|` over the largest of the applied force, the reaction force and the
    /// force of any one support.
    pub relative_residual: f64,
}

/// One load as the solver applied it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StructuralAppliedLoad {
    pub load_id: String,
    /// `force`, `moment`, `pressure`, `traction`, `body_force` or `body_force_field`.
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region_id: Option<String>,
    /// Net force over the selection, in newtons. For a pressure this is the integral of the
    /// pressure traction over the loaded faces; positive pressure pushes into the surface.
    pub net_force_n: [f64; 3],
    /// Integrated load magnitude, in newtons: `|p| A` for a pressure, `|t| A` for a traction,
    /// and the net force magnitude otherwise.
    pub integrated_magnitude_n: f64,
    /// Loaded boundary area of a pressure or traction, in square meters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loaded_area_m2: Option<f64>,
    /// Boundary faces (or other entities) the selection resolved to.
    pub face_count: usize,
    pub node_count: usize,
}

/// One constraint or connector to ground and the force it carries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StructuralSupportReaction {
    /// Name of the constraint or of the connector.
    pub constraint_id: String,
    /// Reaction force on the structure, in newtons.
    pub reaction_force_n: [f64; 3],
    pub face_count: usize,
    pub node_count: usize,
}

impl StructuralLoadBalance {
    pub(crate) fn new(
        loads: Vec<StructuralAppliedLoad>,
        mut supports: Vec<StructuralSupportReaction>,
        constraint_reaction_n: [f64; 3],
        ground_connectors: Vec<StructuralSupportReaction>,
    ) -> Self {
        let reaction_force_n =
            ground_connectors
                .iter()
                .fold(constraint_reaction_n, |sum, connector| {
                    std::array::from_fn(|axis| sum[axis] + connector.reaction_force_n[axis])
                });
        let applied_force_n = loads.iter().fold([0.0; 3], |sum, load| {
            std::array::from_fn(|axis| sum[axis] + load.net_force_n[axis])
        });
        let residual_force_n: [f64; 3] =
            std::array::from_fn(|axis| applied_force_n[axis] + reaction_force_n[axis]);
        supports.extend(ground_connectors);
        let scale = supports
            .iter()
            .map(|support| norm(support.reaction_force_n))
            .fold(norm(applied_force_n).max(norm(reaction_force_n)), f64::max);
        let relative_residual = if scale > 0.0 {
            norm(residual_force_n) / scale
        } else {
            0.0
        };
        Self {
            loads,
            supports,
            applied_force_n,
            reaction_force_n,
            residual_force_n,
            relative_residual,
        }
    }
}

pub(crate) fn norm(value: [f64; 3]) -> f64 {
    value.iter().map(|v| v * v).sum::<f64>().sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(net_force_n: [f64; 3]) -> StructuralAppliedLoad {
        StructuralAppliedLoad {
            load_id: "load.top".into(),
            kind: "pressure".into(),
            region_id: Some("top".into()),
            net_force_n,
            integrated_magnitude_n: norm(net_force_n),
            loaded_area_m2: Some(1.0e-4),
            face_count: 4,
            node_count: 9,
        }
    }

    #[test]
    fn balanced_reactions_close_the_applied_force() {
        let balance = StructuralLoadBalance::new(
            vec![load([0.0, 0.0, -0.5])],
            Vec::new(),
            [0.0, 0.0, 0.5],
            Vec::new(),
        );
        assert_eq!(balance.applied_force_n, [0.0, 0.0, -0.5]);
        assert_eq!(balance.residual_force_n, [0.0; 3]);
        assert_eq!(balance.relative_residual, 0.0);
    }

    #[test]
    fn missing_reaction_is_a_full_residual() {
        let balance = StructuralLoadBalance::new(
            vec![load([0.0, 0.0, -0.5])],
            Vec::new(),
            [0.0; 3],
            Vec::new(),
        );
        assert_eq!(balance.relative_residual, 1.0);
    }

    fn connector(reaction_force_n: [f64; 3]) -> StructuralSupportReaction {
        StructuralSupportReaction {
            constraint_id: "bed".into(),
            reaction_force_n,
            face_count: 2,
            node_count: 9,
        }
    }

    #[test]
    fn a_connector_to_ground_holds_its_share_and_a_missing_share_stays_a_residual() {
        let balance = |carried: f64| {
            StructuralLoadBalance::new(
                vec![load([0.0, 0.0, -0.5])],
                Vec::new(),
                [0.0, 0.0, 0.125],
                vec![connector([0.0, 0.0, carried])],
            )
        };
        let held = balance(0.375);
        assert_eq!(held.reaction_force_n, [0.0, 0.0, 0.5]);
        assert_eq!(held.residual_force_n, [0.0; 3]);
        assert_eq!(held.supports.len(), 1);
        let short = balance(0.25);
        assert_eq!(short.residual_force_n, [0.0, 0.0, -0.125]);
        assert_eq!(short.relative_residual, 0.25);
    }

    #[test]
    fn a_connector_pushed_by_a_support_sets_the_scale_when_no_load_is_applied() {
        let balance = StructuralLoadBalance::new(
            Vec::new(),
            Vec::new(),
            [0.0, 0.0, -100.0],
            vec![connector([0.0, 0.0, 100.0 + 1.0e-9])],
        );
        assert!(balance.relative_residual < 1.0e-10);
    }

    #[test]
    fn supports_that_hold_a_pure_moment_set_the_scale() {
        let footing = |id: &str, force: f64| StructuralSupportReaction {
            constraint_id: id.into(),
            ..connector([0.0, 0.0, force])
        };
        let balance = |right: f64| {
            StructuralLoadBalance::new(
                vec![load([0.0; 3])],
                vec![footing("left", -250.0), footing("right", right)],
                [0.0, 0.0, right - 250.0],
                Vec::new(),
            )
        };
        assert!(balance(250.0 + 1.0e-11).relative_residual < 1.0e-12);
        assert_eq!(balance(200.0).relative_residual, 0.2);
    }
}
