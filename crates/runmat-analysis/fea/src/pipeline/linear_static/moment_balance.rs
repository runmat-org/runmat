//! The moment balance of a static run with rotational freedoms.
//!
//! Every load, support and connector to ground enters with its own moment and with the moment of
//! its force about one common point. Supports at different places can then carry a load by a pair
//! of forces, and the sum still closes.
use super::reference_diagnostics::{field_values, structural_node_coordinates, vector3_norm};
use super::*;
use crate::{
    connectors::{
        CanonicalConnectorEntry, CanonicalConnectorNode, CanonicalStructuralConnectorResult,
    },
    constraints::{
        nodal_motion, CanonicalStructuralConstraintPlan, CanonicalStructuralConstraintResult,
    },
    excitation::{SpatialProjectionBalance, SpatialProjectionEvidence},
};

type Vector = [f64; 3];

pub(super) struct MomentBalanceInputs<'a> {
    pub model: &'a AnalysisModel,
    pub excitations: &'a RealizedExcitations,
    pub evidence: &'a [SpatialProjectionEvidence],
    pub constraints: &'a CanonicalStructuralConstraintResult,
    pub connectors: &'a CanonicalStructuralConnectorResult,
    pub constraint_plan: &'a CanonicalStructuralConstraintPlan,
    pub mesh: Option<&'a runmat_meshing_core::SolverMeshArtifact>,
    pub solution: &'a [f64],
}

/// `None` for a model without rotational freedoms, and for one that applies no moment and no
/// force to an authored structural node.
pub(super) fn structural_moment_balance_diagnostic(
    inputs: &MomentBalanceInputs<'_>,
    fields: &[AnalysisField],
) -> Result<Option<FeaDiagnostic>, FeaRunError> {
    if field_values(fields, FEA_FIELD_STRUCTURAL_REACTION_MOMENT).is_none() {
        return Ok(None);
    }
    let loads_a_moment = inputs.excitations.iter().any(|load| match load.kind {
        RealizedExcitationKind::Moment(_) => true,
        RealizedExcitationKind::Force(_) => load
            .target
            .solver_region_id()
            .and_then(|region| {
                structural_node_coordinates(inputs.model.structural.as_ref()?, region)
            })
            .is_some(),
        _ => false,
    });
    if !loads_a_moment {
        return Ok(None);
    }
    let Some(point) = common_point(inputs.model) else {
        return Ok(None);
    };
    let requested = requested_moment(inputs.evidence, point);
    if vector3_norm(requested) <= 0.0 {
        return Ok(None);
    }
    let supports = moment_about(
        point,
        [0.0; 3],
        inputs.constraints.resultant_force_newtons,
        inputs
            .constraints
            .resultant_moment_about_global_origin_newton_meters,
    );
    let reaction = add(supports, ground_connector_moment(inputs, point)?);
    Ok(Some(diagnostic(requested, reaction)))
}

fn diagnostic(requested: Vector, reaction: Vector) -> FeaDiagnostic {
    let requested_norm = vector3_norm(requested);
    let reaction_norm = vector3_norm(reaction);
    let balance_residual_ratio = vector3_norm(add(reaction, requested)) / requested_norm;
    let realization_ratio = reaction_norm / requested_norm;

    FeaDiagnostic {
        code: "FEA_STRUCTURAL_MOMENT_BALANCE".to_string(),
        severity: if balance_residual_ratio <= 1.0e-6 && realization_ratio.is_finite() {
            FeaDiagnosticSeverity::Info
        } else {
            FeaDiagnosticSeverity::Warning
        },
        message: format!(
            "structural_reaction_moment_norm_n_m={reaction_norm} structural_moment_requested_norm_n_m={requested_norm} structural_moment_realized_norm_n_m={reaction_norm} structural_moment_realization_ratio={realization_ratio} structural_moment_balance_residual_ratio={balance_residual_ratio}"
        ),
    }
}

/// The first authored node that is fixed, or else the first structural node.
fn common_point(model: &AnalysisModel) -> Option<Vector> {
    let structural = model.structural.as_ref()?;
    model
        .constraints
        .iter()
        .filter_map(|constraint| constraint.structural())
        .filter(|constraint| matches!(constraint.kind, StructuralConstraintKind::Fixed { .. }))
        .find_map(|constraint| {
            structural_node_coordinates(structural, &constraint.kind.target()?.region_id)
        })
        .or_else(|| {
            structural
                .nodes
                .first()
                .map(|node| node.coordinates_m.canonical_value())
        })
}

/// Moments of the authored loads. The evidence holds each load's moment about its own reference
/// point.
fn requested_moment(evidence: &[SpatialProjectionEvidence], point: Vector) -> Vector {
    evidence.iter().fold([0.0; 3], |total, load| {
        let SpatialProjectionBalance::VectorResultant {
            requested_resultant,
            requested_moment,
            ..
        } = load.balance
        else {
            return total;
        };
        add(
            total,
            moment_about(
                point,
                load.reference_point_m,
                requested_resultant.real,
                requested_moment.real,
            ),
        )
    })
}

/// Moments of the connectors that hold the structure to ground. A spring between two points of
/// the structure pulls along the line that joins them, so its two moments cancel.
fn ground_connector_moment(
    inputs: &MomentBalanceInputs<'_>,
    point: Vector,
) -> Result<Vector, FeaRunError> {
    let mut total = [0.0; 3];
    if inputs.connectors.plan.entries.is_empty() {
        return Ok(total);
    }
    let nodes = nodal_motion(
        inputs.constraint_plan,
        inputs.model,
        inputs.mesh,
        inputs.solution,
    )?;
    let node = |node: &CanonicalConnectorNode| {
        nodes.get(&node.node_identity).copied().ok_or_else(|| {
            FeaRunError::Assembly("a connector node is not part of the structure".into())
        })
    };
    let mut push = |position: Vector, force: Vector| {
        total = add(total, moment_about(point, position, force, [0.0; 3]));
    };
    for entry in &inputs.connectors.plan.entries {
        match entry {
            CanonicalConnectorEntry::AxialSpring { .. }
            | CanonicalConnectorEntry::AxialDashpot { .. } => {}
            CanonicalConnectorEntry::IsotropicGroundSpring {
                target,
                stiffness_newtons_per_meter,
                ..
            } => {
                let (position, moved) = node(target)?;
                push(
                    position,
                    moved.map(|component| -stiffness_newtons_per_meter * component),
                );
            }
            CanonicalConnectorEntry::SurfaceNormalFoundation {
                modulus_newtons_per_cubic_meter,
                quadrature,
                ..
            } => {
                for sample in quadrature {
                    let mut position = [0.0; 3];
                    let mut normal_displacement = 0.0;
                    for (connected, shape) in sample.nodes.iter().zip(&sample.shape_values) {
                        let (coordinates, moved) = node(connected)?;
                        for axis in 0..3 {
                            position[axis] += shape * coordinates[axis];
                            normal_displacement += shape * moved[axis] * sample.unit_normal[axis];
                        }
                    }
                    let force = -modulus_newtons_per_cubic_meter
                        * normal_displacement
                        * sample.area_weight_m2;
                    push(position, sample.unit_normal.map(|axis| force * axis));
                }
            }
        }
    }
    Ok(total)
}

/// The moment about `point` of a force at `position` together with a `moment` about `position`.
fn moment_about(point: Vector, position: Vector, force: Vector, moment: Vector) -> Vector {
    let arm = [
        position[0] - point[0],
        position[1] - point[1],
        position[2] - point[2],
    ];
    add(
        moment,
        [
            arm[1] * force[2] - arm[2] * force[1],
            arm[2] * force[0] - arm[0] * force[2],
            arm[0] * force[1] - arm[1] * force[0],
        ],
    )
}

fn add(first: Vector, second: Vector) -> Vector {
    std::array::from_fn(|axis| first[axis] + second[axis])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_share_of_the_moment_still_warns() {
        let requested = [0.0, 1000.0, 0.0];
        let severity = |reaction| diagnostic(requested, reaction).severity;
        assert_eq!(severity([0.0, -1000.0, 0.0]), FeaDiagnosticSeverity::Info);
        assert_eq!(
            severity([0.0, -999.99, 0.0]),
            FeaDiagnosticSeverity::Warning
        );
        assert_eq!(
            severity([0.01, -1000.0, 0.0]),
            FeaDiagnosticSeverity::Warning
        );
    }

    #[test]
    fn a_force_carries_its_moment_to_another_point() {
        // 2 N along z, 3 m along x from the point, with a moment of its own of 1 N m about y.
        assert_eq!(
            moment_about(
                [1.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
                [0.0, 0.0, 2.0],
                [0.0, 1.0, 0.0]
            ),
            [0.0, -5.0, 0.0]
        );
    }
}
