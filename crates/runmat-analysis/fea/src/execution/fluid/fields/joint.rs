//! The second side's temperature at the finite-conductance interfaces of a conjugate study.
//! `cht.temperature` holds one value per node, the solid's at a fluid–solid interface; this
//! field shows the bodies across it (the fluid) there and agrees with it at every other node.
use super::*;
use crate::diagnostics::{thermal::ThermalDiagnosticMessage, FeaDiagnostic, FeaDiagnosticSeverity};
use crate::physics::{conjugate_heat::ConjugateHeatResult, thermal::joint_side, thermal_interface};
use crate::results::assessment::JointPoint;
use runmat_analysis_core::{AnalysisModel, ObservationId, ObservationTarget};
use std::collections::{BTreeMap, BTreeSet};

pub(super) struct SecondSideField {
    pub(super) definition: RecoveredFieldDefinition,
}

impl SecondSideField {
    pub(super) fn derive(
        projection: &AnalysisProjection,
        fluid: &FiniteVolumeTopology,
        interfaces: &[AnalysisInterface],
        coupling: FluidCoupling,
    ) -> AnalysisExecutionResult<Option<Self>> {
        if coupling != FluidCoupling::ConjugateHeat {
            return Ok(None);
        }
        let mut in_fluid = vec![false; projection.elements.len()];
        for cell in &fluid.cells {
            in_fluid[cell.source_element_index] = true;
        }
        let (plans, _) = thermal_interface::plan(projection, interfaces, |a, b| {
            thermal_interface::conjugate_sides(projection, |element| in_fluid[element], a, b)
        })
        .map_err(invalid)?;
        let side = thermal_interface::InterfaceDofs::derive(projection, &plans)
            .and_then(|dofs| dofs.second_side(projection, interfaces))
            .map_err(invalid)?;
        side.map(|side| {
            Ok(Self {
                definition: definition(side.support.reading_first_side_at_joint())?,
            })
        })
        .transpose()
    }

    pub(super) fn values<'a>(
        &'a self,
        energy: &'a ConjugateHeatResult,
    ) -> impl Iterator<Item = f64> + 'a {
        let jumps = &energy.interface_second_side_temperature_k;
        let nodal = energy.temperature_k.iter().enumerate();
        nodal.map(move |(node, &value)| {
            jumps
                .binary_search_by_key(&node, |&(node, _)| node)
                .map_or(value, |index| jumps[index].1)
        })
    }
}

pub(super) fn definition(
    side: RecoveredFieldSupport,
) -> AnalysisExecutionResult<RecoveredFieldDefinition> {
    RecoveredFieldDefinition::new(
        "cht.interface_second_side_temperature",
        ObservationQuantity::Temperature,
        FieldLocation::Node,
        RecoveredFieldEntityDomain::Nodes,
        ObservationQuantity::Temperature.canonical_value_shape(),
        RecoveredFieldNumericRepresentation::Real,
    )
    .and_then(|definition| definition.with_support(side))
    .map_err(invalid)
}

/// States, for each pair of bodies that a finite conductance joins in a conjugate study, whose
/// temperature the outputs over their joint give and how far the other body lies from it.
pub fn joint_side_statements(
    model: &AnalysisModel,
    mesh: &SolverMeshArtifact,
    fields: &[RecoveredField],
) -> AnalysisExecutionResult<Vec<FeaDiagnostic>> {
    let sides = fields
        .iter()
        .filter_map(|field| match field.definition().support() {
            RecoveredFieldSupport::InterfaceSide {
                regions,
                interfaces,
                ..
            } => Some((field, regions, interfaces)),
            _ => None,
        })
        .collect::<Vec<_>>();
    let Some(&(_, second_regions, interfaces)) = sides.first() else {
        return Ok(Vec::new());
    };
    let projection = AnalysisProjection::derive(mesh).map_err(invalid)?;
    let mut joints = Vec::new();
    for face in &projection.boundary_faces {
        let [a, b] = face.adjacent_element_indices[..] else {
            continue;
        };
        if face.role != runmat_meshing_core::BoundaryFaceRole::ConformalInterface
            || !face
                .provenance
                .iter()
                .any(|entity| interfaces.binary_search(entity).is_ok())
        {
            continue;
        }
        let [a, b] = [a, b].map(|element| &projection.elements[element]);
        let pair = if second_regions.binary_search(&a.region_id).is_ok() {
            [b, a]
        } else {
            [a, b]
        };
        joints.push((
            pair.map(|element| (&element.region_id, &element.provenance)),
            &face.node_indices,
        ));
    }
    // A transient run stores both sides at every retained time.
    let mut jumps = std::collections::BTreeMap::<_, f64>::new();
    for (second, _, _) in sides {
        let first = fields.iter().find(|field| {
            field.sample() == second.sample() && field.definition().field_id() == "cht.temperature"
        });
        let values = |field: &RecoveredField| field.storage().as_host_f64().map(<[f64]>::to_vec);
        let (Some(first), Some(second)) = (first.and_then(values), values(second)) else {
            return Err(invalid("a joint's two sides are not published together"));
        };
        for (pair, nodes) in &joints {
            let jump = jumps.entry(*pair).or_default();
            for &node in *nodes {
                *jump = jump.max((first[node] - second[node]).abs());
            }
        }
    }
    let fluid = |region: &runmat_meshing_core::PersistentEntityId| {
        fields.iter().any(|field| {
            field.definition().field_id() == "cfd.velocity"
                && matches!(field.definition().support(),
                    RecoveredFieldSupport::Regions { regions, .. } if regions.contains(region))
        })
    };
    let mut named = std::collections::BTreeMap::<_, f64>::new();
    for (pair, jump) in jumps {
        let wall = fluid(pair[1].0);
        let names =
            pair.map(|(region, provenance)| joint_side::body_name(model, region, provenance));
        let largest = named.entry((names, wall)).or_default();
        *largest = largest.max(jump);
    }
    Ok(named
        .into_iter()
        .map(|(([shown, other], wall), jump)| {
            ThermalDiagnosticMessage::ConjugateJointSide {
                shown: &shown,
                other: &other,
                jump,
                wall,
            }
            .diagnostic(FeaDiagnosticSeverity::Warning)
        })
        .collect())
}

/// The temperature outputs with a point on a finite-conductance joint of a conjugate study, and
/// the bodies that meet there. Such an output gives the temperature of the shown body, so it
/// cannot say whether the other one keeps a limit.
pub fn joint_point_outputs(
    model: &AnalysisModel,
    mesh: &SolverMeshArtifact,
    fields: &[RecoveredField],
) -> AnalysisExecutionResult<BTreeMap<ObservationId, JointPoint>> {
    use crate::results::observation::{joint_points, resolve_observation_plan};
    let mut outputs = BTreeMap::new();
    let Some(side) = fields
        .iter()
        .map(|field| field.definition().support())
        .find(|support| support.is_interface_side())
    else {
        return Ok(outputs);
    };
    let RecoveredFieldSupport::InterfaceSide {
        regions,
        interfaces,
        ..
    } = side
    else {
        return Ok(outputs);
    };
    // A transient run repeats each definition at every retained time.
    let mut definitions = Vec::<RecoveredFieldDefinition>::new();
    for field in fields {
        if !definitions.contains(field.definition()) {
            definitions.push(field.definition().clone());
        }
    }
    let projection = AnalysisProjection::derive(mesh).map_err(invalid)?;
    for step in &model.sequence.steps {
        let mut step = step.clone();
        step.observations.retain(|request| {
            request.spec().is_some_and(|spec| {
                spec.quantity == ObservationQuantity::Temperature
                    && matches!(
                        spec.target,
                        ObservationTarget::Point { .. } | ObservationTarget::Path { .. }
                    )
            })
        });
        if step.observations.is_empty() {
            continue;
        }
        let plan = resolve_observation_plan(&step, &projection, &definitions, Default::default())
            .map_err(invalid)?;
        for (output, points) in joint_points(&plan, &projection, side).map_err(invalid)? {
            let mut names = [BTreeSet::new(), BTreeSet::new()];
            for face in &projection.boundary_faces {
                let joined = face.role == runmat_meshing_core::BoundaryFaceRole::ConformalInterface
                    && face
                        .provenance
                        .iter()
                        .any(|entity| interfaces.binary_search(entity).is_ok());
                if !joined
                    || !points
                        .iter()
                        .any(|nodes| nodes.iter().all(|node| face.node_indices.contains(node)))
                {
                    continue;
                }
                for &element in &face.adjacent_element_indices {
                    let element = &projection.elements[element];
                    let second = regions.binary_search(&element.region_id).is_ok();
                    names[usize::from(second)].insert(joint_side::body_name(
                        model,
                        &element.region_id,
                        &element.provenance,
                    ));
                }
            }
            let [shown, other] = names.map(|names| names.into_iter().collect());
            outputs.insert(output.clone(), JointPoint { shown, other });
        }
    }
    Ok(outputs)
}

/// Refuses, before the solve, an output whose side of a finite-conductance interface is
/// undetermined. Studies without such an interface have nothing to decide.
pub(in crate::execution::fluid) fn admit_outputs(
    workload: &FluidSteadyWorkload,
    source: &super::super::workload::PreparedFluidSource,
) -> AnalysisExecutionResult<()> {
    use crate::results::observation::{resolve_observation_plan, ObservationError};
    let definitions = VolumeMeshLayout::source_definitions(
        &source.source,
        &source.topology,
        &workload.model.interfaces,
        workload.coupling(),
    )?;
    let has_side = |definition: &RecoveredFieldDefinition| definition.support().is_interface_side();
    let [step] = workload.model.sequence.steps.as_slice() else {
        return Ok(());
    };
    if !definitions.iter().any(has_side) {
        return Ok(());
    }
    match resolve_observation_plan(step, &source.source, &definitions, Default::default()) {
        Err(ObservationError::JointSide(refusal)) => {
            Err(invalid(crate::physics::thermal::joint_side::describe(
                &refusal,
                &workload.model,
                &source.source,
            )))
        }
        // Every other fault keeps its owner: the published fields resolve the same plan.
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests;
