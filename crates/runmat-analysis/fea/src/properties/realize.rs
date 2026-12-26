use std::collections::{BTreeMap, BTreeSet};

mod geometry;
mod topology_merge;

use geometry::{
    centroid, cross, edge_segments, face_triangles, least_aligned_cartesian_axis, mesh_node,
    midpoint, orientation_axis, structural_node, subtract, FormulationOrientationRole,
};
use runmat_analysis_core::{
    AnalysisModel, AuthoredLayupDefinition, AuthoredMaterialSource, AuthoredOrientationDefinition,
    AuthoredPropertyDefinitionRef, AuthoredSectionDefinition, BeamElementModel, BeamSectionModel,
    HomogeneousShellSectionModel, LaminatePlyModel, LaminateShellSectionModel, PropertyRegionScope,
    PropertyRegionTarget, RealizedAnalysisModel, RealizedModelProperties,
    RealizedPropertyAssignment, ShellElementModel, ShellSectionModel, StructuralElement,
    StructuralElementKind, StructuralModel,
};
use runmat_meshing_core::{CanonicalMeshingContract, SolverMeshArtifact};
use thiserror::Error;
use topology_merge::merge_structural_topology;

#[derive(Debug, Clone, PartialEq, Error)]
pub enum PropertyRealizationError {
    #[error("property realization received an invalid solver mesh: {0}")]
    InvalidMesh(String),
    #[error("property definition `{0}` is duplicated")]
    DuplicateDefinition(String),
    #[error("property assignment references absent definition `{0}`")]
    MissingDefinition(String),
    #[error("property target `{0}` selects no compatible mesh entity")]
    EmptyTarget(String),
    #[error("mesh entity `{entity}` has {count} section assignments")]
    SectionCoverage { entity: String, count: usize },
    #[error("mesh entity `{entity}` has {count} orientation assignments")]
    OrientationOverlap { entity: String, count: usize },
    #[error(
        "mesh entity `{entity}` assigns orientation `{assigned}` but layup requires `{required}`"
    )]
    LaminateOrientationConflict {
        entity: String,
        assigned: String,
        required: String,
    },
    #[error("mesh entity `{0}` has a degenerate formulation orientation")]
    DegenerateOrientation(String),
    #[error("solver mesh node id {0} exceeds the structural topology id range")]
    NodeIdOverflow(u64),
    #[error("{entity} has unsupported {node_count}-node boundary topology")]
    UnsupportedBoundaryTopology { entity: String, node_count: usize },
    #[error(
        "boundary face `{entity}` has {count} competing homogeneous-section or laminate owners"
    )]
    ShellPropertyCoverage { entity: String, count: usize },
    #[error("layup `{layup}` references unresolved material input in ply `{ply}`")]
    UnboundPlyMaterial { layup: String, ply: String },
}

pub fn realize_formulation_properties(
    realized: RealizedAnalysisModel,
    mesh: &SolverMeshArtifact,
) -> Result<AnalysisModel, PropertyRealizationError> {
    mesh.validate_canonical()
        .map_err(|error| PropertyRealizationError::InvalidMesh(error.to_string()))?;
    let RealizedAnalysisModel {
        mut model,
        properties,
    } = realized;
    let generated = realize_structural_topology(&properties, mesh)?;
    if !generated.elements.is_empty() {
        let structural = model
            .structural
            .get_or_insert_with(StructuralModel::default);
        merge_structural_topology(structural, generated)?;
    }
    Ok(model)
}

fn realize_structural_topology(
    properties: &RealizedModelProperties,
    mesh: &SolverMeshArtifact,
) -> Result<StructuralModel, PropertyRealizationError> {
    let sections = inventory(
        properties
            .sections
            .iter()
            .map(|value| (&value.definition_id, &value.definition)),
    )?;
    let orientations = inventory(
        properties
            .orientations
            .iter()
            .map(|value| (&value.definition_id, &value.definition)),
    )?;
    let layups = inventory(
        properties
            .layups
            .iter()
            .map(|value| (&value.definition_id, &value.definition)),
    )?;
    let section_assignments = properties
        .assignments
        .iter()
        .filter_map(|assignment| match assignment {
            RealizedPropertyAssignment::Section { section, target } => Some((section, target)),
            _ => None,
        })
        .collect::<Vec<_>>();
    let orientation_assignments = properties
        .assignments
        .iter()
        .filter_map(|assignment| match assignment {
            RealizedPropertyAssignment::Orientation {
                orientation,
                target,
            } => Some((orientation, target)),
            _ => None,
        })
        .collect::<Vec<_>>();
    let layup_assignments = properties
        .assignments
        .iter()
        .filter_map(|assignment| match assignment {
            RealizedPropertyAssignment::Layup { layup, target } => Some((layup, target)),
            _ => None,
        })
        .collect::<Vec<_>>();

    let mut topology = StructuralModel::default();
    let mut node_ids = BTreeMap::new();
    let mut used_sections = BTreeSet::new();
    let mut used_layups = BTreeSet::new();
    let mut matched_section_assignments = BTreeSet::new();
    let mut matched_orientation_assignments = BTreeSet::new();
    let mut matched_layup_assignments = BTreeSet::new();

    for edge in &mesh.topology.boundary_edges {
        let matching = section_assignments
            .iter()
            .enumerate()
            .filter(|(_, (_, target))| {
                matches!(target, PropertyRegionTarget::Beam(_))
                    && target_matches(target, &edge.provenance)
            })
            .collect::<Vec<_>>();
        if matching.is_empty() {
            continue;
        }
        if matching.len() != 1 {
            return Err(PropertyRealizationError::SectionCoverage {
                entity: format!("boundary edge {}", edge.edge_id),
                count: matching.len(),
            });
        }
        let (assignment_index, (section_id, target)) = matching[0];
        let definition = sections
            .get(*section_id)
            .ok_or_else(|| PropertyRealizationError::MissingDefinition(display_id(section_id)))?;
        if !definition.is_beam() {
            return Err(PropertyRealizationError::SectionCoverage {
                entity: format!("boundary edge {}", edge.edge_id),
                count: 0,
            });
        }
        let orientation = matching_orientation(
            &orientation_assignments,
            &orientations,
            target,
            &edge.provenance,
            &mut matched_orientation_assignments,
            format!("boundary edge {}", edge.edge_id),
        )?;
        let entity_label = format!("boundary edge {}", edge.edge_id);
        let segments = edge_segments(&edge.node_ids, &entity_label)?;
        for (segment_index, [from, to]) in segments.into_iter().enumerate() {
            let from_id = structural_node(mesh, from, &mut topology.nodes, &mut node_ids)?;
            let to_id = structural_node(mesh, to, &mut topology.nodes, &mut node_ids)?;
            let from_coordinates = mesh_node(mesh, from)?.coordinates_m.canonical_value();
            let to_coordinates = mesh_node(mesh, to)?.coordinates_m.canonical_value();
            let midpoint = midpoint(from_coordinates, to_coordinates);
            let segment_label = format!("{entity_label} segment {segment_index}");
            let segment_axis = subtract(to_coordinates, from_coordinates);
            let reference_axis = orientation_axis(
                orientation,
                midpoint,
                least_aligned_cartesian_axis(segment_axis),
                segment_axis,
                &segment_label,
                FormulationOrientationRole::Beam,
            )?;
            topology.elements.push(StructuralElement {
                element_id: format!("{MESH_EDGE_ELEMENT}{}:{segment_index}", edge.edge_id),
                region_id: formulation_region_id(target),
                kind: StructuralElementKind::Beam(BeamElementModel {
                    node_ids: [from_id, to_id],
                    section_id: display_id(section_id),
                    reference_axis,
                }),
            });
        }
        matched_section_assignments.insert(assignment_index);
        used_sections.insert((*section_id).clone());
    }

    for face in &mesh.topology.boundary_faces {
        let matching_sections = section_assignments
            .iter()
            .enumerate()
            .filter(|(_, (_, target))| {
                matches!(target, PropertyRegionTarget::Shell(_))
                    && target_matches(target, &face.provenance)
            })
            .collect::<Vec<_>>();
        let matching_layups = layup_assignments
            .iter()
            .enumerate()
            .filter(|(_, (_, target))| target_matches(target, &face.provenance))
            .collect::<Vec<_>>();
        let owner_count = matching_sections.len() + matching_layups.len();
        if owner_count == 0 {
            continue;
        }
        if owner_count != 1 {
            return Err(PropertyRealizationError::ShellPropertyCoverage {
                entity: format!("boundary face {}", face.face_id),
                count: owner_count,
            });
        }
        let (section_id, region_id, orientation) =
            if let Some((assignment_index, (section_id, target))) =
                matching_sections.first().copied()
            {
                let definition = sections.get(section_id).ok_or_else(|| {
                    PropertyRealizationError::MissingDefinition(display_id(section_id))
                })?;
                let AuthoredSectionDefinition::HomogeneousShell(_) = definition else {
                    return Err(PropertyRealizationError::SectionCoverage {
                        entity: format!("boundary face {}", face.face_id),
                        count: 0,
                    });
                };
                let orientation = matching_orientation(
                    &orientation_assignments,
                    &orientations,
                    target,
                    &face.provenance,
                    &mut matched_orientation_assignments,
                    format!("boundary face {}", face.face_id),
                )?;
                matched_section_assignments.insert(assignment_index);
                used_sections.insert((*section_id).clone());
                (
                    display_id(section_id),
                    formulation_region_id(target),
                    orientation,
                )
            } else {
                let (assignment_index, (layup_id, target)) = matching_layups[0];
                let layup = layups.get(layup_id).ok_or_else(|| {
                    PropertyRealizationError::MissingDefinition(display_id(layup_id))
                })?;
                let orientation = orientations
                    .get(&layup.reference_orientation)
                    .copied()
                    .ok_or_else(|| {
                        PropertyRealizationError::MissingDefinition(display_id(
                            &layup.reference_orientation,
                        ))
                    })?;
                mark_matching_layup_orientation(
                    &orientation_assignments,
                    layup,
                    &face.provenance,
                    &mut matched_orientation_assignments,
                    format!("boundary face {}", face.face_id),
                )?;
                matched_layup_assignments.insert(assignment_index);
                used_layups.insert((*layup_id).clone());
                (
                    display_id(layup_id),
                    formulation_region_id(target),
                    Some(orientation),
                )
            };
        let entity_label = format!("boundary face {}", face.face_id);
        for (triangle_index, triangle) in face_triangles(&face.node_ids, &entity_label)?
            .into_iter()
            .enumerate()
        {
            let node_ids = [
                structural_node(mesh, triangle[0], &mut topology.nodes, &mut node_ids)?,
                structural_node(mesh, triangle[1], &mut topology.nodes, &mut node_ids)?,
                structural_node(mesh, triangle[2], &mut topology.nodes, &mut node_ids)?,
            ];
            let points = [
                mesh_node(mesh, triangle[0])?
                    .coordinates_m
                    .canonical_value(),
                mesh_node(mesh, triangle[1])?
                    .coordinates_m
                    .canonical_value(),
                mesh_node(mesh, triangle[2])?
                    .coordinates_m
                    .canonical_value(),
            ];
            let centroid = centroid(points);
            let first_edge = subtract(points[1], points[0]);
            let face_normal = cross(first_edge, subtract(points[2], points[0]));
            let triangle_label = format!("{entity_label} triangle {triangle_index}");
            let reference_axis = orientation_axis(
                orientation,
                centroid,
                first_edge,
                face_normal,
                &triangle_label,
                FormulationOrientationRole::Shell,
            )?;
            topology.elements.push(StructuralElement {
                element_id: format!("{MESH_FACE_ELEMENT}{}:{triangle_index}", face.face_id),
                region_id: region_id.clone(),
                kind: StructuralElementKind::Shell(ShellElementModel {
                    node_ids,
                    section_id: section_id.clone(),
                    reference_axis,
                }),
            });
        }
    }

    reject_unmatched(&section_assignments, &matched_section_assignments)?;
    reject_unmatched(&layup_assignments, &matched_layup_assignments)?;
    reject_unmatched(&orientation_assignments, &matched_orientation_assignments)?;
    for id in used_sections {
        match sections[&id] {
            AuthoredSectionDefinition::HomogeneousShell(value) => {
                topology.shell_sections.push(ShellSectionModel::Homogeneous(
                    HomogeneousShellSectionModel {
                        section_id: display_id(&id),
                        thickness_m: runmat_types::physical::Length::new(
                            value.thickness_m.canonical_value(),
                        ),
                        reference_surface: value.reference_surface,
                        shear_correction: value.shear_correction,
                    },
                ));
            }
            value => topology.beam_sections.push(beam_section(&id, value)),
        }
    }
    for id in used_layups {
        topology
            .shell_sections
            .push(ShellSectionModel::Laminate(laminate_section(
                &id,
                layups[&id],
            )?));
    }
    Ok(topology)
}

fn inventory<'a, T>(
    values: impl Iterator<Item = (&'a AuthoredPropertyDefinitionRef, &'a T)>,
) -> Result<BTreeMap<AuthoredPropertyDefinitionRef, &'a T>, PropertyRealizationError> {
    let mut result = BTreeMap::new();
    for (id, value) in values {
        if result.insert(id.clone(), value).is_some() {
            return Err(PropertyRealizationError::DuplicateDefinition(display_id(
                id,
            )));
        }
    }
    Ok(result)
}

fn target_matches(
    target: &PropertyRegionTarget,
    provenance: &[runmat_geometry_core::PersistentEntityId],
) -> bool {
    match target.scope() {
        PropertyRegionScope::All => true,
        PropertyRegionScope::Region(selection) => provenance
            .iter()
            .any(|entity| selection.matches_persistent_entity(entity)),
    }
}

fn same_formulation_role(left: &PropertyRegionTarget, right: &PropertyRegionTarget) -> bool {
    matches!(
        (left, right),
        (PropertyRegionTarget::Beam(_), PropertyRegionTarget::Beam(_))
            | (
                PropertyRegionTarget::Shell(_),
                PropertyRegionTarget::Shell(_)
            )
            | (
                PropertyRegionTarget::Solid(_),
                PropertyRegionTarget::Solid(_)
            )
            | (PropertyRegionTarget::Cell(_), PropertyRegionTarget::Cell(_))
    )
}

fn matching_orientation<'a>(
    assignments: &'a [(&AuthoredPropertyDefinitionRef, &PropertyRegionTarget)],
    definitions: &BTreeMap<AuthoredPropertyDefinitionRef, &'a AuthoredOrientationDefinition>,
    section_target: &PropertyRegionTarget,
    provenance: &[runmat_geometry_core::PersistentEntityId],
    matched: &mut BTreeSet<usize>,
    entity: String,
) -> Result<Option<&'a AuthoredOrientationDefinition>, PropertyRealizationError> {
    let matches = assignments
        .iter()
        .enumerate()
        .filter(|(_, (_, target))| {
            same_formulation_role(target, section_target) && target_matches(target, provenance)
        })
        .collect::<Vec<_>>();
    if matches.len() > 1 {
        return Err(PropertyRealizationError::OrientationOverlap {
            entity,
            count: matches.len(),
        });
    }
    let Some((index, (id, _))) = matches.first().copied() else {
        return Ok(None);
    };
    matched.insert(index);
    definitions
        .get(id)
        .copied()
        .map(Some)
        .ok_or_else(|| PropertyRealizationError::MissingDefinition(display_id(id)))
}

fn mark_matching_layup_orientation(
    assignments: &[(&AuthoredPropertyDefinitionRef, &PropertyRegionTarget)],
    layup: &AuthoredLayupDefinition,
    provenance: &[runmat_geometry_core::PersistentEntityId],
    matched: &mut BTreeSet<usize>,
    entity: String,
) -> Result<(), PropertyRealizationError> {
    let matches = assignments
        .iter()
        .enumerate()
        .filter(|(_, (_, target))| {
            matches!(target, PropertyRegionTarget::Shell(_)) && target_matches(target, provenance)
        })
        .collect::<Vec<_>>();
    if matches.len() > 1 {
        return Err(PropertyRealizationError::OrientationOverlap {
            entity,
            count: matches.len(),
        });
    }
    let Some((index, (assigned, _))) = matches.first().copied() else {
        return Ok(());
    };
    if *assigned != &layup.reference_orientation {
        return Err(PropertyRealizationError::LaminateOrientationConflict {
            entity,
            assigned: display_id(assigned),
            required: display_id(&layup.reference_orientation),
        });
    }
    matched.insert(index);
    Ok(())
}

fn reject_unmatched<T>(
    assignments: &[(&AuthoredPropertyDefinitionRef, &T)],
    matched: &BTreeSet<usize>,
) -> Result<(), PropertyRealizationError> {
    if let Some((_, (id, _))) = assignments
        .iter()
        .enumerate()
        .find(|(index, _)| !matched.contains(index))
    {
        return Err(PropertyRealizationError::EmptyTarget(display_id(id)));
    }
    Ok(())
}

const MESH_EDGE_ELEMENT: &str = "mesh-edge:";
const MESH_FACE_ELEMENT: &str = "mesh-face:";

/// The CAD entities of the mesh edge or face that a beam or shell element was made from. `None`
/// for an element that the study states itself.
pub(crate) fn element_cad_entities<'a>(
    mesh: &'a SolverMeshArtifact,
    element_id: &str,
) -> Option<&'a [runmat_geometry_core::PersistentEntityId]> {
    let mesh_id = |prefix: &str| {
        let (id, _) = element_id.strip_prefix(prefix)?.split_once(':')?;
        id.parse::<u64>().ok()
    };
    let topology = &mesh.topology;
    if let Some(id) = mesh_id(MESH_EDGE_ELEMENT) {
        // Mesh edges and faces are in the order of their ids.
        let index = topology
            .boundary_edges
            .binary_search_by_key(&id, |edge| edge.edge_id)
            .ok()?;
        return Some(&topology.boundary_edges[index].provenance);
    }
    let id = mesh_id(MESH_FACE_ELEMENT)?;
    let index = topology
        .boundary_faces
        .binary_search_by_key(&id, |face| face.face_id)
        .ok()?;
    Some(&topology.boundary_faces[index].provenance)
}

fn formulation_region_id(target: &PropertyRegionTarget) -> String {
    target.selected_region_id().map_or_else(
        || {
            match target {
                PropertyRegionTarget::Beam(_) => "all_beams",
                PropertyRegionTarget::Shell(_) => "all_shells",
                PropertyRegionTarget::Solid(_) => "all_solids",
                PropertyRegionTarget::Cell(_) => "all_cells",
            }
            .to_owned()
        },
        str::to_owned,
    )
}

/// The Saint-Venant torsion modulus of a rectangle with sides `long >= short`: torque divided by
/// the largest shear stress, which acts at the middle of the long side. The corners carry none.
pub(super) fn rectangle_torsion_modulus(long: f64, short: f64) -> f64 {
    use std::f64::consts::PI;
    // The terms fall off as 1/n^5 and as exp(-n pi / 2) / n^2 or faster.
    let (mut stiffness, mut slope) = (0.0, 0.0);
    for n in (1..60).step_by(2).map(f64::from) {
        let argument = n * PI * long / (2.0 * short);
        stiffness += argument.tanh() / n.powi(5);
        slope += 1.0 / (n * n * argument.cosh());
    }
    let stiffness = (1.0 - 192.0 / PI.powi(5) * short / long * stiffness) / 3.0;
    let slope = 1.0 - 8.0 / PI.powi(2) * slope;
    stiffness / slope * long * short * short
}

pub(super) fn beam_section(
    id: &AuthoredPropertyDefinitionRef,
    value: &AuthoredSectionDefinition,
) -> BeamSectionModel {
    let (area, iy, iz, torsion, outer_y, outer_z, radius) = match value {
        AuthoredSectionDefinition::GeneralBeam(value) => (
            value.area_m2.canonical_value(),
            value.iy_m4.canonical_value(),
            value.iz_m4.canonical_value(),
            value.torsion_j_m4.canonical_value(),
            value.outer_fiber_y_m.canonical_value(),
            value.outer_fiber_z_m.canonical_value(),
            value.torsion_outer_radius_m.canonical_value(),
        ),
        AuthoredSectionDefinition::RectangularBeam(value) => {
            let (w, h) = (
                value.width_m.canonical_value(),
                value.height_m.canonical_value(),
            );
            let (a, b) = if w >= h { (w, h) } else { (h, w) };
            let torsion =
                a * b.powi(3) * (1.0 / 3.0 - 0.21 * b / a * (1.0 - b.powi(4) / (12.0 * a.powi(4))));
            (
                w * h,
                w * h.powi(3) / 12.0,
                h * w.powi(3) / 12.0,
                torsion,
                w / 2.0,
                h / 2.0,
                torsion / rectangle_torsion_modulus(a, b),
            )
        }
        AuthoredSectionDefinition::CircularBeam(value) => {
            let r = value.radius_m.canonical_value();
            (
                std::f64::consts::PI * r * r,
                std::f64::consts::PI * r.powi(4) / 4.0,
                std::f64::consts::PI * r.powi(4) / 4.0,
                std::f64::consts::PI * r.powi(4) / 2.0,
                r,
                r,
                r,
            )
        }
        AuthoredSectionDefinition::TubularBeam(value) => {
            let r4 = value.outer_radius_m.canonical_value().powi(4)
                - value.inner_radius_m.canonical_value().powi(4);
            (
                std::f64::consts::PI
                    * (value.outer_radius_m.canonical_value().powi(2)
                        - value.inner_radius_m.canonical_value().powi(2)),
                std::f64::consts::PI * r4 / 4.0,
                std::f64::consts::PI * r4 / 4.0,
                std::f64::consts::PI * r4 / 2.0,
                value.outer_radius_m.canonical_value(),
                value.outer_radius_m.canonical_value(),
                value.outer_radius_m.canonical_value(),
            )
        }
        AuthoredSectionDefinition::HomogeneousShell(_) => unreachable!(),
    };
    BeamSectionModel {
        section_id: display_id(id),
        area_m2: runmat_types::physical::Area::new(area),
        iy_m4: runmat_types::physical::SecondMomentOfArea::new(iy),
        iz_m4: runmat_types::physical::SecondMomentOfArea::new(iz),
        torsion_j_m4: runmat_types::physical::SecondMomentOfArea::new(torsion),
        outer_fiber_y_m: runmat_types::physical::Length::new(outer_y),
        outer_fiber_z_m: runmat_types::physical::Length::new(outer_z),
        torsion_outer_radius_m: runmat_types::physical::Length::new(radius),
    }
}

fn laminate_section(
    id: &AuthoredPropertyDefinitionRef,
    value: &AuthoredLayupDefinition,
) -> Result<LaminateShellSectionModel, PropertyRealizationError> {
    let plies = value
        .plies
        .iter()
        .map(|ply| {
            let AuthoredMaterialSource::Declaration(material) = &ply.material else {
                return Err(PropertyRealizationError::UnboundPlyMaterial {
                    layup: display_id(id),
                    ply: ply.ply_id.clone(),
                });
            };
            Ok(LaminatePlyModel {
                ply_id: ply.ply_id.clone(),
                material_id: material.qualified_id(),
                thickness_m: runmat_types::physical::Length::new(ply.thickness_m.canonical_value()),
                angle_rad: ply.angle_rad,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(LaminateShellSectionModel {
        section_id: display_id(id),
        reference_orientation_id: display_id(&value.reference_orientation),
        ply_order: value.ply_order,
        reference_surface: value.reference_surface,
        plies,
        shear_correction: value.shear_correction,
    })
}

fn display_id(id: &AuthoredPropertyDefinitionRef) -> String {
    format!("{}::{}::{}", id.module_path, id.model_id, id.property_id)
}

#[cfg(test)]
mod section_tests {
    use super::*;
    use runmat_analysis_core::{CircularBeamSection, RectangularBeamSection, TubularBeamSection};
    use runmat_types::physical::Length;

    fn torsion_stress_per_torque(section: AuthoredSectionDefinition) -> f64 {
        let id = AuthoredPropertyDefinitionRef {
            module_path: "frame.fea".into(),
            model_id: "frame".into(),
            property_id: section.id().into(),
        };
        let section = beam_section(&id, &section);
        section.torsion_outer_radius_m.canonical_value() / section.torsion_j_m4.canonical_value()
    }

    /// Timoshenko and Goodier, Theory of Elasticity: k2 = torque / (stress * long * short^2).
    #[test]
    fn rectangle_torsion_stress_matches_the_tabulated_factors() {
        for (ratio, k2) in [
            (1.0, 0.208),
            (1.5, 0.231),
            (2.0, 0.246),
            (4.0, 0.282),
            (10.0, 0.312),
        ] {
            let (long, short) = (0.01 * ratio, 0.01);
            for (width, height) in [(long, short), (short, long)] {
                let stress = torsion_stress_per_torque(AuthoredSectionDefinition::RectangularBeam(
                    RectangularBeamSection {
                        section_id: "bar".into(),
                        width_m: Length::new(width),
                        height_m: Length::new(height),
                    },
                ));
                let factor = 1.0 / (stress * long * short * short);
                assert!(
                    (factor - k2).abs() < 6.0e-4,
                    "{ratio}: {factor} against {k2}"
                );
            }
        }
    }

    #[test]
    fn round_sections_carry_the_torsion_stress_at_the_outer_radius() {
        let (outer, inner) = (0.05_f64, 0.04_f64);
        let round = torsion_stress_per_torque(AuthoredSectionDefinition::CircularBeam(
            CircularBeamSection {
                section_id: "bar".into(),
                radius_m: Length::new(outer),
            },
        ));
        let close = |value: f64, hand: f64| {
            assert!((value / hand - 1.0).abs() < 1.0e-14, "{value} {hand}");
        };
        close(round, 2.0 / (std::f64::consts::PI * outer.powi(3)));
        let tube =
            torsion_stress_per_torque(AuthoredSectionDefinition::TubularBeam(TubularBeamSection {
                section_id: "tube".into(),
                outer_radius_m: Length::new(outer),
                inner_radius_m: Length::new(inner),
            }));
        let j = std::f64::consts::PI * (outer.powi(4) - inner.powi(4)) / 2.0;
        close(tube, outer / j);
    }
}
