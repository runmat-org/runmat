//! Classification of the conformal faces that join the fluid and the structure.

use super::{structure::ElasticStructure, FluidStructureError};
use crate::topology::{AnalysisProjection, FiniteVolumeTopology};
use runmat_analysis_core::{AnalysisInterfaceKind, AnalysisModel, FluidConstraintKind};
use runmat_meshing_core::BoundaryFaceRole;

/// Conformal fluid–solid faces by role, in reference projection boundary-face order.
pub(super) struct FluidSolidFaces {
    /// Faces of the declared fluid–structure interfaces: coupled.
    pub(super) coupled: Vec<usize>,
    /// Faces with a fluid wall condition and no interface: rigid, uncoupled walls.
    pub(super) rigid: Vec<usize>,
}

/// Classifies every conformal face joining the fluid and the structure with the shared
/// admission rule ([`crate::admission::classify_fluid_solid_face`]), which `runmat check`
/// applies to the CAD's shared faces. Each declared interface must select only fluid–solid
/// faces, and at least one.
pub(super) fn fluid_solid_faces(
    model: &AnalysisModel,
    projection: &AnalysisProjection,
    fluid: &FiniteVolumeTopology,
    structure: &ElasticStructure,
) -> Result<FluidSolidFaces, FluidStructureError> {
    let mut fluid_element = vec![false; projection.elements.len()];
    for cell in &fluid.cells {
        fluid_element[cell.source_element_index] = true;
    }
    let mut solid_element = vec![false; projection.elements.len()];
    for &e in &structure.elements {
        solid_element[e] = true;
    }
    let selects = |target: &runmat_analysis_core::RegionTarget, index: usize| {
        projection.boundary_faces[index]
            .provenance
            .iter()
            .any(|entity| target.matches_persistent_entity(entity))
    };
    let joins = |index: usize| {
        let f = &projection.boundary_faces[index];
        f.role == BoundaryFaceRole::ConformalInterface
            && f.adjacent_element_indices.iter().any(|&e| fluid_element[e])
            && f.adjacent_element_indices.iter().any(|&e| solid_element[e])
    };
    let mut interfaces = Vec::new();
    for interface in &model.interfaces {
        let AnalysisInterfaceKind::FluidStructure(_) = &interface.kind else {
            return Err(FluidStructureError::Unsupported(
                "non-fluid–structure interface in a fluid–structure study",
            ));
        };
        let mut selected = 0;
        for index in 0..projection.boundary_faces.len() {
            if !selects(&interface.primary, index) && !selects(&interface.secondary, index) {
                continue;
            }
            let f = &projection.boundary_faces[index];
            if f.adjacent_element_indices.len() != 2 || !joins(index) {
                return Err(FluidStructureError::InvalidDetail(format!(
                    "interface `{}` selects a face that does not join the fluid and the structure",
                    interface.interface_id
                )));
            }
            selected += 1;
        }
        if selected == 0 {
            return Err(FluidStructureError::InvalidDetail(format!(
                "interface `{}` selects no conformal fluid–structure face",
                interface.interface_id
            )));
        }
        interfaces.push(interface);
    }
    let walls = model
        .constraints
        .iter()
        .filter_map(|c| match c {
            runmat_analysis_core::AnalysisConstraint::Fluid(c)
                if crate::admission::is_fluid_wall(&c.kind) =>
            {
                fluid_wall_target(&c.kind).map(|target| (c.constraint_id.as_str(), target))
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    let mut faces = FluidSolidFaces {
        coupled: Vec::new(),
        rigid: Vec::new(),
    };
    for index in 0..projection.boundary_faces.len() {
        if !joins(index) {
            continue;
        }
        let coupling = interfaces
            .iter()
            .filter(|i| selects(&i.primary, index) || selects(&i.secondary, index))
            .map(|i| i.interface_id.as_str())
            .collect::<Vec<_>>();
        let wall = walls
            .iter()
            .filter(|(_, target)| selects(target, index))
            .map(|(id, _)| *id)
            .collect::<Vec<_>>();
        let face = &projection.boundary_faces[index];
        let label = format!(
            "{} at ({:.6e}, {:.6e}, {:.6e}) m",
            face.provenance
                .iter()
                .find(|e| e.kind == runmat_meshing_core::PersistentEntityKind::Face)
                .map(|e| format!("on CAD face `{}`", e.source_topology_id))
                .unwrap_or_else(|| "on the mesh".into()),
            face.centroid_m[0],
            face.centroid_m[1],
            face.centroid_m[2]
        );
        match crate::admission::classify_fluid_solid_face(&label, &coupling, &wall)? {
            crate::admission::FluidSolidFaceRole::Coupled => faces.coupled.push(index),
            crate::admission::FluidSolidFaceRole::RigidWall => faces.rigid.push(index),
        }
    }
    Ok(faces)
}

fn fluid_wall_target(kind: &FluidConstraintKind) -> Option<&runmat_analysis_core::RegionTarget> {
    match kind {
        FluidConstraintKind::NoSlipWall { target }
        | FluidConstraintKind::SlipWall { target }
        | FluidConstraintKind::MovingWall { target, .. } => Some(target),
        _ => None,
    }
}
