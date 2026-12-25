//! The two temperatures of a joint with a thermal resistance or conductance.
//!
//! Every node of such a joint has one temperature on each side. The temperature field holds the
//! first side's; a companion field holds the second side's there and agrees with it at every
//! other node. A study output that republishes the temperature field has the same companion.
//! Which bodies lie on the second side, and which fields have a companion, is saved with the
//! run's surface ([`AnalysisSecondSide`]). A cell, and a surface triangle drawn as part of a
//! body, reads the side of its own body. A value asked of the shared face itself is the first
//! side's, as in a study output over that face. A run that saved no second side has one value
//! per node.
use super::contracts::{AnalysisRenderTriangleRange, AnalysisSecondSide, AnalysisTwoSidedField};
use super::AnalysisRenderTopology;
use runmat_analysis_core::AnalysisField;
use runmat_analysis_fea::results::field::{RecoveredFieldSample, RecoveredFieldSupport};
use runmat_analysis_fea::results::observation::ObservationResult;
use runmat_meshing_core::{PersistentEntityId, SolverMeshArtifact};

/// Each solved temperature field and the field with its second side, up to the state's suffix.
/// A coupled run names its last state plainly and earlier ones `.time.<n>`; a conduction run
/// numbers every state.
const COMPANIONS: [(&str, &str); 2] = [
    ("cht.temperature", "cht.interface_second_side_temperature"),
    (
        "thermal.temperature",
        "thermal.interface_second_side_temperature",
    ),
];

/// The temperature field to show for `field_id`: a companion holds one side of its temperature
/// field and is not shown on its own; any other field is shown as itself.
pub fn shown_field_id(field_id: &str) -> std::borrow::Cow<'_, str> {
    COMPANIONS
        .iter()
        .find_map(|(first, second)| {
            let state = field_id.strip_prefix(second)?;
            (state.is_empty() || state.starts_with('.')).then(|| format!("{first}{state}").into())
        })
        .unwrap_or(field_id.into())
}

/// A solved field as its run publishes it, with what its definition says of it.
pub(super) struct SolvedField<'a> {
    pub field: &'a AnalysisField,
    /// The id study outputs name as their source; the run may publish a state under another.
    pub source_id: &'a str,
    pub sample: RecoveredFieldSample,
    /// Whether it holds the values on the second side of the run's joints.
    pub second_side: bool,
}

/// The fields with a value on each side of the run's joints: every solved field that has a
/// companion of the same quantity, location and state, and every study output that republishes
/// one. Such an output is defined by its source: it reads that field, in the same state, at
/// every one of its nodes, unprojected.
pub(super) fn two_sided_fields(
    solved: &[SolvedField<'_>],
    observations: &[ObservationResult],
) -> Vec<AnalysisTwoSidedField> {
    let mut fields = Vec::new();
    for first in solved.iter().filter(|field| !field.second_side) {
        let layout = &first.field.layout;
        let Some(second) = solved.iter().find(|field| {
            field.second_side
                && field.sample == first.sample
                && field.field.layout.quantity == layout.quantity
                && field.field.layout.location == layout.location
        }) else {
            continue;
        };
        let outputs = observations
            .iter()
            .filter(|output| republishes(output, first))
            .map(|output| &output.field.field_id);
        for field_id in std::iter::once(&first.field.field_id).chain(outputs) {
            fields.push(AnalysisTwoSidedField {
                field_id: field_id.clone(),
                second_side_field_id: second.field.field_id.clone(),
            });
        }
    }
    fields
}

fn republishes(output: &ObservationResult, solved: &SolvedField<'_>) -> bool {
    let layout = &solved.field.layout;
    output.source_field_id.as_deref() == Some(solved.source_id)
        && output.sample == solved.sample
        && output.quantity == layout.quantity
        && output.location == layout.location
        && output.value_shape == layout.value_shape
        && output.complex_representation == layout.representation
        && layout.statistic.is_none()
        // The entities of an output are distinct, so as many as the field has are all of them.
        && Some(&output.entities.len()) == solved.field.shape.first()
        // The definition decides; stored values that differ from it are never given a side.
        && output.field.as_host_f64().is_some()
        && output.field.as_host_f64() == solved.field.as_host_f64()
}

impl AnalysisSecondSide {
    /// The field with the second side's values of `field_id`, when it has one.
    pub(super) fn companion_of(&self, field_id: &str) -> Option<&str> {
        self.fields
            .iter()
            .find(|field| field.field_id == field_id)
            .map(|field| field.second_side_field_id.as_str())
    }
}

/// What a cell reads: the second side's values when its body lies there, else the first's.
pub(super) fn seen_by<'a, T>(first: &'a T, second: Option<&'a T>, on_second_side: bool) -> &'a T {
    match second {
        Some(second) if on_second_side => second,
        _ => first,
    }
}

/// The second side the saved run `run_id` recorded, without its triangles.
pub(super) fn of_run(run_id: &str) -> Result<Option<AnalysisSecondSide>, String> {
    Ok(
        super::storage::load_render_tile_index(run_id)?.and_then(|index| {
            index
                .meshes
                .into_iter()
                .find_map(|mesh| mesh.second_side)
                .map(|side| AnalysisSecondSide {
                    triangles: Vec::new(),
                    ..side
                })
        }),
    )
}

/// Whether each volume element of `mesh` lies on the second side, in solver order.
pub(super) fn elements(mesh: &SolverMeshArtifact, bodies: &[PersistentEntityId]) -> Vec<bool> {
    mesh.topology
        .volume_elements
        .iter()
        .map(|element| bodies.contains(&element.region_id))
        .collect()
}

impl AnalysisSecondSide {
    /// Whether the surface triangle `triangle` reads the second side.
    pub(super) fn holds_triangle(&self, triangle: usize) -> bool {
        let after = self
            .triangles
            .partition_point(|range| range.start as usize <= triangle);
        after > 0 && {
            let range = &self.triangles[after - 1];
            triangle - (range.start as usize) < range.count as usize
        }
    }

    fn new(
        bodies: &[PersistentEntityId],
        fields: &[AnalysisTwoSidedField],
        marks: impl Iterator<Item = bool>,
    ) -> Self {
        let mut triangles = Vec::<AnalysisRenderTriangleRange>::new();
        for (triangle, _) in marks.enumerate().filter(|(_, marked)| *marked) {
            let start = triangle as u32;
            match triangles.last_mut() {
                Some(range) if range.start + range.count == start => range.count += 1,
                _ => triangles.push(AnalysisRenderTriangleRange { start, count: 1 }),
            }
        }
        Self {
            bodies: bodies.to_vec(),
            fields: fields.to_vec(),
            triangles,
        }
    }

    /// The same side on a tile whose triangle `i` is triangle `source[i]` of the whole surface.
    pub(super) fn on_tile(&self, source: &[u32]) -> Self {
        Self::new(
            &self.bodies,
            &self.fields,
            source
                .iter()
                .map(|&triangle| self.holds_triangle(triangle as usize)),
        )
    }
}

/// The boundary surface of a run on `mesh`. When one of the `supports` its fields were solved
/// with gives the bodies on the second side of its joints, the surface records them with the
/// run's two-sided `fields`.
pub(super) fn surface_with_sides<'a>(
    mesh: &SolverMeshArtifact,
    supports: impl IntoIterator<Item = &'a RecoveredFieldSupport>,
    fields: Vec<AnalysisTwoSidedField>,
) -> Option<AnalysisRenderTopology> {
    let mut topology = super::render_topology_from_solver_mesh(Some(mesh))?;
    for support in supports {
        if let RecoveredFieldSupport::InterfaceSide { regions, .. } = support {
            attach(&mut topology, mesh, regions, &fields);
            break;
        }
    }
    Some(topology)
}

/// Record on `topology`, drawn from `mesh`, that `bodies` lie on the second side, where
/// `fields` have values of their own.
pub(super) fn attach(
    topology: &mut AnalysisRenderTopology,
    mesh: &SolverMeshArtifact,
    bodies: &[PersistentEntityId],
    fields: &[AnalysisTwoSidedField],
) {
    let on_second_side = elements(mesh, bodies);
    if let [surface] = topology.meshes.as_mut_slice() {
        let owners = surface.triangle_volume_element_indices.iter();
        let marks = owners.map(|owner| owner.is_some_and(|element| on_second_side[element]));
        surface.second_side = Some(AnalysisSecondSide::new(bodies, fields, marks));
    }
}

#[cfg(test)]
mod tests;
