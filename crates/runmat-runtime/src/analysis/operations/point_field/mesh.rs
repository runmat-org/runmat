//! The run's solver mesh as point probes and extrema read it.
use super::*;

/// The run's solver mesh: node positions and each volume element's node indices, solver order.
pub(in crate::analysis::operations) struct PointMesh {
    pub artifact: runmat_meshing_core::SolverMeshArtifact,
    pub nodes: Vec<[f64; 3]>,
    pub elements: Vec<Vec<usize>>,
}

impl PointMesh {
    pub fn load(path: Option<&str>) -> Result<Self, PointError> {
        let path = path.ok_or_else(|| {
            PointError::input(
                "MESH_REQUIRED",
                "the saved run record does not name its solver mesh; pass the run's \
                 solver_mesh_artifact_path from its study run data",
            )
        })?;
        let artifact = crate::analysis::solver_mesh_artifact::load_solver_mesh_artifact(
            std::path::Path::new(path),
        )
        .map_err(|error| {
            PointError::input(
                "MESH_UNAVAILABLE",
                format!("the run's solver mesh could not be read: {error}"),
            )
            .with("solver_mesh_artifact_path", path)
        })?;
        let index_by_id = artifact
            .topology
            .nodes
            .iter()
            .enumerate()
            .map(|(index, node)| (node.node_id, index))
            .collect::<HashMap<_, _>>();
        let nodes = artifact
            .topology
            .nodes
            .iter()
            .map(|node| node.coordinates_m.canonical_value())
            .collect();
        let elements = artifact
            .topology
            .volume_elements
            .iter()
            .map(|element| {
                if !matches!(element.node_ids.len(), 4 | 10) {
                    return Err(PointError::input(
                        "MESH_UNSUPPORTED",
                        format!(
                            "volume element {} has {} nodes; point reads take Tet4 and Tet10 elements",
                            element.element_id,
                            element.node_ids.len()
                        ),
                    ));
                }
                element
                    .node_ids
                    .iter()
                    .map(|id| {
                        index_by_id.get(id).copied().ok_or_else(|| {
                            PointError::input(
                                "MESH_UNAVAILABLE",
                                format!("volume element {} names a missing node", element.element_id),
                            )
                        })
                    })
                    .collect()
            })
            .collect::<Result<Vec<Vec<usize>>, _>>()?;
        Ok(Self {
            artifact,
            nodes,
            elements,
        })
    }

    /// Value sets per element of an element or integration-point field, checked against the
    /// mesh; a nodal field must hold one value set per node.
    pub fn values_per_entity(&self, field: &SelectedField) -> Result<usize, PointError> {
        let mismatch = |expected: String| {
            PointError::input(
                "MESH_MISMATCH",
                format!(
                    "field '{}' has {} value sets, but the solver mesh has {expected}",
                    field.field_id, field.entity_count
                ),
            )
            .with("requested_field", &field.field_id)
        };
        match field.location {
            AnalysisFieldLocation::Node if field.entity_count == self.nodes.len() => Ok(1),
            AnalysisFieldLocation::Node => Err(mismatch(format!("{} nodes", self.nodes.len()))),
            _ => {
                let elements = self.elements.len();
                if elements > 0
                    && field.entity_count > 0
                    && field.entity_count.is_multiple_of(elements)
                {
                    Ok(field.entity_count / elements)
                } else {
                    Err(mismatch(format!("{elements} volume elements")))
                }
            }
        }
    }

    /// Whether each volume element reads the second side of `field`; `None` for a field with one
    /// value per node.
    pub fn second_side_elements(&self, field: &SelectedField) -> Option<Vec<bool>> {
        let side = field.second_side.as_ref()?;
        Some(second_side::elements(&self.artifact, &side.bodies))
    }

    pub fn corner_centroid(&self, element: usize) -> [f64; 3] {
        let corners = &self.elements[element][..4];
        let mut sum = [0.0; 3];
        for &node in corners {
            for (axis, total) in sum.iter_mut().enumerate() {
                *total += self.nodes[node][axis];
            }
        }
        sum.map(|total| total / 4.0)
    }
}
