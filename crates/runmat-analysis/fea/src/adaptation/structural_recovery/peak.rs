//! Agreement of one published stress, such as a peak, with the recovered stress around it.
use std::collections::HashMap;

use super::*;
use crate::contracts::FEA_FIELD_STRUCTURAL_NODAL_VON_MISES;
use crate::contracts::FEA_FIELD_STRUCTURAL_VON_MISES;
use crate::results::observation::ObservationEntity;

type Tensor = [f64; STRESS_COMPONENT_COUNT];

/// How far the stress of the element at `entity` is from the recovered stress there, as a
/// fraction of the von Mises `value` read at it.
///
/// The recovered stress is the one [`estimate_structural_recovery_error`] compares against: each
/// element's own stress at its corners, averaged with volume weights over the elements of the
/// same region that share the corner, then interpolated linearly. The difference is the root
/// mean square, over the element's four integration points, of the von Mises norm of the
/// difference tensor. A stress that varies linearly gives zero on a quadratic mesh, however
/// steep it is. At a singular corner both stresses scale together, so the ratio does not fall
/// as the mesh is refined.
///
/// At a node the element is the one, among those that share the node, with the largest
/// difference. Averages never cross a region boundary, where stress may jump.
///
/// `None` when the check does not apply: `source_field_id` is not a solid von Mises field,
/// `value` is not the positive value of that field at `entity` (a mean, for example), or the run
/// holds no integration-point stress for this mesh.
///
/// The cost is one pass over the element connectivity and a small neighbourhood of tensors.
pub fn stress_recovery_difference(
    artifact: &SolverMeshArtifact,
    fields: &[AnalysisField],
    source_field_id: &str,
    entity: &ObservationEntity,
    value: f64,
) -> Option<f64> {
    if !(value.is_finite() && value > 0.0) {
        return None;
    }
    let elements = &artifact.topology.volume_elements;
    let stress = fields
        .iter()
        .find(|field| field.field_id == FEA_FIELD_STRUCTURAL_INTEGRATION_POINT_STRESS)?;
    if stress.shape
        != [
            elements.len() * INTEGRATION_POINT_COUNT,
            STRESS_COMPONENT_COUNT,
        ]
    {
        return None;
    }
    let stress = stress.as_host_f64()?;
    let picked = |index: usize| {
        fields
            .iter()
            .find(|field| field.field_id == source_field_id)?
            .as_host_f64()?
            .get(index)
            .filter(|read| **read == value)
    };
    let candidates = match entity {
        ObservationEntity::Element(identity)
            if source_field_id == FEA_FIELD_STRUCTURAL_VON_MISES =>
        {
            let index = elements
                .iter()
                .position(|element| element.stable_identity == *identity)?;
            picked(index)?;
            vec![index]
        }
        ObservationEntity::Node(identity)
            if source_field_id == FEA_FIELD_STRUCTURAL_NODAL_VON_MISES =>
        {
            let nodes = &artifact.topology.nodes;
            let index = nodes
                .iter()
                .position(|node| node.stable_identity == *identity)?;
            picked(index)?;
            let node = nodes[index].node_id;
            (0..elements.len())
                .filter(|index| elements[*index].node_ids.contains(&node))
                .collect()
        }
        _ => return None,
    };
    let neighbourhood = Neighbourhood::gather(artifact, stress, &candidates)?;
    candidates
        .into_iter()
        .map(|index| neighbourhood.difference(&elements[index], samples(stress, index)))
        .collect::<Option<Vec<_>>>()?
        .into_iter()
        .reduce(f64::max)
        .map(|difference| difference / value)
        .filter(|difference| difference.is_finite())
}

/// Volume-weighted corner stress sums of the elements around the peak, by region and node.
struct Neighbourhood<'a> {
    corners: HashMap<(u64, &'a PersistentEntityId), (Tensor, f64)>,
}

impl<'a> Neighbourhood<'a> {
    fn gather(
        artifact: &'a SolverMeshArtifact,
        stress: &[f64],
        candidates: &[usize],
    ) -> Option<Self> {
        let elements = &artifact.topology.volume_elements;
        let mut corners = HashMap::new();
        for index in candidates {
            let element = &elements[*index];
            for node in element.node_ids.get(..4)? {
                corners.insert((*node, &element.region_id), ([0.0; 6], 0.0));
            }
        }
        // The peak's corners are few, so the pass over the whole mesh compares node ids only.
        let mut wanted = corners.keys().map(|(node, _)| *node).collect::<Vec<_>>();
        wanted.sort_unstable();
        let around = (0..elements.len())
            .filter(|index| {
                elements[*index]
                    .node_ids
                    .iter()
                    .take(4)
                    .any(|node| wanted.binary_search(node).is_ok())
            })
            .collect::<Vec<_>>();
        let mut needed = around
            .iter()
            .flat_map(|index| elements[*index].node_ids.iter().copied())
            .collect::<Vec<_>>();
        needed.sort_unstable();
        needed.dedup();
        let coordinates = artifact
            .topology
            .nodes
            .iter()
            .filter(|node| needed.binary_search(&node.node_id).is_ok())
            .map(|node| (node.node_id, node.coordinates_m.canonical_value()))
            .collect::<BTreeMap<_, _>>();
        for index in around {
            let element = &elements[index];
            let volume = tetrahedron_volume(element, &coordinates).ok()?;
            let own = corner_stress(element.order, samples(stress, index));
            for (node, tensor) in element.node_ids.iter().zip(own) {
                if let Some((sum, weight)) = corners.get_mut(&(*node, &element.region_id)) {
                    for (sum, value) in sum.iter_mut().zip(tensor) {
                        *sum += volume * value;
                    }
                    *weight += volume;
                }
            }
        }
        Some(Self { corners })
    }

    /// Root mean square over the element's integration points of the von Mises norm of its own
    /// stress less the recovered stress.
    fn difference(
        &self,
        element: &'a runmat_meshing_core::SolverVolumeElement,
        samples: [Tensor; INTEGRATION_POINT_COUNT],
    ) -> Option<f64> {
        let mut recovered = [[0.0; STRESS_COMPONENT_COUNT]; 4];
        for (value, node) in recovered.iter_mut().zip(&element.node_ids) {
            let (sum, weight) = self.corners.get(&(*node, &element.region_id))?;
            *value = sum.map(|sum| sum / weight);
        }
        let mean_square = QUADRATURE
            .iter()
            .zip(samples)
            .map(|(barycentric, sample)| {
                von_mises_squared(std::array::from_fn(|component| {
                    sample[component]
                        - (0..4)
                            .map(|corner| barycentric[corner] * recovered[corner][component])
                            .sum::<f64>()
                }))
            })
            .sum::<f64>()
            / INTEGRATION_POINT_COUNT as f64;
        Some(mean_square.sqrt())
    }
}

fn samples(stress: &[f64], element: usize) -> [Tensor; INTEGRATION_POINT_COUNT] {
    let offset = element * INTEGRATION_POINT_COUNT * STRESS_COMPONENT_COUNT;
    std::array::from_fn(|point| {
        std::array::from_fn(|component| stress[offset + point * STRESS_COMPONENT_COUNT + component])
    })
}

fn corner_stress(order: ElementOrder, samples: [Tensor; INTEGRATION_POINT_COUNT]) -> [Tensor; 4] {
    match order {
        // Constant-strain element: every sample carries the element's stress.
        ElementOrder::Tet4 => samples,
        ElementOrder::Tet10 => {
            let nodal = extrapolate_quadrature_to_nodes(samples);
            std::array::from_fn(|corner| nodal[corner])
        }
    }
}

fn von_mises_squared([a, b, c, d, e, f]: Tensor) -> f64 {
    0.5 * ((a - b).powi(2) + (b - c).powi(2) + (c - a).powi(2)) + 3.0 * (d * d + e * e + f * f)
}
