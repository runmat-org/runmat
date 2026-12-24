//! Face non-orthogonality repair after shape convergence, for meshes that ask for a cap
//! (`DelaunayVolumeQualityOptions::maximum_non_orthogonality_degrees`, set by finite-volume
//! studies).
//!
//! The repair keeps the converged connectivity and relocates interior vertices of faces over the
//! cap, worst face first, each to the position that lowers the worst face angle of its star. Every
//! move keeps each star cell's orientation, the dihedral floor and the vertex's longest incident
//! edge. The relocated mesh then gets a complete quality evaluation: a cell that would break a
//! size or shape bound reverts its relocated vertices, and the neighbours that would then leave a
//! cell inside out, so the published mesh satisfies every bound shape convergence admitted.
//! Vertices only ever go back after the sweeps. If the relocated cells still do not form a valid
//! mesh, the converged mesh is returned. Each kept move is recorded as a relocation in the mutation
//! log, so identity replay validates the result as it validates any sliver relocation.
//!
//! Without a cap the converged mesh is returned untouched.
use std::collections::BTreeSet;

use runmat_meshing_core::{MeshingCancellationSignal, StableDigest};
use runmat_meshing_size::metric::MetricFieldRequest;

use super::quality_convergence::ConvergedVolumeQuality;
use super::{
    error, quality_error, DelaunayVolumeMeshError, DelaunayVolumeMeshErrorKind,
    DelaunayVolumeMeshOptions, DelaunayVolumeMeshStage, DelaunayVolumeQualityMutation,
};
use crate::cdt::topology::{
    build_delaunay_volume_topology_with_regions, DelaunayTopologyErrorKind, DelaunayTopologyOptions,
};
use crate::cdt::{
    DelaunayVolumeNode, DelaunayVolumeSliverMutation, DelaunayVolumeSliverRelocation,
    DelaunayVolumeTopology,
};

mod search;
use search::RepairMesh;

/// Relocation sweeps over the faces still over the cap. Each sweep visits each candidate vertex
/// once; later sweeps catch faces whose neighbours moved.
const MAXIMUM_SWEEPS: usize = 8;
/// Rounds of evaluate-and-revert before the repair gives up and keeps the converged mesh.
const MAXIMUM_COMMIT_ROUNDS: usize = 8;

pub(super) fn repair_non_orthogonality(
    converged: ConvergedVolumeQuality,
    metric_request: &MetricFieldRequest,
    fixed_node_identities: &[StableDigest],
    options: DelaunayVolumeMeshOptions,
    cancellation: &dyn MeshingCancellationSignal,
) -> Result<ConvergedVolumeQuality, DelaunayVolumeMeshError> {
    let Some(cap) = options.quality.maximum_non_orthogonality_degrees else {
        return Ok(converged);
    };
    let topology = &converged.topology;
    let mut mesh = RepairMesh::new(
        topology
            .tetrahedra
            .iter()
            .map(|cell| cell.vertex_indices)
            .collect(),
        topology
            .tetrahedra
            .iter()
            .map(|cell| cell.neighbors)
            .collect(),
        topology
            .nodes
            .iter()
            .map(|node| node.coordinates_m.canonical_value())
            .collect(),
    );
    let movable = movable_vertices(&converged, &mesh, fixed_node_identities);
    let original = mesh.points.clone();
    let before = mesh.faces_over(cap).len();
    let mut sweeps = 0;
    for _ in 0..MAXIMUM_SWEEPS {
        if cancellation.is_cancelled() {
            return Err(cancelled());
        }
        let mut faces = mesh.faces_over(cap);
        if faces.is_empty() {
            break;
        }
        faces.sort_by(|left, right| right.0.total_cmp(&left.0).then(left.1.cmp(&right.1)));
        let mut visited = BTreeSet::new();
        let mut moved = 0_usize;
        for (_, vertices) in faces {
            for vertex in vertices {
                if movable[vertex as usize]
                    && visited.insert(vertex)
                    && mesh.relax_vertex(vertex, cap, options.quality.minimum_dihedral_degrees)
                {
                    moved += 1;
                }
            }
        }
        sweeps += 1;
        if moved == 0 {
            break;
        }
    }
    let mut result = converged;
    for round in 0..MAXIMUM_COMMIT_ROUNDS {
        let moved = (0..mesh.points.len())
            .filter(|index| mesh.points[*index] != original[*index])
            .collect::<Vec<_>>();
        if moved.is_empty() {
            tracing::info!(
                cap,
                sweeps,
                faces_over_cap = before,
                "non-orthogonality repair moved no vertex"
            );
            return Ok(result);
        }
        let Some((topology, mutations)) = valid_relocation(
            &result.topology,
            &mesh,
            &moved,
            options.sliver.insertion.topology,
            cancellation,
        )?
        else {
            return Ok(result);
        };
        let quality =
            crate::cdt::volume_quality::evaluate_delaunay_volume_quality_from_admitted_input(
                &topology,
                metric_request,
                &result.provenance,
                options.quality,
                cancellation,
            )
            .map_err(quality_error)?;
        let violating = quality
            .tetrahedra
            .iter()
            .filter(|cell| cell.requires_refinement() || cell.requires_optimization())
            .flat_map(|cell| cell.node_identities)
            .collect::<BTreeSet<_>>();
        if violating.is_empty() && quality.worst_refinement_tetrahedron.is_none() {
            tracing::info!(
                cap,
                sweeps,
                commit_rounds = round + 1,
                relocated_vertices = moved.len(),
                faces_over_cap_before = before,
                faces_over_cap_after = mesh.faces_over(cap).len(),
                "non-orthogonality repair"
            );
            result.topology = topology;
            result.quality = quality;
            result.quality_mutations.extend(
                mutations
                    .into_iter()
                    .map(DelaunayVolumeQualityMutation::Optimized),
            );
            return Ok(result);
        }
        // Move every relocated vertex of a violating cell back, with the neighbours whose cells
        // would otherwise turn inside out. The converged positions satisfied every bound, so
        // moving all of them back always ends in an admissible mesh.
        let violating = moved
            .iter()
            .filter(|index| {
                violating.contains(&crate::cdt::volume_sliver::relocation_replacement_identity(
                    result.topology.nodes[**index].identity,
                ))
            })
            .map(|index| *index as u32)
            .collect::<Vec<_>>();
        let reverted = mesh.revert(&original, violating);
        if reverted == 0 {
            break;
        }
    }
    tracing::warn!(
        cap,
        "non-orthogonality repair kept the converged mesh: relocations broke quality bounds"
    );
    Ok(result)
}

/// Interior vertices away from every protected entity: not bound to the surface, not a fixed
/// seed, not on a boundary face.
fn movable_vertices(
    converged: &ConvergedVolumeQuality,
    mesh: &RepairMesh,
    fixed_node_identities: &[StableDigest],
) -> Vec<bool> {
    let mut protected = fixed_node_identities
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();
    protected.extend(
        converged
            .provenance
            .nodes
            .iter()
            .map(|node| node.node_identity),
    );
    protected.extend(
        converged
            .provenance
            .facets
            .iter()
            .flat_map(|facet| facet.node_identities),
    );
    protected.extend(
        converged
            .provenance
            .segments
            .iter()
            .flat_map(|segment| segment.node_identities),
    );
    let mut movable = converged
        .topology
        .nodes
        .iter()
        .map(|node| !protected.contains(&node.identity))
        .collect::<Vec<_>>();
    for (cell, neighbors) in mesh.cells.iter().zip(&mesh.neighbors) {
        for (opposite, neighbor) in neighbors.iter().enumerate() {
            if neighbor.is_none() {
                for (corner, vertex) in cell.iter().enumerate() {
                    if corner != opposite {
                        movable[*vertex as usize] = false;
                    }
                }
            }
        }
    }
    movable
}

type Relocated = (DelaunayVolumeTopology, Vec<DelaunayVolumeSliverMutation>);

/// The relocated mesh, or `None` when its cells do not form a valid mesh. The converged mesh is
/// valid without the repair, which only improves face angles, so the caller keeps it.
fn valid_relocation(
    topology: &DelaunayVolumeTopology,
    mesh: &RepairMesh,
    moved: &[usize],
    options: DelaunayTopologyOptions,
    cancellation: &dyn MeshingCancellationSignal,
) -> Result<Option<Relocated>, DelaunayVolumeMeshError> {
    match relocated_topology(topology, mesh, moved, options, cancellation) {
        Ok(relocated) => Ok(Some(relocated)),
        Err(failure) if failure.kind == DelaunayVolumeMeshErrorKind::Cancelled => Err(failure),
        Err(failure) => {
            tracing::warn!(
                relocated_vertices = moved.len(),
                reason = %failure,
                "non-orthogonality repair kept the converged mesh: relocated cells are invalid"
            );
            Ok(None)
        }
    }
}

/// The converged topology with the relocated vertices, in canonical node order, and the
/// relocation records that replay it. Records follow node order; each names one incident cell
/// with the identities current at its step.
fn relocated_topology(
    topology: &DelaunayVolumeTopology,
    mesh: &RepairMesh,
    moved: &[usize],
    options: DelaunayTopologyOptions,
    cancellation: &dyn MeshingCancellationSignal,
) -> Result<Relocated, DelaunayVolumeMeshError> {
    let mut identities = topology
        .nodes
        .iter()
        .map(|node| node.identity)
        .collect::<Vec<_>>();
    let mut nodes = topology.nodes.clone();
    let mut mutations = Vec::with_capacity(moved.len());
    for index in moved {
        let source = identities[*index];
        let replacement = DelaunayVolumeNode::explicit(
            crate::cdt::volume_sliver::relocation_replacement_identity(source),
            mesh.points[*index],
        );
        let Some(cell) = mesh.star(*index as u32).first() else {
            return Err(invalid("relocated vertex has no incident cell"));
        };
        mutations.push(DelaunayVolumeSliverMutation::Relocated(
            DelaunayVolumeSliverRelocation {
                source_node_identity: source,
                replacement_node: replacement,
                source_tetrahedron_node_identities: mesh.cells[*cell as usize]
                    .map(|vertex| identities[vertex as usize]),
            },
        ));
        identities[*index] = replacement.identity;
        nodes[*index] = replacement;
    }
    let mut ordered = nodes.into_iter().enumerate().collect::<Vec<_>>();
    ordered.sort_by_key(|(_, node)| node.identity);
    if ordered
        .windows(2)
        .any(|pair| pair[0].1.identity >= pair[1].1.identity)
    {
        return Err(invalid("relocated node identity collides"));
    }
    let mut remap = vec![0_u32; ordered.len()];
    let nodes = ordered
        .into_iter()
        .enumerate()
        .map(|(canonical, (original, node))| {
            remap[original] = canonical as u32;
            node
        })
        .collect::<Vec<_>>();
    let tetrahedra = topology
        .tetrahedra
        .iter()
        .map(|cell| {
            (
                cell.vertex_indices.map(|vertex| remap[vertex as usize]),
                cell.region_id.clone(),
            )
        })
        .collect::<Vec<_>>();
    let rebuilt =
        build_delaunay_volume_topology_with_regions(nodes, tetrahedra, options, cancellation)
            .map_err(|failure| match failure.kind {
                DelaunayTopologyErrorKind::Cancelled => cancelled(),
                _ => invalid(failure.to_string()),
            })?;
    Ok((rebuilt, mutations))
}

fn invalid(reason: impl Into<String>) -> DelaunayVolumeMeshError {
    error(
        DelaunayVolumeMeshStage::Optimization,
        DelaunayVolumeMeshErrorKind::InvalidTopology,
        reason,
    )
}

fn cancelled() -> DelaunayVolumeMeshError {
    error(
        DelaunayVolumeMeshStage::Optimization,
        DelaunayVolumeMeshErrorKind::Cancelled,
        "cancelled",
    )
}

#[cfg(test)]
mod tests;
