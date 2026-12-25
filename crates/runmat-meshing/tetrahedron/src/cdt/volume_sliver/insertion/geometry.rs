//! Complete edge-star splitting and geometric kernel search.
use super::*;
mod kernel;
mod prepared;
pub(super) use kernel::EdgeStarKernel;
pub(super) use prepared::PreparedEdgeStar;

/// TetGen's `INSTAR` sliver split replaces the complete star of the selected edge rather than
/// asking an unconstrained Bowyer-Watson cavity to choose it again. This is important at a smooth
/// boundary: global Delaunay legalization can legally recreate the same flat two-facet wedge.
/// The canonical topology builder independently verifies orientation, overlap, manifoldness, and
/// incidence; the caller additionally verifies PLC conformance and strict global quality progress.
#[cfg(test)]
pub(super) fn split_complete_edge_star(
    topology: &DelaunayVolumeTopology,
    node: DelaunayVolumeNode,
    edge_identities: [StableDigest; 2],
    options: DelaunayVolumeSliverOptions,
    cancellation: &dyn MeshingCancellationSignal,
) -> Result<EdgeStarSplit, DelaunayVolumeSliverError> {
    let edge = edge_identities.map(|identity| {
        topology
            .nodes
            .binary_search_by_key(&identity, |candidate| candidate.identity)
            .map(|index| index as u32)
    });
    let Ok(edge) = edge.into_iter().collect::<Result<Vec<_>, _>>() else {
        return Err(error(
            DelaunayVolumeSliverErrorKind::InvalidTopology,
            "sliver insertion edge is absent from canonical topology",
        ));
    };
    let edge: [u32; 2] = edge.try_into().expect("sliver edge has two nodes");
    let star = topology.edge_star(edge);
    if star.len() < 3
        || topology.incidence.boundary_facets.iter().any(|facet| {
            facet.vertex_indices.contains(&edge[0]) && facet.vertex_indices.contains(&edge[1])
        })
    {
        return Ok(EdgeStarSplit::Rejected(
            "selected edge does not have a complete interior star".to_owned(),
        ));
    }
    let region = topology.cell(star[0]).region_id.clone();
    if star
        .iter()
        .any(|tetrahedron| topology.cell(*tetrahedron).region_id != &region)
    {
        return Ok(EdgeStarSplit::Rejected(
            "selected edge star crosses a region boundary".to_owned(),
        ));
    }
    let removed = star.iter().copied().collect::<BTreeSet<_>>();
    let mut nodes = topology.nodes.clone();
    let inserted = nodes
        .binary_search_by_key(&node.identity, |candidate| candidate.identity)
        .expect_err("candidate identity collision is rejected before edge-star splitting");
    nodes.insert(inserted, node);
    let inserted = inserted as u32;
    let remap = |vertex: u32| vertex + u32::from(vertex >= inserted);
    let mut tetrahedra = topology
        .tetrahedra
        .iter()
        .enumerate()
        .filter(|(index, _)| !removed.contains(&(*index as u32)))
        .map(|(_, tetrahedron)| {
            (
                tetrahedron.vertex_indices.map(remap),
                tetrahedron.region_id.clone(),
            )
        })
        .collect::<Vec<_>>();
    tetrahedra.extend(
        edge_star_boundary_faces(topology, &star, edge)
            .into_iter()
            .map(|face| {
                (
                    [remap(face[0]), remap(face[1]), remap(face[2]), inserted],
                    region.clone(),
                )
            }),
    );
    match build_canonical_volume_topology(
        nodes,
        tetrahedra,
        options.insertion.topology,
        cancellation,
    ) {
        Ok(topology) => Ok(EdgeStarSplit::Topology(topology)),
        Err(failure) => match failure.kind {
            DelaunayTopologyErrorKind::ResourceLimit => Err(error(
                DelaunayVolumeSliverErrorKind::ResourceLimit,
                failure.to_string(),
            )),
            DelaunayTopologyErrorKind::Cancelled => Err(error(
                DelaunayVolumeSliverErrorKind::Cancelled,
                failure.to_string(),
            )),
            _ => Ok(EdgeStarSplit::Rejected(failure.to_string())),
        },
    }
}

pub(super) fn edge_star_boundary_faces(
    topology: &(impl crate::cdt::topology::VolumeTopologyRead + ?Sized),
    star: &[u32],
    edge: [u32; 2],
) -> Vec<[u32; 3]> {
    let mut boundary_faces = star
        .iter()
        .flat_map(|tetrahedron| {
            let opposite = topology
                .cell(*tetrahedron)
                .vertex_indices
                .into_iter()
                .filter(|vertex| !edge.contains(vertex))
                .collect::<Vec<_>>();
            [
                [edge[0], opposite[0], opposite[1]],
                [edge[1], opposite[0], opposite[1]],
            ]
        })
        .map(|mut face| {
            face.sort_unstable_by_key(|vertex| topology.node(*vertex).identity);
            face
        })
        .collect::<Vec<_>>();
    boundary_faces.sort_unstable_by_key(|face| face.map(|vertex| topology.node(vertex).identity));
    boundary_faces.dedup();
    boundary_faces
}

pub(super) fn kernel_probe_identity(point: [f64; 3]) -> StableDigest {
    let mut hasher = Sha256::new();
    hasher.update(KERNEL_PROBE_IDENTITY_DOMAIN);
    for coordinate in point {
        hasher.update(coordinate.to_bits().to_be_bytes());
    }
    StableDigest::from_bytes(hasher.finalize().into())
}

pub(super) fn coordinate_key(point: [f64; 3]) -> [u64; 3] {
    point.map(f64::to_bits)
}
