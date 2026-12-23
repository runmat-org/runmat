//! Distance from every finite-volume cell centroid to the nearest face of a chosen wall set.
//!
//! The distance is exact for the faceted wall: each query takes the minimum point-to-triangle
//! distance over the wall triangles, found through a bounding-volume hierarchy whose boxes give a
//! lower bound that prunes the search. No partial differential equation is solved, so the field
//! has no Poisson-method error away from the wall. Turbulence closures (blending by wall
//! distance), near-wall heat transfer and contact gap estimates share it.
use super::{AnalysisProjection, FiniteVolumeTopology};
use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum WallDistanceError {
    #[error("wall distance requires at least one wall face")]
    NoWall,
    #[error("wall distance face {0} is not an exterior face of the cell complex")]
    NotBoundary(usize),
    #[error("wall distance face {0} is degenerate or not finite")]
    Degenerate(usize),
    #[error("wall distance storage is not addressable")]
    Capacity,
}

/// Wall distance of every cell centroid, metres, in canonical cell order.
#[derive(Debug, Clone, PartialEq)]
pub struct WallDistanceField {
    pub cell_m: Vec<f64>,
}

const LEAF_TRIANGLES: usize = 4;

struct Triangle {
    corners: [[f64; 3]; 3],
    face: usize,
}

struct BoxNode {
    minimum: [f64; 3],
    maximum: [f64; 3],
    /// Leaf: triangle range; interior: child node indices.
    kind: NodeKind,
}

enum NodeKind {
    Leaf { start: usize, end: usize },
    Interior { left: usize, right: usize },
}

impl WallDistanceField {
    /// Resident bytes of a derivation over `cells` cells and `wall_faces` wall triangles: the
    /// output, the triangles and at most two hierarchy nodes per triangle.
    pub fn resident_bytes(cells: usize, wall_faces: usize) -> Result<u64, WallDistanceError> {
        let triangle = std::mem::size_of::<Triangle>() + std::mem::size_of::<usize>();
        let node = std::mem::size_of::<BoxNode>();
        cells
            .checked_mul(std::mem::size_of::<f64>())
            .and_then(|out| {
                wall_faces
                    .checked_mul(triangle + 2 * node)
                    .and_then(|tree| out.checked_add(tree))
            })
            .map(|bytes| bytes as u64)
            .ok_or(WallDistanceError::Capacity)
    }

    /// Distances to the faces `wall_faces` (finite-volume face indices, each an exterior face).
    pub fn derive(
        source: &AnalysisProjection,
        topology: &FiniteVolumeTopology,
        wall_faces: &[usize],
    ) -> Result<Self, WallDistanceError> {
        if wall_faces.is_empty() {
            return Err(WallDistanceError::NoWall);
        }
        let mut triangles = wall_faces
            .iter()
            .map(|&face| {
                let boundary = topology
                    .faces
                    .get(face)
                    .and_then(|f| f.boundary_source)
                    .ok_or(WallDistanceError::NotBoundary(face))?;
                let record = source
                    .boundary_faces
                    .get(boundary.projection_boundary_index)
                    .filter(|record| record.node_indices.len() >= 3)
                    .ok_or(WallDistanceError::NotBoundary(face))?;
                let corners: [[f64; 3]; 3] = std::array::from_fn(|k| {
                    source.nodes[record.node_indices[k]]
                        .coordinates_m
                        .canonical_value()
                });
                if corners.iter().flatten().any(|x| !x.is_finite()) {
                    return Err(WallDistanceError::Degenerate(face));
                }
                Ok(Triangle { corners, face })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut nodes = Vec::with_capacity(2 * triangles.len());
        build(&mut triangles, 0, &mut nodes);
        // Independent queries in chunks on the admitted CPU pool, in cell order.
        const CHUNK: usize = 4096;
        let chunks = (0..topology.cells.len().div_ceil(CHUNK))
            .map(|k| k * CHUNK..((k + 1) * CHUNK).min(topology.cells.len()))
            .collect::<Vec<_>>();
        let parts = runmat_cpu_execution::ordered_map(&chunks, |range| {
            topology.cells[range.clone()]
                .iter()
                .map(|cell| nearest(&nodes, &triangles, cell.centroid_m))
                .collect::<Result<Vec<_>, _>>()
        });
        let mut cell_m = Vec::with_capacity(topology.cells.len());
        for part in parts {
            cell_m.extend(part?);
        }
        Ok(Self { cell_m })
    }
}

/// Builds the subtree over `triangles` (which it reorders) and returns its node index.
/// Splits at the median centroid along the box's longest axis; ties keep input order, so the
/// hierarchy is a pure function of the wall face order.
fn build(triangles: &mut [Triangle], offset: usize, nodes: &mut Vec<BoxNode>) -> usize {
    let mut minimum = [f64::INFINITY; 3];
    let mut maximum = [f64::NEG_INFINITY; 3];
    for corner in triangles.iter().flat_map(|t| t.corners.iter()) {
        for k in 0..3 {
            minimum[k] = minimum[k].min(corner[k]);
            maximum[k] = maximum[k].max(corner[k]);
        }
    }
    let index = nodes.len();
    nodes.push(BoxNode {
        minimum,
        maximum,
        kind: NodeKind::Leaf {
            start: offset,
            end: offset + triangles.len(),
        },
    });
    if triangles.len() <= LEAF_TRIANGLES {
        return index;
    }
    let extent: [f64; 3] = std::array::from_fn(|k| maximum[k] - minimum[k]);
    let axis = (0..3)
        .max_by(|&a, &b| extent[a].total_cmp(&extent[b]))
        .unwrap_or(0);
    let key = |t: &Triangle| t.corners.iter().map(|c| c[axis]).sum::<f64>();
    triangles.sort_by(|a, b| key(a).total_cmp(&key(b)));
    let middle = triangles.len() / 2;
    let (low, high) = triangles.split_at_mut(middle);
    let left = build(low, offset, nodes);
    let right = build(high, offset + middle, nodes);
    nodes[index].kind = NodeKind::Interior { left, right };
    index
}

fn box_distance(node: &BoxNode, point: [f64; 3]) -> f64 {
    let gap: [f64; 3] = std::array::from_fn(|k| {
        (node.minimum[k] - point[k])
            .max(point[k] - node.maximum[k])
            .max(0.0)
    });
    gap[0].hypot(gap[1]).hypot(gap[2])
}

fn nearest(
    nodes: &[BoxNode],
    triangles: &[Triangle],
    point: [f64; 3],
) -> Result<f64, WallDistanceError> {
    let mut best = f64::INFINITY;
    let mut stack = vec![0_usize];
    while let Some(index) = stack.pop() {
        let node = &nodes[index];
        if box_distance(node, point) >= best {
            continue;
        }
        match node.kind {
            NodeKind::Leaf { start, end } => {
                for triangle in &triangles[start..end] {
                    let (_, distance) =
                        super::surface_search::closest_point_on_triangle(triangle.corners, point)
                            .map_err(|_| WallDistanceError::Degenerate(triangle.face))?;
                    best = best.min(distance);
                }
            }
            NodeKind::Interior { left, right } => {
                // Visit the nearer child first (pushed last).
                let (near, far) =
                    if box_distance(&nodes[left], point) <= box_distance(&nodes[right], point) {
                        (left, right)
                    } else {
                        (right, left)
                    };
                stack.push(far);
                stack.push(near);
            }
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology::FiniteVolumeProjectionPolicy;
    use runmat_meshing_core::{fixtures, fixtures::fixture_entity, PersistentEntityKind};

    #[test]
    fn pipe_wall_distance_is_radius_minus_radial_position() {
        let radius = 0.5;
        let section = fixtures::pipe_section(radius, 6, 8, 0.04);
        let z = (0..=4).map(|k| 0.25 * k as f64).collect::<Vec<_>>();
        let mesh = fixtures::extruded_mesh(&section, &z, "inlet", "outlet");
        let source = AnalysisProjection::derive(&mesh).unwrap();
        let topology =
            FiniteVolumeTopology::derive(&source, FiniteVolumeProjectionPolicy::default()).unwrap();
        let wall = fixture_entity(PersistentEntityKind::Face, "wall");
        let wall_faces = topology
            .faces
            .iter()
            .enumerate()
            .filter(|(_, f)| {
                f.boundary_source.is_some_and(|b| {
                    source.boundary_faces[b.projection_boundary_index]
                        .provenance
                        .contains(&wall)
                })
            })
            .map(|(i, _)| i)
            .collect::<Vec<_>>();
        assert_eq!(wall_faces.len(), 24 * 4 * 2);
        let field = WallDistanceField::derive(&source, &topology, &wall_faces).unwrap();
        // The 24-sided wall polygon lies inside the circle by at most R (1 - cos(pi/24)).
        let sagitta = radius * (1.0 - (std::f64::consts::PI / 24.0).cos());
        let mut worst: f64 = 0.0;
        for (cell, d) in topology.cells.iter().zip(&field.cell_m) {
            let [x, y, _] = cell.centroid_m;
            let expected = radius - x.hypot(y);
            assert!(*d > 0.0);
            worst = worst.max((d - expected).abs());
        }
        assert!(worst <= sagitta + 1e-12, "worst {worst}, sagitta {sagitta}");
        assert!(worst / radius < 0.01);
        // A pure function of its inputs: the same field from a second derivation.
        assert_eq!(
            field,
            WallDistanceField::derive(&source, &topology, &wall_faces).unwrap()
        );
        assert_eq!(
            WallDistanceField::derive(&source, &topology, &[]),
            Err(WallDistanceError::NoWall)
        );
    }
}
