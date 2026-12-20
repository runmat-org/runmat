//! The kernel of a complete edge star and the point searches inside it, captured once.
//!
//! A search reads only the capture, so it runs on any worker. Each probe evaluates the same
//! predicates and scores as a topology-backed probe, so results do not depend on the thread
//! count.
use super::*;

/// One star face through an edge endpoint, with the orientation the other endpoint gives it.
struct KernelFace {
    nodes: [DelaunayVolumeNode; 3],
    /// A predicate failure is kept and raised only when a probe reaches this face, as the
    /// per-probe evaluation did.
    expected: Result<PredicateSign, String>,
}

pub(in crate::cdt::volume_sliver::insertion) struct EdgeStarKernel {
    faces: Vec<KernelFace>,
    /// Centroids of the star's boundary faces in canonical face order, the first
    /// `MAXIMUM_CAVITY_SEARCH_DIRECTIONS` only.
    centroids: Vec<[f64; 3]>,
    /// Edge length; zero for a degenerate edge.
    local_scale: f64,
}

impl EdgeStarKernel {
    pub(in crate::cdt::volume_sliver::insertion) fn capture(
        topology: &(impl crate::cdt::topology::VolumeTopologyRead + ?Sized),
        star: &[u32],
        edge: [u32; 2],
    ) -> Self {
        let mut faces = Vec::with_capacity(2 * star.len());
        for tetrahedron in star {
            let opposite = topology
                .cell(*tetrahedron)
                .vertex_indices
                .into_iter()
                .filter(|vertex| !edge.contains(vertex))
                .collect::<Vec<_>>();
            for (face_endpoint, interior_endpoint) in [(edge[0], edge[1]), (edge[1], edge[0])] {
                let nodes = [
                    topology.node(face_endpoint),
                    topology.node(opposite[0]),
                    topology.node(opposite[1]),
                ];
                let expected = orient_volume_nodes([
                    nodes[0],
                    nodes[1],
                    nodes[2],
                    topology.node(interior_endpoint),
                ])
                .map_err(|failure| {
                    format!("edge-star kernel predicate rejected source geometry: {failure:?}")
                });
                faces.push(KernelFace { nodes, expected });
            }
        }
        let centroids = edge_star_boundary_faces(topology, star, edge)
            .iter()
            .take(MAXIMUM_CAVITY_SEARCH_DIRECTIONS)
            .map(|face| {
                average(
                    face.iter()
                        .map(|vertex| topology.node(*vertex).coordinates_m.canonical_value()),
                )
            })
            .collect();
        let local_scale = edge
            .map(|vertex| topology.node(vertex).coordinates_m.canonical_value())
            .into_iter()
            .reduce(|left, right| std::array::from_fn(|axis| left[axis] - right[axis]))
            .map(|delta| {
                delta
                    .into_iter()
                    .map(|value| value * value)
                    .sum::<f64>()
                    .sqrt()
            })
            .unwrap_or(0.0);
        Self {
            faces,
            centroids,
            local_scale,
        }
    }

    /// Whether `point` keeps both endpoints' faces of every star tetrahedron strictly on the
    /// side the opposite endpoint is on.
    pub(in crate::cdt::volume_sliver::insertion) fn contains(
        &self,
        point: [f64; 3],
        construction: Point3Construction,
    ) -> Result<bool, DelaunayVolumeSliverError> {
        let probe = DelaunayVolumeNode {
            identity: kernel_probe_identity(point),
            coordinates_m: runmat_types::physical::Quantity::<
                runmat_types::physical::kind::Position,
                _,
            >::new(point),
            construction,
        };
        for face in &self.faces {
            let expected = face.expected.clone().map_err(|message| {
                error(DelaunayVolumeSliverErrorKind::InvalidTopology, message)
            })?;
            let observed =
                orient_volume_nodes([face.nodes[0], face.nodes[1], face.nodes[2], probe]).map_err(
                    |failure| {
                        error(
                            DelaunayVolumeSliverErrorKind::InvalidTopology,
                            format!(
                                "edge-star kernel predicate rejected candidate geometry: \
                                 {failure:?}"
                            ),
                        )
                    },
                )?;
            if expected == PredicateSign::Zero || observed != expected {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Greedy ascent from `midpoint` toward boundary-face centroids with a fixed step fraction.
    pub(in crate::cdt::volume_sliver::insertion) fn descend(
        &self,
        midpoint: [f64; 3],
        prepared: &PreparedEdgeStar,
        step: f64,
        cancellation: &dyn MeshingCancellationSignal,
    ) -> Result<Option<[f64; 3]>, DelaunayVolumeSliverError> {
        let mut point = midpoint;
        let mut score = prepared.score(point)?;
        let mut improved = false;
        for iteration in 0..MAXIMUM_CAVITY_SMOOTHING_ITERATIONS {
            if iteration.is_multiple_of(16) && cancellation.is_cancelled() {
                return Err(error(
                    DelaunayVolumeSliverErrorKind::Cancelled,
                    "edge-star insertion smoothing was cancelled",
                ));
            }
            let mut best = None;
            for centroid in &self.centroids {
                let candidate =
                    std::array::from_fn(|axis| point[axis] + step * (centroid[axis] - point[axis]));
                if !self.contains(candidate, Point3Construction::Explicit)? {
                    continue;
                }
                let candidate_score = prepared.score(candidate)?;
                if candidate_score <= score {
                    continue;
                }
                if best
                    .as_ref()
                    .is_none_or(|(best_score, best_point): &(f64, [f64; 3])| {
                        candidate_score > *best_score
                            || candidate_score == *best_score
                                && coordinate_key(candidate) < coordinate_key(*best_point)
                    })
                {
                    best = Some((candidate_score, candidate));
                }
            }
            let Some((best_score, best_point)) = best else {
                break;
            };
            point = best_point;
            score = best_score;
            improved = true;
        }
        Ok(improved.then_some(point))
    }

    /// Deterministic derivative-free maximin search in the kernel of a complete edge star.
    /// Face-centroid directions are useful warm starts, but do not span the local quality
    /// gradient on curved boundaries; this bounded stencil supplies the independent directions
    /// used by production sliver splitters.
    pub(in crate::cdt::volume_sliver::insertion) fn pattern_search(
        &self,
        start: [f64; 3],
        prepared: &PreparedEdgeStar,
        cancellation: &dyn MeshingCancellationSignal,
    ) -> Result<Option<[f64; 3]>, DelaunayVolumeSliverError> {
        if self.local_scale == 0.0 {
            return Ok(None);
        }
        let mut point = start;
        let initial_score = prepared.score(point)?;
        let mut score = initial_score;
        let mut radius = self.local_scale * 0.25;
        let minimum_radius = self.local_scale * 2_f64.powi(-24);
        for iteration in 0..MAXIMUM_CAVITY_SMOOTHING_ITERATIONS {
            if iteration.is_multiple_of(8) && cancellation.is_cancelled() {
                return Err(error(
                    DelaunayVolumeSliverErrorKind::Cancelled,
                    "edge-star pattern search was cancelled",
                ));
            }
            let mut best = None;
            for x in -1_i8..=1 {
                for y in -1_i8..=1 {
                    for z in -1_i8..=1 {
                        if x == 0 && y == 0 && z == 0 {
                            continue;
                        }
                        let norm = f64::from(x * x + y * y + z * z).sqrt();
                        let direction = [x, y, z].map(|value| f64::from(value) / norm);
                        let candidate =
                            std::array::from_fn(|axis| point[axis] + radius * direction[axis]);
                        if !self.contains(candidate, Point3Construction::Explicit)? {
                            continue;
                        }
                        let candidate_score = prepared.score(candidate)?;
                        if candidate_score <= score {
                            continue;
                        }
                        if best
                            .as_ref()
                            .is_none_or(|(best_score, best_point): &(f64, [f64; 3])| {
                                candidate_score > *best_score
                                    || candidate_score == *best_score
                                        && candidate.map(f64::to_bits)
                                            < best_point.map(f64::to_bits)
                            })
                        {
                            best = Some((candidate_score, candidate));
                        }
                    }
                }
            }
            if let Some((best_score, best_point)) = best {
                score = best_score;
                point = best_point;
            } else {
                radius *= 0.5;
                if radius < minimum_radius {
                    break;
                }
            }
        }
        Ok((score > initial_score).then_some(point))
    }
}
