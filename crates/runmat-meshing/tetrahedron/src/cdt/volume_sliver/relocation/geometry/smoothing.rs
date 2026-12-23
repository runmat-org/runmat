use super::score::{PreparedStar, SmoothingObjective, StarScore};
use super::*;
use runmat_meshing_core::quality::predicate::PredicateSign;

/// One link face of a fixed vertex star with the orientation the source vertex gives it.
struct KernelFace {
    nodes: [DelaunayVolumeNode; 3],
    /// A predicate failure is kept and raised only when a probe reaches this face, as the
    /// per-probe evaluation did.
    expected: Result<PredicateSign, String>,
}

/// Everything a fixed-star smoothing search reads, captured once from the topology.
///
/// The search itself queries no topology, so it runs on any worker; each probe uses the same
/// numbers and predicates as a topology-backed probe, so results do not depend on the thread
/// count.
pub(in crate::cdt::volume_sliver) struct StarSnapshot {
    start: [f64; 3],
    probe_identity: StableDigest,
    kernel_faces: Vec<KernelFace>,
    /// Link-face centroids in canonical face order, the first
    /// `MAXIMUM_CAVITY_SEARCH_DIRECTIONS` only.
    centroids: Vec<[f64; 3]>,
    /// Shortest positive distance from the source to a star neighbor; zero when none.
    local_scale: f64,
    prepared: PreparedStar,
}

impl StarSnapshot {
    pub(in crate::cdt::volume_sliver) fn capture(
        topology: &(impl crate::cdt::topology::VolumeTopologyRead + ?Sized),
        star: &[u32],
        source_index: usize,
        metrics: &dyn Fn(u32) -> runmat_meshing_size::metric::MetricTensor3,
        objective: SmoothingObjective,
    ) -> Self {
        let source = topology.node(source_index as u32);
        let start = source.coordinates_m.canonical_value();
        let prepared = objective.prepare(topology, star, source_index, metrics);
        let link = |tetrahedron: u32| -> [u32; 3] {
            let face = topology
                .cell(tetrahedron)
                .vertex_indices
                .into_iter()
                .filter(|vertex| *vertex as usize != source_index)
                .collect::<Vec<_>>();
            <[u32; 3]>::try_from(face).expect("vertex-star tetrahedron has one source vertex")
        };
        let kernel_faces = star
            .iter()
            .map(|tetrahedron| {
                let nodes = link(*tetrahedron).map(|vertex| topology.node(vertex));
                let expected = orient_volume_nodes([nodes[0], nodes[1], nodes[2], source]).map_err(
                    |failure| format!("vertex-star smoothing predicate failed: {failure:?}"),
                );
                KernelFace { nodes, expected }
            })
            .collect();
        let mut link_faces = star
            .iter()
            .map(|tetrahedron| {
                let mut face = link(*tetrahedron);
                face.sort_unstable_by_key(|vertex| topology.node(*vertex).identity);
                face
            })
            .collect::<Vec<_>>();
        link_faces.sort_unstable_by_key(|face| face.map(|vertex| topology.node(vertex).identity));
        link_faces.dedup();
        let centroids = link_faces
            .iter()
            .take(MAXIMUM_CAVITY_SEARCH_DIRECTIONS)
            .map(|face| {
                std::array::from_fn(|axis| {
                    face.iter()
                        .map(|vertex| topology.node(*vertex).coordinates_m.canonical_value()[axis])
                        .sum::<f64>()
                        / 3.0
                })
            })
            .collect();
        let mut neighbors = star
            .iter()
            .flat_map(|tetrahedron| topology.cell(*tetrahedron).vertex_indices)
            .filter(|vertex| *vertex as usize != source_index)
            .collect::<Vec<_>>();
        neighbors.sort_unstable();
        neighbors.dedup();
        let local_scale = neighbors
            .into_iter()
            .map(|vertex| {
                topology
                    .node(vertex)
                    .coordinates_m
                    .canonical_value()
                    .into_iter()
                    .zip(start)
                    .map(|(left, right)| (left - right) * (left - right))
                    .sum::<f64>()
                    .sqrt()
            })
            .filter(|distance| distance.is_finite() && *distance > 0.0)
            .min_by(f64::total_cmp)
            .unwrap_or(0.0);
        Self {
            start,
            probe_identity: replacement_identity(source.identity),
            kernel_faces,
            centroids,
            local_scale,
            prepared,
        }
    }

    /// Whether `point` keeps every star tetrahedron on the side of its link face that the
    /// source vertex is on.
    fn contains(&self, point: [f64; 3]) -> Result<bool, DelaunayVolumeSliverError> {
        let probe = DelaunayVolumeNode::explicit(self.probe_identity, point);
        for face in &self.kernel_faces {
            let expected = face.expected.clone().map_err(|message| {
                error(DelaunayVolumeSliverErrorKind::InvalidTopology, message)
            })?;
            let observed =
                orient_volume_nodes([face.nodes[0], face.nodes[1], face.nodes[2], probe]).map_err(
                    |failure| {
                        error(
                            DelaunayVolumeSliverErrorKind::InvalidTopology,
                            format!("vertex-star candidate predicate failed: {failure:?}"),
                        )
                    },
                )?;
            if observed != expected {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Candidate source positions: the improved end of each centroid-step descent, then the
    /// pattern-search optimum from the start and from each of those ends, without repeats.
    ///
    /// The descents, and then the pattern searches, are independent and run on the admitted
    /// workers; they are joined in their sequential order, so an error surfaces exactly where a
    /// sequential search would raise it.
    pub(in crate::cdt::volume_sliver) fn search(
        &self,
        cancellation: &dyn MeshingCancellationSignal,
    ) -> Result<Vec<[f64; 3]>, DelaunayVolumeSliverError> {
        let initial_score = self.prepared.score(self.start)?;
        let descents = runmat_cpu_execution::ordered_map(&CAVITY_SMOOTHING_STEPS, |step| {
            self.descend(*step, &initial_score, cancellation)
        });
        let mut results = Vec::new();
        for descent in descents {
            if let Some(point) = descent? {
                if !results.contains(&point) {
                    results.push(point);
                }
            }
        }
        let mut starts = Vec::with_capacity(results.len() + 1);
        starts.push(self.start);
        starts.extend(results.iter().copied());
        let searches = runmat_cpu_execution::ordered_map(&starts, |start| {
            self.pattern_search(*start, cancellation)
        });
        for search in searches {
            if let Some(point) = search? {
                if !results.contains(&point) {
                    results.push(point);
                }
            }
        }
        Ok(results)
    }

    /// Greedy descent toward link-face centroids with a fixed step fraction.
    fn descend(
        &self,
        step: f64,
        initial_score: &StarScore,
        cancellation: &dyn MeshingCancellationSignal,
    ) -> Result<Option<[f64; 3]>, DelaunayVolumeSliverError> {
        let mut point = self.start;
        let mut score = initial_score.clone();
        let mut improved = false;
        for iteration in 0..MAXIMUM_CAVITY_SMOOTHING_ITERATIONS {
            if iteration.is_multiple_of(16) && cancellation.is_cancelled() {
                return Err(error(
                    DelaunayVolumeSliverErrorKind::Cancelled,
                    "vertex-star smoothing was cancelled",
                ));
            }
            let mut best = None;
            for centroid in &self.centroids {
                let candidate =
                    std::array::from_fn(|axis| point[axis] + step * (centroid[axis] - point[axis]));
                self.consider(candidate, &score, &mut best)?;
            }
            let Some((best_score, best_point)) = best else {
                break;
            };
            score = best_score;
            point = best_point;
            improved = true;
        }
        Ok(improved.then_some(point))
    }

    /// Deterministic derivative-free maximin smoothing over the fixed star.
    ///
    /// The scaled-Jacobian objective is nonsmooth where the identity of the worst incident
    /// tetrahedron changes, so a finite-difference gradient is unreliable. A shrinking
    /// 26-direction stencil instead searches the whole local kernel while evaluating only
    /// incident tetrahedra. Candidate topology construction and canonical global admission
    /// remain the caller's concern.
    pub(in crate::cdt::volume_sliver) fn pattern_search(
        &self,
        start: [f64; 3],
        cancellation: &dyn MeshingCancellationSignal,
    ) -> Result<Option<[f64; 3]>, DelaunayVolumeSliverError> {
        if self.local_scale == 0.0 {
            return Ok(None);
        }
        let mut point = start;
        let initial_score = self.prepared.score(point)?;
        let mut score = initial_score.clone();
        let mut radius = self.local_scale * 0.25;
        let minimum_radius = self.local_scale * 2_f64.powi(-24);
        for iteration in 0..MAXIMUM_CAVITY_SMOOTHING_ITERATIONS {
            if iteration.is_multiple_of(8) && cancellation.is_cancelled() {
                return Err(error(
                    DelaunayVolumeSliverErrorKind::Cancelled,
                    "vertex-star pattern search was cancelled",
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
                        let direction = [
                            f64::from(x) / norm,
                            f64::from(y) / norm,
                            f64::from(z) / norm,
                        ];
                        let candidate =
                            std::array::from_fn(|axis| point[axis] + radius * direction[axis]);
                        self.consider(candidate, &score, &mut best)?;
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
        Ok((score < initial_score).then_some(point))
    }

    /// Keeps `candidate` as `best` when it lies in the kernel, beats `score`, and ranks first
    /// by score and then by coordinate bits.
    fn consider(
        &self,
        candidate: [f64; 3],
        score: &StarScore,
        best: &mut Option<(StarScore, [f64; 3])>,
    ) -> Result<(), DelaunayVolumeSliverError> {
        if !self.contains(candidate)? {
            return Ok(());
        }
        let candidate_score = self.prepared.score(candidate)?;
        if candidate_score >= *score {
            return Ok(());
        }
        if best.as_ref().is_none_or(|(best_score, best_point)| {
            candidate_score < *best_score
                || candidate_score == *best_score
                    && candidate.map(f64::to_bits) < best_point.map(f64::to_bits)
        }) {
            *best = Some((candidate_score, candidate));
        }
        Ok(())
    }
}

pub(in crate::cdt::volume_sliver) fn smooth_vertex_star_points_with_metrics(
    topology: &(impl crate::cdt::topology::VolumeTopologyRead + ?Sized),
    source_index: usize,
    metrics: &dyn Fn(u32) -> runmat_meshing_size::metric::MetricTensor3,
    objective: SmoothingObjective,
    cancellation: &dyn MeshingCancellationSignal,
) -> Result<Vec<[f64; 3]>, DelaunayVolumeSliverError> {
    let star = topology.ordered_vertex_star(source_index as u32);
    StarSnapshot::capture(topology, &star, source_index, metrics, objective).search(cancellation)
}

#[cfg(test)]
pub(in crate::cdt::volume_sliver) fn pattern_search_vertex_star(
    topology: &(impl crate::cdt::topology::VolumeTopologyRead + ?Sized),
    star: &[u32],
    source_index: usize,
    start: [f64; 3],
    metric: runmat_meshing_size::metric::MetricTensor3,
    cancellation: &dyn MeshingCancellationSignal,
) -> Result<Option<[f64; 3]>, DelaunayVolumeSliverError> {
    StarSnapshot::capture(
        topology,
        star,
        source_index,
        &|_| metric,
        SmoothingObjective::Shape,
    )
    .pattern_search(start, cancellation)
}
