//! One bounded neighboring cluster escapes fixed-star coordinate traps.
//! Final admission uses complete current quality and a grouped atomic edit.
use super::super::working::{CaptureSeed, WorkingSeed};
use super::*;
use crate::cdt::{mutation::CavityRelocation, volume_state::SearchState};

/// The cluster a block candidate optimizes: its free vertices, their cells, and the prepared
/// geometry, read from one unchanged state.
pub(super) struct BlockCluster {
    vertices: Vec<u32>,
    cells: BTreeSet<u32>,
    prepared: Result<geometry::block::PreparedBlock, DelaunayVolumeSliverError>,
}

/// The block cluster of `source`, or `None` when it has no free vertex.
pub(super) fn cluster<'ctx>(
    state: &impl SearchState<'ctx>,
    source: &DelaunayTetrahedronQuality,
) -> Option<BlockCluster> {
    let vertices = super::neighborhood::vertices(state, source);
    if vertices.is_empty() {
        return None;
    }
    let topology = state.topology();
    let cells = vertices
        .iter()
        .copied()
        .flat_map(|vertex| topology.ordered_vertex_star(vertex))
        .collect::<BTreeSet<_>>();
    let prepared = geometry::block::PreparedBlock::prepare(topology, &vertices, &cells, &|cell| {
        state
            .quality()
            .quality_for_cell(
                topology
                    .cell(cell)
                    .vertex_indices
                    .map(|vertex| topology.node(vertex).identity),
            )
            .expect("current star quality")
            .resolved_metric
    });
    Some(BlockCluster {
        vertices,
        cells,
        prepared,
    })
}

/// A cluster's optimized points, computed ahead from the same state the candidate reads.
pub(super) struct OptimizedCluster {
    vertices: Vec<u32>,
    cells: BTreeSet<u32>,
    points: Result<Option<Vec<[f64; 3]>>, DelaunayVolumeSliverError>,
}

impl BlockCluster {
    /// Pure geometry: it reads only the prepared cluster, so it can run beside other searches.
    pub(super) fn optimize(self, cancellation: &dyn MeshingCancellationSignal) -> OptimizedCluster {
        OptimizedCluster {
            points: self
                .prepared
                .and_then(|prepared| prepared.optimize(cancellation)),
            vertices: self.vertices,
            cells: self.cells,
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Block candidates that optimized their cluster again because none was made ahead.
    pub(in crate::cdt::volume_sliver) static CLUSTER_REOPTIMIZATIONS: std::cell::Cell<u64> =
        const { std::cell::Cell::new(0) };
}

/// `optimized`, when given, holds the optimization of this state's cluster made ahead; it is
/// used only when its vertices and cells are the ones read here, so the result is the same.
pub(super) fn candidate<'ctx>(
    state: &mut impl SearchState<'ctx>,
    source: &DelaunayTetrahedronQuality,
    cancellation: &dyn MeshingCancellationSignal,
    work: &mut OptimizationWork<'_>,
    policy: SliverSearchPolicy,
    prefix: &[DelaunayVolumeSliverMutation],
    optimized: Option<OptimizedCluster>,
) -> Result<Option<WorkingSeed>, DelaunayVolumeSliverError> {
    let vertices = super::neighborhood::vertices(state, source);
    if vertices.is_empty() {
        return Ok(None);
    }
    let baseline = state.quality().capture_spectrum();
    // A single prepared cluster replaces repeated pair optimizations. The
    // source and its bounded incidence neighborhood are the only inventory read.
    work.evaluate()?;
    let topology = state.topology();
    let cells = vertices
        .iter()
        .copied()
        .flat_map(|vertex| topology.ordered_vertex_star(vertex))
        .collect::<BTreeSet<_>>();
    let points = match optimized {
        Some(optimized) if optimized.vertices == vertices && optimized.cells == cells => {
            optimized.points?
        }
        other => {
            tracing::debug!(
                made_ahead = other.is_some(),
                same_vertices = other.as_ref().is_some_and(|o| o.vertices == vertices),
                same_cells = other.as_ref().is_some_and(|o| o.cells == cells),
                same_cell_count = other.as_ref().is_some_and(|o| o.cells.len() == cells.len()),
                "block cluster optimized again"
            );
            #[cfg(test)]
            CLUSTER_REOPTIMIZATIONS.with(|count| count.set(count.get() + 1));
            cluster(state, source)
                .expect("a cluster with free vertices")
                .optimize(cancellation)
                .points?
        }
    };
    let Some(points) = points else {
        return Ok(None);
    };
    let replacements = vertices
        .into_iter()
        .zip(points)
        .filter_map(|(index, point)| {
            let old = topology.node(index);
            (old.coordinates_m.canonical_value() != point).then(|| {
                (
                    index,
                    DelaunayVolumeNode::explicit(replacement_identity(old.identity), point),
                )
            })
        })
        .collect::<Vec<_>>();
    let mut mutations = prefix.to_vec();
    mutations.extend(grouped_relocation_mutations(replacements.iter().map(
        |(index, replacement)| {
            let source_cell = topology
                .ordered_vertex_star(*index)
                .into_iter()
                .next()
                .expect("nonempty star");
            (
                topology.node(*index).identity,
                *replacement,
                topology
                    .cell(source_cell)
                    .vertex_indices
                    .map(|vertex| topology.node(vertex).identity),
            )
        },
    )));
    let created = cells
        .iter()
        .map(|index| {
            let cell = topology.cell(*index);
            (cell.vertex_indices, cell.region_id.clone())
        })
        .collect();
    let mut trial = state.trial();
    if let Err(failure) = trial
        .relocate_cavity(
            CavityRelocation {
                replacements,
                removed: cells,
                created,
            },
            policy.options,
            cancellation,
        )
        .map_err(DelaunayVolumeSliverError::from)
    {
        if failure.kind == DelaunayVolumeSliverErrorKind::InvalidTopology {
            return Ok(None);
        }
        return Err(failure);
    }
    let mut rejection_counts = BTreeMap::new();
    let admitted = super::super::admission::working_quality_is_admissible(
        trial.quality(),
        &baseline,
        policy.refinement,
        policy.objective,
        &mut rejection_counts,
    );
    tracing::debug!(admitted,reasons=?rejection_counts,"prepared cluster complete quality checked");
    if admitted {
        return Ok(Some(trial.capture(mutations)));
    }
    Ok(None)
}
