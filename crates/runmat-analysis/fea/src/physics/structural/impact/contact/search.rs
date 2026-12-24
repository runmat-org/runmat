//! Broad phase: which facets can a node meet before the next search?
//!
//! Facets are entered in the buckets their boxes cover after growing by `reach`; a node reads
//! only its own bucket. The lists stay complete until node and facet together have moved
//! `reach`, which the integrator tracks from the nodal speeds.
use super::super::model::SurfaceFace;
use super::super::tensor::{add_scaled, cross, dot, sub, unit};
use super::facets::{corners, Facet};

/// Most buckets along one axis.
const MOST_BUCKETS: f64 = 1024.0;
/// A node meets only facets whose normal opposes its own by at least this cosine. Facets on the
/// far side of a thin part, and walls that stand on the face a node lies in, are left out; the
/// nodes of the edges at such a wall meet it. The averaged normal at a cube's corner opposes the
/// facet it lands on by 0.58.
const FACING: f64 = 0.2;
/// Nodes per parallel task.
const TASK_NODES: usize = 256;

/// Unit outward normals at `nodes`, averaged over `facets` by area. Zero where no facet meets.
pub(in super::super) fn nodal_normals(
    nodes: &[u32],
    facets: &[Facet],
    x: &[[f64; 3]],
) -> Vec<[f64; 3]> {
    let mut sums = vec![[0.0; 3]; nodes.len()];
    for facet in facets {
        let t = corners(facet, x);
        let area = cross(sub(t[1], t[0]), sub(t[2], t[0]));
        for node in facet.nodes {
            if let Ok(index) = nodes.binary_search(&node) {
                sums[index] = add_scaled(sums[index], 1.0, area);
            }
        }
    }
    sums.into_iter()
        .map(|sum| unit(sum).unwrap_or([0.0; 3]))
        .collect()
}

/// Mean length of the facets' first edges.
pub(in super::super) fn mean_edge(facets: &[Facet], x: &[[f64; 3]]) -> f64 {
    let sum: f64 = facets
        .iter()
        .map(|facet| {
            let t = corners(facet, x);
            super::norm(sub(t[1], t[0]))
        })
        .sum();
    sum / facets.len().max(1) as f64
}

fn bounds(t: &[[f64; 3]; 3], grow: f64) -> ([f64; 3], [f64; 3]) {
    (
        std::array::from_fn(|a| t[0][a].min(t[1][a]).min(t[2][a]) - grow),
        std::array::from_fn(|a| t[0][a].max(t[1][a]).max(t[2][a]) + grow),
    )
}

/// Which bodies each node of a side belongs to, and which bodies it therefore never meets.
pub(in super::super) struct Owners {
    start: Vec<u32>,
    bodies: Vec<u32>,
    /// Joined pairs of bodies, both ways round, sorted.
    bonded: Vec<[u32; 2]>,
}

impl Owners {
    /// The nodes of `faces`, ascending, with their bodies.
    pub fn new(faces: &[SurfaceFace], bonded: &[[u32; 2]]) -> (Vec<u32>, Self) {
        let mut pairs: Vec<(u32, u32)> = faces
            .iter()
            .flat_map(|face| face.nodes.iter().map(|&node| (node, face.body)))
            .collect();
        pairs.sort_unstable();
        pairs.dedup();
        let (mut nodes, mut start) = (Vec::new(), vec![0]);
        for group in pairs.chunk_by(|a, b| a.0 == b.0) {
            nodes.push(group[0].0);
            start.push(start[start.len() - 1] + group.len() as u32);
        }
        let mut bonded: Vec<[u32; 2]> =
            bonded.iter().flat_map(|&[a, b]| [[a, b], [b, a]]).collect();
        bonded.sort_unstable();
        let bodies = pairs.into_iter().map(|pair| pair.1).collect();
        (
            nodes,
            Self {
                start,
                bodies,
                bonded,
            },
        )
    }

    /// Whether the node in `slot` is part of `body` or of a body joined to it.
    fn joined(&self, slot: usize, body: u32) -> bool {
        self.bodies[self.start[slot] as usize..self.start[slot + 1] as usize]
            .iter()
            .any(|&own| own == body || self.bonded.binary_search(&[own, body]).is_ok())
    }
}

/// Facets within `reach` of each node that face it. `owners` is `None` when a node may meet
/// facets of its own body.
pub(in super::super) fn candidates(
    nodes: &[u32],
    normals: &[[f64; 3]],
    owners: Option<&Owners>,
    facets: &[Facet],
    x: &[[f64; 3]],
    reach: f64,
) -> Vec<Vec<u32>> {
    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    for &node in nodes {
        for axis in 0..3 {
            low[axis] = low[axis].min(x[node as usize][axis]);
            high[axis] = high[axis].max(x[node as usize][axis]);
        }
    }
    let cell = (2.0 * mean_edge(facets, x) + 2.0 * reach).max(
        (0..3)
            .map(|axis| (high[axis] - low[axis]) / MOST_BUCKETS)
            .fold(0.0, f64::max),
    );
    let index = |value: f64, axis: usize| ((value - low[axis]) / cell).floor();
    let count: [u64; 3] = std::array::from_fn(|axis| index(high[axis], axis) as u64 + 1);
    let key = |i: u64, j: u64, k: u64| (k * count[1] + j) * count[0] + i;
    let mut entries: Vec<(u64, u32)> = Vec::new();
    for (id, facet) in facets.iter().enumerate() {
        let (a, b) = bounds(&corners(facet, x), reach);
        if (0..3).any(|axis| b[axis] < low[axis] || a[axis] > high[axis]) {
            continue;
        }
        let from: [u64; 3] = std::array::from_fn(|axis| index(a[axis], axis).max(0.0) as u64);
        let to: [u64; 3] =
            std::array::from_fn(|axis| (index(b[axis], axis) as u64).min(count[axis] - 1));
        for k in from[2]..=to[2] {
            for j in from[1]..=to[1] {
                for i in from[0]..=to[0] {
                    entries.push((key(i, j, k), id as u32));
                }
            }
        }
    }
    entries.sort_unstable();
    let tasks: Vec<std::ops::Range<usize>> = (0..nodes.len())
        .step_by(TASK_NODES)
        .map(|start| start..(start + TASK_NODES).min(nodes.len()))
        .collect();
    runmat_cpu_execution::ordered_map(&tasks, |range| {
        range
            .clone()
            .map(|slot| {
                let node = nodes[slot];
                let p = x[node as usize];
                let own = key(
                    index(p[0], 0) as u64,
                    index(p[1], 1) as u64,
                    index(p[2], 2) as u64,
                );
                let start = entries.partition_point(|entry| entry.0 < own);
                entries[start..]
                    .iter()
                    .take_while(|entry| entry.0 == own)
                    .filter(|entry| {
                        let facet = &facets[entry.1 as usize];
                        if facet.nodes.contains(&node)
                            || owners.is_some_and(|owners| owners.joined(slot, facet.body))
                        {
                            return false;
                        }
                        let t = corners(facet, x);
                        let (a, b) = bounds(&t, reach);
                        if (0..3).any(|axis| p[axis] < a[axis] || p[axis] > b[axis]) {
                            return false;
                        }
                        let normal = cross(sub(t[1], t[0]), sub(t[2], t[0]));
                        dot(normal, normals[slot]) < -FACING * super::norm(normal)
                    })
                    .map(|entry| entry.1)
                    .collect()
            })
            .collect::<Vec<Vec<u32>>>()
    })
    .into_iter()
    .flatten()
    .collect()
}
