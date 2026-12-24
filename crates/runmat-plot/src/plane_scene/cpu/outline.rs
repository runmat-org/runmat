//! The outlines of the filled shapes. Triangles of one shape share edges that cancel out, so a pour
//! of thousands of triangles is painted from its rim alone.

use crate::plane_scene::batch::{Batches, Corner};
use std::ops::Range;

/// An edge as many `times` over as it adds area, less where it runs the other way.
pub(super) struct Edge {
    pub a: [f32; 2],
    pub b: [f32; 2],
    pub tile: u32,
    pub times: f32,
}

/// The outlines of a set of batches.
#[derive(Default)]
pub(super) struct Outlines {
    edges: Vec<Edge>,
    /// Each run's first corner and first edge, in order.
    starts: Vec<[u32; 2]>,
}

impl Outlines {
    pub fn new(shapes: &Batches) -> Self {
        let runs = shapes
            .list
            .iter()
            .flat_map(|b| b.fills.iter().chain(&b.bars));
        let mut runs: Vec<Range<u32>> = runs.map(|r| r.range.clone()).collect();
        runs.sort_unstable_by_key(|r| r.start);
        let mut out = Self::default();
        let mut sides = Vec::new();
        for run in runs {
            out.starts.push([run.start, out.edges.len() as u32]);
            sides.clear();
            let corners = &shapes.corners[run.start as usize..run.end as usize];
            corners
                .chunks_exact(3)
                .for_each(|t| triangle(t, &mut sides));
            sides.sort_unstable_by_key(|(side, _)| *side);
            for same in sides.chunk_by(|p, q| p.0 == q.0) {
                let times: i32 = same.iter().map(|(_, way)| way).sum();
                let (tile, a, b) = same[0].0;
                if times != 0 {
                    out.edges.push(Edge {
                        a: a.map(f32::from_bits),
                        b: b.map(f32::from_bits),
                        tile,
                        times: times as f32,
                    });
                }
            }
        }
        out
    }

    /// The edges of the shapes in a stretch of corners, which starts and ends where runs do.
    pub fn of(&self, corners: &Range<u32>) -> &[Edge] {
        let edge = |corner: u32| {
            let run = self.starts.partition_point(|[first, _]| *first < corner);
            self.starts
                .get(run)
                .map_or(self.edges.len(), |s| s[1] as usize)
        };
        &self.edges[edge(corners.start)..edge(corners.end)]
    }
}

type Side = (u32, [u32; 2], [u32; 2]);

/// A triangle's sides, each named from its lower end so that both ways along it have one name.
fn triangle(corners: &[Corner], sides: &mut Vec<(Side, i32)>) {
    let [a, b, c] = [0, 1, 2].map(|k| corners[k].at);
    let turn = f64::from(b[0] - a[0]) * f64::from(c[1] - a[1])
        - f64::from(b[1] - a[1]) * f64::from(c[0] - a[0]);
    // An edge climbing the view adds the area to its right, so shapes run clockwise.
    let way = if turn > 0.0 { -1 } else { 1 };
    for (p, q) in [(a, b), (b, c), (c, a)] {
        // Adding zero makes -0 the 0 it equals.
        let [p, q] = [p, q].map(|v| v.map(|v| (v + 0.0).to_bits()));
        let tile = corners[0].tile;
        match p.cmp(&q) {
            std::cmp::Ordering::Less => sides.push(((tile, p, q), way)),
            std::cmp::Ordering::Greater => sides.push(((tile, q, p), -way)),
            std::cmp::Ordering::Equal => {}
        }
    }
}
