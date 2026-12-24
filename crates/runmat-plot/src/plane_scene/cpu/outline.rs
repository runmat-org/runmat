//! The outlines of the filled shapes. Triangles of one shape share edges that cancel out, so a pour
//! of thousands of triangles is painted from its rim alone.

use crate::plane_scene::batch::{Batch, Corner};
use crate::plane_scene::buffers::Buffers;
use std::collections::BTreeMap;
use std::ops::Range;

/// An edge as many `times` over as it adds area, less where it runs the other way.
pub(super) struct Edge {
    pub a: [f32; 2],
    pub b: [f32; 2],
    pub tile: u32,
    pub times: f32,
}

/// The outlines of the filled shapes in a plane's buffers.
#[derive(Default)]
pub(super) struct Outlines {
    /// Each run's edges, by its first corner.
    runs: BTreeMap<u32, Vec<Edge>>,
    /// The state of the buffers these are from.
    state: Option<u64>,
}

impl Outlines {
    /// Brings the outlines up to `shapes`, which `batches` draw: only the runs last written when the
    /// rest is held.
    pub fn follow<'a>(&mut self, shapes: &Buffers, batches: impl Iterator<Item = &'a Batch>) {
        if self.state == Some(shapes.state) {
            return;
        }
        if shapes.from.is_some() && shapes.from == self.state {
            for range in &shapes.corners.written {
                self.add(&shapes.corners.all, range);
            }
        } else {
            self.runs.clear();
            for run in batches.flat_map(|b| b.fills.iter().chain(&b.bars)) {
                self.add(&shapes.corners.all, &run.range);
            }
        }
        self.state = Some(shapes.state);
    }

    fn add(&mut self, corners: &[Corner], range: &Range<u32>) {
        let mut sides = Vec::new();
        corners[range.start as usize..range.end as usize]
            .chunks_exact(3)
            .for_each(|t| triangle(t, &mut sides));
        sides.sort_unstable_by_key(|(side, _)| *side);
        let mut edges = Vec::new();
        for same in sides.chunk_by(|p, q| p.0 == q.0) {
            let times: i32 = same.iter().map(|(_, way)| way).sum();
            let (tile, a, b) = same[0].0;
            if times != 0 {
                edges.push(Edge {
                    a: a.map(f32::from_bits),
                    b: b.map(f32::from_bits),
                    tile,
                    times: times as f32,
                });
            }
        }
        edges.shrink_to_fit();
        self.runs.insert(range.start, edges);
    }

    /// The edges of the shapes in a stretch of corners, which starts and ends where runs do.
    pub fn of(&self, corners: &Range<u32>) -> impl Iterator<Item = &Edge> {
        self.runs.range(corners.clone()).flat_map(|(_, run)| run)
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
