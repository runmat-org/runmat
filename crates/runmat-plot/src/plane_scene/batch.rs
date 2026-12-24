//! Batches: the items of one layer that draw alike, as shapes a painter can draw at any zoom. The
//! graphics card and the processor paint from the same batches.

use super::buffers::Spans;
use super::tiles::Tile;
use runmat_types::plane::{Item, Shape};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::ops::Range;
use std::sync::Arc;

/// A line's straight stretch with round ends, or a disc when both ends are one point.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Capsule {
    /// Millimeters from the tile's origin.
    pub a: [f32; 2],
    pub b: [f32; 2],
    /// How far along the whole line `a` is.
    pub start: f32,
    /// Added to half the line's width.
    pub radius: f32,
    pub tile: u32,
}

/// A triangle's corner.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Corner {
    pub at: [f32; 2],
    pub tile: u32,
}

/// One letter.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Letter {
    /// Outline (ems) to millimeters, as in [`super::text::layout::Placed::axes`].
    pub axes: [f32; 4],
    pub at: [f32; 2],
    /// First curve and curve count.
    pub curves: [u32; 2],
    /// Outline bounds in ems.
    pub bounds: [f32; 4],
    pub tile: u32,
}

/// A stretch of one buffer.
#[derive(Clone, Debug)]
pub struct Run {
    /// The tile its shapes are in; without one it always draws.
    pub tile: Option<Tile>,
    pub range: Range<u32>,
}

/// Items that draw alike.
#[derive(Debug)]
pub struct Batch {
    /// Any one of the items: all share its layer, style and width.
    pub like: Arc<Item>,
    pub fills: Vec<Run>,
    pub lines: Vec<Run>,
    /// The line is a circle's rim.
    pub rims: Vec<Run>,
    pub letters: Vec<Run>,
    /// The letters' lines as bars, for when they are too small to read.
    pub bars: Vec<Run>,
    /// Lines the font has no letters for, which the host draws.
    pub hosted: Vec<Arc<Item>>,
}

impl Batch {
    /// A batch with no shapes yet.
    pub fn new(like: Arc<Item>) -> Self {
        Self {
            like,
            fills: Vec::new(),
            lines: Vec::new(),
            rims: Vec::new(),
            letters: Vec::new(),
            bars: Vec::new(),
            hosted: Vec::new(),
        }
    }

    pub fn clear(&mut self) {
        for runs in self.runs() {
            runs.clear();
        }
        self.hosted.clear();
    }

    fn runs(&mut self) -> [&mut Vec<Run>; 5] {
        [
            &mut self.fills,
            &mut self.lines,
            &mut self.rims,
            &mut self.letters,
            &mut self.bars,
        ]
    }

    /// Adds shapes that lie in `tile`.
    pub fn add(&mut self, tile: Option<Tile>, spans: &Spans) {
        let Spans {
            fills,
            lines,
            rims,
            letters,
            bars,
        } = spans;
        for (runs, range) in (self.runs().into_iter()).zip([fills, lines, rims, letters, bars]) {
            if !range.is_empty() {
                runs.push(Run {
                    tile,
                    range: range.clone(),
                });
            }
        }
    }
}

pub fn is_finding(item: &Item) -> bool {
    matches!(item.style.as_str(), "drc" | "drc-warning")
        && matches!(item.shape, Shape::Circle { .. })
}

/// Whether two items draw alike, so one batch can hold both.
pub fn alike(a: &Item, b: &Item) -> bool {
    look(a) == look(b)
}

/// The same for two items that draw alike.
pub fn look_hash(item: &Item) -> u64 {
    let mut hasher = DefaultHasher::new();
    look(item).hash(&mut hasher);
    hasher.finish()
}

fn look(item: &Item) -> impl Hash + PartialEq + '_ {
    let text = match &item.shape {
        Shape::Text(t) => Some((t.size.to_bits(), t.lod, t.small)),
        _ => None,
    };
    (
        (&item.layer, &item.layers, &item.style),
        (item.width.map(f64::to_bits), item.net.is_some()),
        (item.kind == "drc-gap", text),
    )
}
