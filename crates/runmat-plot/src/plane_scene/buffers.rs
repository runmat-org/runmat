//! The shapes of a drawing in the three buffers painters read, and which parts of them an edit wrote.

use super::batch::{Capsule, Corner, Letter};
use runmat_types::plane::Item;
use std::ops::Range;
use std::sync::Arc;

/// Shapes on their way into the buffers.
#[derive(Default)]
pub struct Shapes {
    pub fills: Vec<Corner>,
    pub lines: Vec<Capsule>,
    pub rims: Vec<Capsule>,
    pub letters: Vec<Letter>,
    pub bars: Vec<Corner>,
    /// Lines the font has no letters for.
    pub hosted: Vec<Arc<Item>>,
}

impl Shapes {
    pub fn clear(&mut self) {
        self.fills.clear();
        self.lines.clear();
        self.rims.clear();
        self.letters.clear();
        self.bars.clear();
        self.hosted.clear();
    }
}

/// Where a set of shapes is in the buffers.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Spans {
    pub fills: Range<u32>,
    pub lines: Range<u32>,
    pub rims: Range<u32>,
    pub letters: Range<u32>,
    pub bars: Range<u32>,
}

/// Unused shapes not worth packing a buffer for.
const FEW: usize = 4096;

/// One buffer and the spans of it the last edit wrote.
pub struct Buffer<T> {
    pub all: Vec<T>,
    pub written: Vec<Range<u32>>,
    /// How much of it no span names.
    unused: usize,
}

impl<T> Default for Buffer<T> {
    fn default() -> Self {
        Self {
            all: Vec::new(),
            written: Vec::new(),
            unused: 0,
        }
    }
}

impl<T: Copy> Buffer<T> {
    /// Writes `new` over the stretch `old` if it fits there, else at the end.
    fn put(&mut self, old: &Range<u32>, new: &[T]) -> Range<u32> {
        let start = if new.len() <= old.len() {
            self.all[old.start as usize..][..new.len()].copy_from_slice(new);
            self.unused += old.len() - new.len();
            old.start
        } else {
            self.unused += old.len();
            if self.all.capacity() - self.all.len() < new.len() {
                // A quarter more each time, not twice as much: a large drawing's buffers are most
                // of what it holds.
                self.all.reserve_exact(new.len().max(self.all.len() / 4));
            }
            self.all.extend_from_slice(new);
            (self.all.len() - new.len()) as u32
        };
        let range = start..start + new.len() as u32;
        if !new.is_empty() {
            self.written.push(range.clone());
        }
        range
    }

    /// Makes room for what `other` uses.
    fn fit(&mut self, other: &Self) {
        self.all.reserve_exact(other.all.len() - other.unused);
    }

    fn is_sparse(&self) -> bool {
        self.unused > FEW + self.all.len() / 4
    }
}

/// The three buffers, with what a painter needs to bring its copy of them up to date.
#[derive(Default)]
pub struct Buffers {
    pub capsules: Buffer<Capsule>,
    pub corners: Buffer<Corner>,
    pub letters: Buffer<Letter>,
    /// The number of this state of the buffers. No two states of a plane share one.
    pub state: u64,
    /// The state the written stretches start from; `None` when the whole was written.
    pub from: Option<u64>,
}

impl Buffers {
    /// Starts an edit that ends in the state numbered `state`.
    pub fn begin(&mut self, state: u64) {
        self.from = Some(self.state);
        self.state = state;
        self.capsules.written.clear();
        self.corners.written.clear();
        self.letters.written.clear();
    }

    /// Writes shapes in the place of `old`.
    pub fn put(&mut self, old: &Spans, new: &Shapes) -> Spans {
        Spans {
            fills: self.corners.put(&old.fills, &new.fills),
            lines: self.capsules.put(&old.lines, &new.lines),
            rims: self.capsules.put(&old.rims, &new.rims),
            letters: self.letters.put(&old.letters, &new.letters),
            bars: self.corners.put(&old.bars, &new.bars),
        }
    }

    /// Leaves the stretch to be closed by the next packing.
    pub fn drop(&mut self, old: &Spans) {
        self.corners.unused += old.fills.len() + old.bars.len();
        self.capsules.unused += old.lines.len() + old.rims.len();
        self.letters.unused += old.letters.len();
    }

    /// Whether a quarter of any buffer is unused.
    pub fn is_sparse(&self) -> bool {
        self.corners.is_sparse() || self.capsules.is_sparse() || self.letters.is_sparse()
    }

    /// Puts the shapes one after another in the order given, with nothing left between them.
    pub fn pack<'a>(&mut self, order: impl Iterator<Item = &'a mut Spans>) {
        let mut next = Buffers {
            state: self.state,
            ..Buffers::default()
        };
        next.capsules.fit(&self.capsules);
        next.corners.fit(&self.corners);
        next.letters.fit(&self.letters);
        for spans in order {
            copy(&self.corners, &mut next.corners, &mut spans.fills);
            copy(&self.capsules, &mut next.capsules, &mut spans.lines);
            copy(&self.capsules, &mut next.capsules, &mut spans.rims);
            copy(&self.letters, &mut next.letters, &mut spans.letters);
            copy(&self.corners, &mut next.corners, &mut spans.bars);
        }
        *self = next;
    }
}

fn copy<T: Copy>(from: &Buffer<T>, to: &mut Buffer<T>, span: &mut Range<u32>) {
    let start = to.all.len() as u32;
    to.all
        .extend_from_slice(&from.all[span.start as usize..span.end as usize]);
    *span = start..to.all.len() as u32;
}
