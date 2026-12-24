//! Letter outlines, advances and kerning, each read from the font file when first drawn.
//!
//! Lengths are in ems (font units over units per em), y up from the baseline.

use super::merge::boundary;
use std::collections::HashMap;
use ttf_parser::gpos::{PairAdjustment, PositioningSubtable};
use ttf_parser::{Face, GlyphId, OutlineBuilder, Tag};

/// A quadratic curve: start, control and end point. A straight line has its control point halfway.
pub type Curve = [[f32; 2]; 3];

/// One letter's place in [`PlaneFont::curves`] and its size.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Glyph {
    pub first_curve: u32,
    pub curve_count: u32,
    /// How far the pen moves on to the next letter.
    pub advance: f32,
    /// Left, bottom, right and top of the outline; all zero for a space.
    pub bounds: [f32; 4],
}

/// A font's letters as curves, with the pair kerning between them. A letter is read the first time
/// it is asked for and keeps its slot from then on.
pub struct PlaneFont {
    face: Face<'static>,
    em: f32,
    curves: Vec<Curve>,
    glyphs: Vec<Glyph>,
    ids: Vec<GlyphId>,
    by_id: HashMap<GlyphId, u16>,
    by_char: HashMap<char, Option<u16>>,
    kern_lookups: Vec<u16>,
    kerning: HashMap<(u16, u16), f32>,
}

impl PlaneFont {
    /// A TrueType file whose outlines are quadratic. `None` when it cannot be read.
    pub fn parse(bytes: &'static [u8]) -> Option<Self> {
        let face = Face::parse(bytes, 0).ok()?;
        let kern = Tag::from_bytes(b"kern");
        let mut kern_lookups: Vec<u16> = face
            .tables()
            .gpos
            .iter()
            .flat_map(|gpos| gpos.features.into_iter())
            .filter(|f| f.tag == kern)
            .flat_map(|f| f.lookup_indices)
            .collect();
        kern_lookups.sort_unstable();
        kern_lookups.dedup();
        Some(Self {
            em: f32::from(face.units_per_em()),
            face,
            curves: Vec::new(),
            glyphs: Vec::new(),
            ids: Vec::new(),
            by_id: HashMap::new(),
            by_char: HashMap::new(),
            kern_lookups,
            kerning: HashMap::new(),
        })
    }

    /// The letter for `c`; `None` when the font has none, and the host draws that line.
    pub fn slot(&mut self, c: char) -> Option<u16> {
        if let Some(slot) = self.by_char.get(&c) {
            return *slot;
        }
        let slot = self.face.glyph_index(c).map(|id| self.read(id));
        self.by_char.insert(c, slot);
        slot
    }

    fn read(&mut self, id: GlyphId) -> u16 {
        if let Some(slot) = self.by_id.get(&id) {
            return *slot;
        }
        let mut pen = Pen {
            curves: Vec::new(),
            em: self.em,
            start: [0.0; 2],
            at: [0.0; 2],
        };
        let bounds = self.face.outline_glyph(id, &mut pen);
        let outline = boundary(&pen.curves);
        self.glyphs.push(Glyph {
            first_curve: self.curves.len() as u32,
            curve_count: outline.len() as u32,
            advance: f32::from(self.face.glyph_hor_advance(id).unwrap_or(0)) / self.em,
            bounds: bounds.map_or([0.0; 4], |b| {
                [b.x_min, b.y_min, b.x_max, b.y_max].map(|v| f32::from(v) / self.em)
            }),
        });
        self.curves.extend(outline);
        let slot = (self.glyphs.len() - 1) as u16;
        self.ids.push(id);
        self.by_id.insert(id, slot);
        slot
    }

    /// The curves of every letter read so far, one letter after another. It only grows.
    pub fn curves(&self) -> &[Curve] {
        &self.curves
    }

    pub fn glyph(&self, slot: u16) -> Glyph {
        self.glyphs[usize::from(slot)]
    }

    /// The curves of one letter.
    pub fn outline(&self, slot: u16) -> &[Curve] {
        let g = self.glyph(slot);
        &self.curves[g.first_curve as usize..(g.first_curve + g.curve_count) as usize]
    }

    /// How much closer (negative) or further apart two letters sit than their advances say.
    pub fn kern(&mut self, left: u16, right: u16) -> f32 {
        if let Some(by) = self.kerning.get(&(left, right)) {
            return *by;
        }
        let [l, r] = [left, right].map(|slot| self.ids[usize::from(slot)]);
        let by = self.read_kern(l, r) / self.em;
        self.kerning.insert((left, right), by);
        by
    }

    /// The pair's kerning in font units: each lookup adds what its first table with the pair says.
    fn read_kern(&self, left: GlyphId, right: GlyphId) -> f32 {
        let Some(gpos) = self.face.tables().gpos else {
            return 0.0;
        };
        let lookups = self
            .kern_lookups
            .iter()
            .filter_map(|i| gpos.lookups.get(*i));
        lookups
            .filter_map(|lookup| {
                lookup
                    .subtables
                    .into_iter::<PositioningSubtable>()
                    .find_map(|table| {
                        let PositioningSubtable::Pair(pairs) = table else {
                            return None;
                        };
                        let at = pairs.coverage().get(left)?;
                        let (first, _) = match pairs {
                            PairAdjustment::Format1 { sets, .. } => sets.get(at)?.get(right)?,
                            PairAdjustment::Format2 {
                                classes, matrix, ..
                            } => matrix.get((classes.0.get(left), classes.1.get(right)))?,
                        };
                        Some(f32::from(first.x_advance))
                    })
            })
            .sum()
    }
}

struct Pen {
    curves: Vec<Curve>,
    em: f32,
    start: [f32; 2],
    at: [f32; 2],
}

impl Pen {
    fn quad(&mut self, control: [f32; 2], to: [f32; 2]) {
        self.curves.push([self.at, control, to]);
        self.at = to;
    }
}

impl OutlineBuilder for Pen {
    fn move_to(&mut self, x: f32, y: f32) {
        self.at = [x / self.em, y / self.em];
        self.start = self.at;
    }

    fn line_to(&mut self, x: f32, y: f32) {
        let to = [x / self.em, y / self.em];
        if to != self.at {
            let mid = [(self.at[0] + to[0]) / 2.0, (self.at[1] + to[1]) / 2.0];
            self.quad(mid, to);
        }
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        self.quad([x1 / self.em, y1 / self.em], [x / self.em, y / self.em]);
    }

    /// Two quadratics; the shipped fonts have no cubic curves.
    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let [a, b, c, d] = [
            self.at,
            [x1 / self.em, y1 / self.em],
            [x2 / self.em, y2 / self.em],
            [x / self.em, y / self.em],
        ];
        let axis = |k: usize| {
            let first = (a[k] + 3.0 * b[k]) / 4.0;
            let last = (d[k] + 3.0 * c[k]) / 4.0;
            (first, (first + last) / 2.0, last)
        };
        let (x, y) = (axis(0), axis(1));
        self.quad([x.0, y.0], [x.1, y.1]);
        self.quad([x.2, y.2], d);
    }

    fn close(&mut self) {
        let start = self.start.map(|v| v * self.em);
        self.line_to(start[0], start[1]);
        self.at = self.start;
    }
}

/// A letter as the font draws it, with its overlaps.
#[cfg(test)]
pub(super) fn raw_outline(face: &Face, c: char) -> Vec<Curve> {
    let mut pen = Pen {
        curves: Vec::new(),
        em: f32::from(face.units_per_em()),
        start: [0.0; 2],
        at: [0.0; 2],
    };
    face.outline_glyph(face.glyph_index(c).expect("letter"), &mut pen);
    pen.curves
}
