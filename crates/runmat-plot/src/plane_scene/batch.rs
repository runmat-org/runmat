//! A drawing cut into batches: the items of one layer that draw alike, as shapes a painter can
//! draw at any zoom. The graphics card and the processor paint from the same batches.

use super::style;
use super::text::{font::PlaneFont, layout};
use runmat_types::plane::{Bounds, Item, Shape, SmallText, Text};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

/// The grid's cells across and down. Shapes wider than a cell are in the cell [`WIDE`].
const TILES: usize = 16;
pub const WIDE: u32 = (TILES * TILES) as u32;
/// Shapes given in device pixels.
pub const SCREEN: u32 = WIDE + 1;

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
    /// Outline (ems) to millimeters, as in [`layout::Placed::axes`].
    pub axes: [f32; 4],
    pub at: [f32; 2],
    /// First curve and curve count.
    pub curves: [u32; 2],
    /// Outline bounds in ems.
    pub bounds: [f32; 4],
    pub tile: u32,
}

/// A stretch of one buffer inside one tile.
#[derive(Clone, Debug)]
pub struct Run {
    pub tile: u32,
    pub range: Range<u32>,
}

/// Items that draw alike.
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

/// Every batch's shapes, in three buffers.
#[derive(Default)]
pub struct Batches {
    pub list: Vec<Batch>,
    pub capsules: Vec<Capsule>,
    pub corners: Vec<Corner>,
    pub letters: Vec<Letter>,
}

impl Batches {
    /// Adds another set after this one.
    pub fn join(&mut self, other: Batches) {
        let capsules = self.capsules.len() as u32;
        let corners = self.corners.len() as u32;
        let letters = self.letters.len() as u32;
        self.capsules.extend(other.capsules);
        self.corners.extend(other.corners);
        self.letters.extend(other.letters);
        for mut batch in other.list {
            for (runs, by) in [
                (&mut batch.fills, corners),
                (&mut batch.bars, corners),
                (&mut batch.lines, capsules),
                (&mut batch.rims, capsules),
                (&mut batch.letters, letters),
            ] {
                for run in runs {
                    run.range = run.range.start + by..run.range.end + by;
                }
            }
            self.list.push(batch);
        }
    }
}

/// The tile grid over a drawing's bounds.
#[derive(Clone, Copy, Debug, Default)]
pub struct Tiles {
    bounds: Bounds,
}

impl Tiles {
    pub fn new(bounds: Bounds) -> Self {
        Self { bounds }
    }

    fn step(&self) -> [f64; 2] {
        let b = &self.bounds;
        [b.max_x - b.min_x, b.max_y - b.min_y].map(|v| (v / TILES as f64).max(1e-6))
    }

    fn cell(&self, x: f64, y: f64) -> [usize; 2] {
        let step = self.step();
        [
            (x - self.bounds.min_x) / step[0],
            (y - self.bounds.min_y) / step[1],
        ]
        .map(|v| v.clamp(0.0, (TILES - 1) as f64) as usize)
    }

    /// The tile a shape's middle is in. A shape larger than a tile is in the one that always draws.
    fn of(&self, [x0, y0, x1, y1]: [f64; 4]) -> u32 {
        let step = self.step();
        if x1 - x0 > step[0] || y1 - y0 > step[1] {
            return WIDE;
        }
        let at = self.cell((x0 + x1) / 2.0, (y0 + y1) / 2.0);
        (at[1] * TILES + at[0]) as u32
    }

    /// A tile's middle, which its shapes are measured from.
    pub fn origin(&self, tile: u32) -> [f64; 2] {
        let b = &self.bounds;
        if tile >= WIDE {
            return [(b.min_x + b.max_x) / 2.0, (b.min_y + b.max_y) / 2.0];
        }
        let step = self.step();
        let at = [tile as usize % TILES, tile as usize / TILES];
        [
            b.min_x + (at[0] as f64 + 0.5) * step[0],
            b.min_y + (at[1] as f64 + 0.5) * step[1],
        ]
    }

    /// Whether a tile's shapes can show in the window: they reach up to half a tile past it. Shapes
    /// past the bounds are in the edge tiles.
    pub fn seen(&self, tile: u32, [x0, y0, x1, y1]: [f64; 4]) -> bool {
        if tile >= WIDE {
            return true;
        }
        let at = [tile as usize % TILES, tile as usize / TILES];
        let [w, h] = self.step().map(|v| v / 2.0);
        let (low, high) = (self.cell(x0 - w, y0 - h), self.cell(x1 + w, y1 + h));
        (0..2).all(|k| (low[k]..=high[k]).contains(&at[k]))
    }
}

/// The box an item's ink stays in. Text can be turned, so its box goes the whole line around its anchor.
fn reach(item: &Item) -> [f64; 4] {
    match &item.shape {
        Shape::Text(t) => {
            let r = (t.text.chars().count() + 1) as f64 * t.size;
            [t.x - r, t.y - r, t.x + r, t.y + r]
        }
        _ => super::pick::item_box(item),
    }
}

#[derive(Default)]
struct Parts {
    corners: Vec<Corner>,
    lines: Vec<Capsule>,
    rims: Vec<Capsule>,
    letters: Vec<Letter>,
    bars: Vec<Corner>,
    hosted: Vec<Arc<Item>>,
}

pub fn is_finding(item: &Item) -> bool {
    matches!(item.style.as_str(), "drc" | "drc-warning")
        && matches!(item.shape, Shape::Circle { .. })
}

/// Batches in the order their first item appears. With `accented`, consecutive items only are put
/// together, so they draw one over the other, and every shape gets a line to carry the accent.
pub fn batches(
    items: impl Iterator<Item = Arc<Item>>,
    tiles: &Tiles,
    font: &mut PlaneFont,
    accented: bool,
) -> Batches {
    let mut out = Batches::default();
    let mut at: HashMap<String, usize> = HashMap::new();
    let mut parts: Vec<(Arc<Item>, HashMap<u32, Parts>)> = Vec::new();
    let mut last = String::new();
    for item in items {
        let key = key(&item);
        if accented && key != last {
            at.clear();
            last.clone_from(&key);
        }
        let tile = tiles.of(reach(&item));
        let origin = tiles.origin(tile);
        let i = *at.entry(key).or_insert_with(|| {
            parts.push((item.clone(), HashMap::new()));
            parts.len() - 1
        });
        let whole = Shaper {
            tile,
            origin,
            tiles,
            parts: &mut parts[i].1,
        };
        if !whole.add(&item, font, accented) {
            parts[i].1.entry(tile).or_default().hosted.push(item);
        }
    }
    for (like, by_tile) in parts {
        let mut by_tile: Vec<_> = by_tile.into_iter().collect();
        by_tile.sort_by_key(|(tile, _)| *tile);
        let mut batch = Batch {
            like,
            fills: Vec::new(),
            lines: Vec::new(),
            rims: Vec::new(),
            letters: Vec::new(),
            bars: Vec::new(),
            hosted: Vec::new(),
        };
        for (tile, p) in by_tile {
            put(&mut batch.fills, tile, &mut out.corners, p.corners);
            put(&mut batch.lines, tile, &mut out.capsules, p.lines);
            put(&mut batch.rims, tile, &mut out.capsules, p.rims);
            put(&mut batch.letters, tile, &mut out.letters, p.letters);
            put(&mut batch.bars, tile, &mut out.corners, p.bars);
            batch.hosted.extend(p.hosted);
        }
        out.list.push(batch);
    }
    out
}

fn put<T>(runs: &mut Vec<Run>, tile: u32, all: &mut Vec<T>, new: Vec<T>) {
    if new.is_empty() {
        return;
    }
    let first = all.len() as u32;
    all.extend(new);
    runs.push(Run {
        tile,
        range: first..all.len() as u32,
    });
}

fn key(item: &Item) -> String {
    let text = match &item.shape {
        Shape::Text(t) => format!("{}|{}|{:?}", t.size, t.lod, t.small),
        _ => String::new(),
    };
    format!(
        "{}|{}|{}|{:?}|{}|{}|{text}",
        item.layer,
        item.layers.join(","),
        item.style,
        item.width,
        item.net.is_some(),
        item.kind == "drc-gap",
    )
}

struct Shaper<'a> {
    tile: u32,
    origin: [f64; 2],
    tiles: &'a Tiles,
    parts: &'a mut HashMap<u32, Parts>,
}

impl Shaper<'_> {
    fn local(&self, x: f64, y: f64) -> [f32; 2] {
        [(x - self.origin[0]) as f32, (y - self.origin[1]) as f32]
    }

    /// The parts of the item's own tile.
    fn own(&mut self) -> &mut Parts {
        self.parts.entry(self.tile).or_default()
    }

    /// Where a piece of the item goes. A pour or a long outline is larger than a tile, so its pieces
    /// go in the tiles they are in and only the ones in view are drawn. Their points stay measured
    /// from the item's own tile, so pieces that share an edge keep the same edge.
    fn piece(&mut self, corners: &[[f32; 2]]) -> &mut Parts {
        let mut tile = self.tile;
        if tile >= WIDE {
            let [mut low, mut high] = [corners[0]; 2];
            for p in corners {
                (low, high) = (
                    [low[0].min(p[0]), low[1].min(p[1])],
                    [high[0].max(p[0]), high[1].max(p[1])],
                );
            }
            let at = |p: [f32; 2], k: usize| self.origin[k] + f64::from(p[k]);
            tile = (self.tiles).of([at(low, 0), at(low, 1), at(high, 0), at(high, 1)]);
        }
        self.parts.entry(tile).or_default()
    }

    /// Adds the item's shapes; false when the font lacks one of its letters.
    fn add(mut self, item: &Item, font: &mut PlaneFont, accented: bool) -> bool {
        let paint = style::paint(item, &HashMap::new());
        let (fill, line) = (paint.fill.is_some(), paint.line.is_some() || accented);
        match &item.shape {
            Shape::Rect { x, y, w, h } => {
                let ring = vec![*x, *y, x + w, *y, x + w, y + h, *x, y + h];
                self.rings(std::slice::from_ref(&ring), true, fill, line);
            }
            Shape::Circle { x, y, r } => {
                let rim = Capsule {
                    a: self.local(*x, *y),
                    b: self.local(*x, *y),
                    start: 0.0,
                    radius: *r as f32,
                    tile: self.tile,
                };
                if fill {
                    // Triangles, so a disc joins the pads and pours it draws with.
                    let ring = circle(*x, *y, *r);
                    self.rings(std::slice::from_ref(&ring), true, true, false);
                }
                if line {
                    self.own().rims.push(rim);
                }
            }
            Shape::Polyline { points, closed } => {
                self.rings(std::slice::from_ref(points), *closed, fill, line);
            }
            Shape::Polygon { rings } => self.rings(rings, true, fill, line),
            Shape::Text(text) => return self.text(text, font),
        }
        true
    }

    fn rings(&mut self, rings: &[Vec<f64>], closed: bool, fill: bool, line: bool) {
        if fill {
            self.fill(rings);
        }
        if !line {
            return;
        }
        for ring in rings {
            let mut points: Vec<[f32; 2]> = ring
                .chunks_exact(2)
                .map(|p| self.local(p[0], p[1]))
                .collect();
            if closed {
                points.extend(points.first().copied());
            }
            let mut start = 0.0;
            for pair in points.windows(2) {
                let [a, b] = [pair[0], pair[1]];
                let length = (b[0] - a[0]).hypot(b[1] - a[1]);
                if length > 0.0 || points.len() == 2 {
                    let tile = self.tile;
                    self.piece(&[a, b]).lines.push(Capsule {
                        a,
                        b,
                        start,
                        radius: 0.0,
                        tile,
                    });
                }
                start += length;
            }
        }
    }

    fn fill(&mut self, rings: &[Vec<f64>]) {
        let tile = self.tile;
        let points: Vec<Vec<[f32; 2]>> = rings
            .iter()
            .map(|r| r.chunks_exact(2).map(|p| self.local(p[0], p[1])).collect())
            .collect();
        if let [ring] = points.as_slice() {
            if convex(ring) {
                for pair in ring[1..].windows(2) {
                    let triangle = [ring[0], pair[0], pair[1]];
                    self.piece(&triangle)
                        .corners
                        .extend(triangle.map(|at| Corner { at, tile }));
                }
                return;
            }
        }
        for triangle in super::fill::triangles(&points).chunks_exact(3) {
            let corners = triangle.iter().map(|at| Corner { at: *at, tile });
            self.piece(triangle).corners.extend(corners);
        }
    }

    fn text(&mut self, text: &Text, font: &mut PlaneFont) -> bool {
        let at = self.local(text.x, text.y);
        let line = layout::Line::from(text);
        if text.small == SmallText::Bar {
            let ring = layout::bar(&line).map(|p| [at[0] + p[0] as f32, at[1] + p[1] as f32]);
            let corners = [0, 1, 2, 0, 2, 3].map(|i| Corner {
                at: ring[i],
                tile: self.tile,
            });
            self.own().bars.extend(corners);
        }
        let Some(placed) = layout::place(font, &line) else {
            return false;
        };
        for p in placed {
            let glyph = font.glyph(p.slot);
            let tile = self.tile;
            self.own().letters.push(Letter {
                axes: p.axes.map(|v| v as f32),
                at: [at[0] + p.at[0] as f32, at[1] + p.at[1] as f32],
                curves: [glyph.first_curve, glyph.curve_count],
                bounds: glyph.bounds,
                tile,
            });
        }
        true
    }
}

fn circle(x: f64, y: f64, r: f64) -> Vec<f64> {
    const SIDES: usize = 48;
    (0..SIDES)
        .flat_map(|k| {
            let (sin, cos) = (k as f64 / SIDES as f64 * std::f64::consts::TAU).sin_cos();
            [x + r * cos, y + r * sin]
        })
        .collect()
}

/// Whether the ring turns one way all along, once around.
fn convex(ring: &[[f32; 2]]) -> bool {
    let n = ring.len();
    let turn = |i: usize| {
        let [a, b, c] = [ring[i], ring[(i + 1) % n], ring[(i + 2) % n]].map(|p| p.map(f64::from));
        (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
    };
    let along = |i: usize| ring[(i + 1) % n][0] - ring[i][0];
    let mut back = 0;
    let mut way = 0.0;
    for i in 0..n {
        let next = along(i);
        if next != 0.0 {
            back += i32::from(next * way < 0.0);
            way = next;
        }
    }
    n >= 3 && back <= 2 && ((0..n).all(|i| turn(i) >= 0.0) || (0..n).all(|i| turn(i) <= 0.0))
}
