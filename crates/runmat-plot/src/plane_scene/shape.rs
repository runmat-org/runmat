//! An item's shapes: its fill as triangles, its lines as capsules, its letters from their outlines.

use super::batch::{Capsule, Corner, Letter};
use super::buffers::Shapes;
use super::style;
use super::text::{font::PlaneFont, layout};
use super::tiles::{Tile, Tiles};
use runmat_types::plane::{Item, Shape, SmallText, Text};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// An outline with more corners than this is cut into pieces when it is larger than a tile.
const CUT: usize = 32;

/// Whether an item in `tile` is cut into pieces, so that a view draws only the ones near it.
pub fn is_cut(item: &Item, tile: &Tile, tiles: &Tiles) -> bool {
    let corners = match &item.shape {
        Shape::Polyline { points, .. } => points.len() / 2,
        Shape::Polygon { rings } => rings.iter().map(|r| r.len() / 2).sum(),
        _ => 0,
    };
    corners > CUT && tiles.large(tile)
}

/// Adds an item's shapes to `into`, measured from the tile numbered `number`. With `accented`, every
/// shape gets a line to carry the accent.
pub fn add(
    item: &Arc<Item>,
    (tile, number): (&Tile, u32),
    font: &mut PlaneFont,
    accented: bool,
    into: &mut Shapes,
) {
    let mut shaper = Shaper {
        number,
        origin: tile.origin(),
        into: Target::Whole(into),
    };
    if !shaper.add(item, font, accented) {
        into.hosted.push(item.clone());
    }
}

/// The shapes of an item that is cut, by the tile each piece is in. Their points are all measured
/// from the item's own tile, so pieces that share an edge keep the same edge.
pub fn pieces(
    item: &Item,
    (tile, number): (&Tile, u32),
    tiles: &Tiles,
    font: &mut PlaneFont,
) -> BTreeMap<Tile, Shapes> {
    let mut pieces = BTreeMap::new();
    let mut shaper = Shaper {
        number,
        origin: tile.origin(),
        into: Target::Pieces(tiles, &mut pieces),
    };
    shaper.add(item, font, false);
    pieces
}

enum Target<'a> {
    Whole(&'a mut Shapes),
    Pieces(&'a Tiles, &'a mut BTreeMap<Tile, Shapes>),
}

struct Shaper<'a> {
    number: u32,
    origin: [f64; 2],
    into: Target<'a>,
}

impl Shaper<'_> {
    fn local(&self, x: f64, y: f64) -> [f32; 2] {
        [(x - self.origin[0]) as f32, (y - self.origin[1]) as f32]
    }

    /// Where a whole item goes, or the piece of a cut one with these corners.
    fn piece(&mut self, corners: &[[f32; 2]]) -> &mut Shapes {
        match &mut self.into {
            Target::Whole(shapes) => shapes,
            Target::Pieces(tiles, pieces) => {
                let [mut low, mut high] = [corners[0]; 2];
                for p in corners {
                    (low, high) = (
                        [low[0].min(p[0]), low[1].min(p[1])],
                        [high[0].max(p[0]), high[1].max(p[1])],
                    );
                }
                let at = |p: [f32; 2], k: usize| self.origin[k] + f64::from(p[k]);
                let tile = tiles.of([at(low, 0), at(low, 1), at(high, 0), at(high, 1)]);
                pieces.entry(tile).or_default()
            }
        }
    }

    /// False when the font lacks one of the item's letters.
    fn add(&mut self, item: &Item, font: &mut PlaneFont, accented: bool) -> bool {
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
                    tile: self.number,
                };
                if fill {
                    // Triangles, so a disc joins the pads and pours it draws with.
                    let ring = circle(*x, *y, *r);
                    self.rings(std::slice::from_ref(&ring), true, true, false);
                }
                if line {
                    self.piece(&[rim.a]).rims.push(rim);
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
                    let tile = self.number;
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
        let tile = self.number;
        let points: Vec<Vec<[f32; 2]>> = rings
            .iter()
            .map(|r| r.chunks_exact(2).map(|p| self.local(p[0], p[1])).collect())
            .collect();
        if let [ring] = points.as_slice() {
            if convex(ring) {
                for pair in ring[1..].windows(2) {
                    let triangle = [ring[0], pair[0], pair[1]];
                    self.piece(&triangle)
                        .fills
                        .extend(triangle.map(|at| Corner { at, tile }));
                }
                return;
            }
        }
        for triangle in super::fill::triangles(&points).chunks_exact(3) {
            let corners = triangle.iter().map(|at| Corner { at: *at, tile });
            self.piece(triangle).fills.extend(corners);
        }
    }

    fn text(&mut self, text: &Text, font: &mut PlaneFont) -> bool {
        let at = self.local(text.x, text.y);
        let line = layout::Line::from(text);
        if text.small == SmallText::Bar {
            let ring = layout::bar(&line).map(|p| [at[0] + p[0] as f32, at[1] + p[1] as f32]);
            let corners = [0, 1, 2, 0, 2, 3].map(|i| Corner {
                at: ring[i],
                tile: self.number,
            });
            self.piece(&[at]).bars.extend(corners);
        }
        let Some(placed) = layout::place(font, &line) else {
            return false;
        };
        for p in placed {
            let glyph = font.glyph(p.slot);
            let tile = self.number;
            self.piece(&[at]).letters.push(Letter {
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
