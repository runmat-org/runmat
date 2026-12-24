//! What lies under a point, worked out on the drawing's own 64-bit shapes.

use runmat_types::plane::{Item, Shape, TextAnchor};
use std::collections::HashMap;

/// The index's cell, in millimeters.
const CELL: f64 = 5.0;

/// Items' slots by the cells their boxes touch.
#[derive(Default)]
pub struct PickIndex {
    cells: HashMap<(i64, i64), Vec<u32>>,
}

/// The cells between two points.
fn cells([x0, y0, x1, y1]: [f64; 4]) -> impl Iterator<Item = (i64, i64)> {
    let cell = |v: f64| (v / CELL).floor() as i64;
    let down = cell(y0)..=cell(y1);
    (cell(x0)..=cell(x1)).flat_map(move |x| down.clone().map(move |y| (x, y)))
}

impl PickIndex {
    pub fn add(&mut self, slot: u32, item: &Item) {
        for cell in cells(item_box(item)) {
            self.cells.entry(cell).or_default().push(slot);
        }
    }

    pub fn remove(&mut self, slot: u32, item: &Item) {
        for cell in cells(item_box(item)) {
            let here = self.cells.get_mut(&cell).expect("the item was added");
            here.retain(|other| *other != slot);
            if here.is_empty() {
                self.cells.remove(&cell);
            }
        }
    }

    /// The places of the items at a point, within `slop` of strokes: the smallest kind first, and of
    /// one kind the last drawn first. `held` gives a slot's item and its place in the drawing.
    pub fn at<'a>(
        &self,
        [x, y]: [f64; 2],
        slop: f64,
        held: impl Fn(u32) -> Option<(&'a Item, u32)>,
    ) -> Vec<u32> {
        let near = cells([x - slop, y - slop, x + slop, y + slop]);
        let mut slots: Vec<u32> = near
            .filter_map(|cell| self.cells.get(&cell))
            .flatten()
            .copied()
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let mut found: Vec<_> = (slots.into_iter())
            .filter_map(held)
            .filter(|(item, _)| hits(item, x, y, slop))
            .map(|(item, place)| (rank(&item.kind), std::cmp::Reverse(place)))
            .collect();
        found.sort_unstable();
        found.into_iter().map(|(_, place)| place.0).collect()
    }
}

fn rank(kind: &str) -> u8 {
    match kind {
        "pin" | "pad" | "via" => 0,
        "dimension" | "track" | "annotation" => 1,
        "net" | "text" | "edge" | "bend" => 2,
        "component" | "sheet_symbol" | "view" | "room" => 3,
        "zone" | "keepout" | "coverlay" => 4,
        "board_area" => 6,
        _ => 5,
    }
}

/// Kinds that pick anywhere inside their outline; the others pick near the line.
fn picks_inside(kind: &str) -> bool {
    matches!(
        kind,
        "pad"
            | "zone"
            | "component"
            | "keepout"
            | "bend"
            | "coverlay"
            | "stiffener"
            | "tape"
            | "board_area"
    )
}

/// Left, bottom, right and top, a stroke's width included.
pub fn item_box(item: &Item) -> [f64; 4] {
    match &item.shape {
        Shape::Rect { x, y, w, h } => [*x, *y, x + w, y + h],
        Shape::Circle { x, y, r } => [x - r, y - r, x + r, y + r],
        Shape::Text(t) => {
            // Characters count as UTF-16 units, as the layouts count them.
            let run = t.text.encode_utf16().count() as f64 * t.size * 0.6;
            let left = match t.anchor {
                TextAnchor::Start => t.x,
                TextAnchor::Middle => t.x - run / 2.0,
                TextAnchor::End => t.x - run,
            };
            [left, t.y, left + run, t.y + t.size]
        }
        Shape::Polyline { points, .. } => around(points.chunks_exact(2), item.width),
        Shape::Polygon { rings } => {
            around(rings.iter().flat_map(|r| r.chunks_exact(2)), item.width)
        }
    }
}

fn around<'a>(points: impl Iterator<Item = &'a [f64]>, width: Option<f64>) -> [f64; 4] {
    let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for p in points {
        b = [
            b[0].min(p[0]),
            b[1].min(p[1]),
            b[2].max(p[0]),
            b[3].max(p[1]),
        ];
    }
    let half = width.unwrap_or(0.0) / 2.0;
    if b[0] > b[2] {
        return [0.0, 0.0, -CELL * 2.0, -CELL * 2.0];
    }
    [b[0] - half, b[1] - half, b[2] + half, b[3] + half]
}

fn hits(item: &Item, x: f64, y: f64, slop: f64) -> bool {
    match &item.shape {
        Shape::Circle { x: cx, y: cy, r } => (x - cx).hypot(y - cy) <= r + slop,
        Shape::Rect { x: x0, y: y0, w, h } => {
            let edge = (x - x0).min(x0 + w - x).min(y - y0).min(y0 + h - y);
            // Sheets and rooms pick on their border, so what sits inside them stays in reach.
            let border = matches!(item.kind.as_str(), "sheet" | "room");
            edge >= -slop && (!border || edge <= slop * 2.0)
        }
        Shape::Text(_) => {
            let b = item_box(item);
            x >= b[0] - slop && x <= b[2] + slop && y >= b[1] - slop && y <= b[3] + slop
        }
        Shape::Polygon { rings } => inside(rings, x, y),
        Shape::Polyline { points, closed } => {
            let closed = *closed;
            if closed && picks_inside(&item.kind) && inside(std::slice::from_ref(points), x, y) {
                return true;
            }
            let reach = slop + item.width.unwrap_or(0.0) / 2.0;
            let n = points.len() / 2;
            let near = |i: usize, j: usize| {
                let [a, b] = [i, j].map(|k| [points[k * 2], points[k * 2 + 1]]);
                distance(x, y, a, b)
            };
            (1..n).any(|i| near(i - 1, i) <= reach) || (closed && n > 2 && near(n - 1, 0) <= slop)
        }
    }
}

fn distance(x: f64, y: f64, a: [f64; 2], b: [f64; 2]) -> f64 {
    let d = [b[0] - a[0], b[1] - a[1]];
    let len = d[0] * d[0] + d[1] * d[1];
    let t = if len > 0.0 {
        (((x - a[0]) * d[0] + (y - a[1]) * d[1]) / len).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (x - (a[0] + t * d[0])).hypot(y - (a[1] + t * d[1]))
}

/// Even-odd, so a point in a hole is outside.
fn inside(rings: &[Vec<f64>], x: f64, y: f64) -> bool {
    let mut inside = false;
    for ring in rings {
        let n = ring.len() / 2;
        for i in 0..n {
            let j = (i + n - 1) % n;
            let [xi, yi, xj, yj] = [ring[i * 2], ring[i * 2 + 1], ring[j * 2], ring[j * 2 + 1]];
            if (yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi {
                inside = !inside;
            }
        }
    }
    inside
}
