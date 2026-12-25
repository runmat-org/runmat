//! Free places for new parts in their channel's room: inside the room's outline and clear of
//! every part on the board and of the parts placed before.

use crate::geom::poly::Polygon;
use crate::geom::{mm, Coord, Point, Rect, Transform};
use crate::ids::Uuid;
use crate::layout::{pad_prim, Board};
use crate::library::Pool;

/// The space between two parts: wide where the room has it, down to courtyards that touch.
const GAPS_UM: [Coord; 4] = [1000, 500, 250, 0];

/// A package's courtyard and pads about its origin.
pub(super) fn package_box(pool: &Pool, u: Option<Uuid>) -> Rect {
    let nominal = Rect::new(Point::new(-mm(1.0), -mm(1.0)), Point::new(mm(1.0), mm(1.0)));
    let Some(p) = u.and_then(|u| pool.packages.get(&u)) else {
        return nominal;
    };
    let origin = Transform::new(Point::new(0, 0), 0.0, false);
    let courtyard = Rect::from_points(p.courtyard.iter().flatten().copied());
    let all = p
        .pads
        .iter()
        .fold(courtyard, |r, d| r.union(pad_prim(d, &origin).bbox()));
    if all.is_empty() {
        nominal
    } else {
        all
    }
}

/// The parts' boxes a new part has to clear.
pub(super) struct Taken(Vec<Rect>);

impl Taken {
    pub(super) fn new(board: &Board) -> Self {
        Taken(board.footprints.values().map(|f| f.bbox()).collect())
    }

    /// Where the origin of a part with box `part` goes in `room`, and that place taken; `None`
    /// when it fits nowhere. Any free place can be slid down and left until it meets the room's
    /// edge or another part, so those are the places tried.
    pub(super) fn place(&mut self, room: &Polygon, part: Rect) -> Option<Point> {
        let area = room.bbox();
        let near: Vec<Rect> = self
            .0
            .iter()
            .filter(|r| r.intersects(&area.inflate(mm(1.0))))
            .copied()
            .collect();
        let (w, h) = (part.width(), part.height());
        let corners: Vec<Point> = room.rings().flatten().copied().collect();
        let min = GAPS_UM.iter().find_map(|um| {
            let gap = um * 1000;
            let starts = |edges: Vec<Coord>, after: Vec<Coord>, last: Coord| {
                let mut all: Vec<Coord> = edges.into_iter().chain(after).collect();
                all.retain(|v| *v <= last);
                all.sort_unstable();
                all.dedup();
                all
            };
            let ys = starts(
                corners.iter().map(|p| p.y + gap).collect(),
                near.iter().map(|r| r.max.y + gap).collect(),
                area.max.y - gap - h,
            );
            let xs = starts(
                corners.iter().map(|p| p.x + gap).collect(),
                near.iter().map(|r| r.max.x + gap).collect(),
                area.max.x - gap - w,
            );
            ys.into_iter().find_map(|y| {
                // The parts level with this row.
                let level: Vec<&Rect> = near
                    .iter()
                    .filter(|r| r.min.y < y + h + gap && y - gap < r.max.y)
                    .collect();
                xs.iter().map(|x| Point::new(*x, y)).find(|at| {
                    let space = Rect::new(*at, Point::new(at.x + w, at.y + h)).inflate(gap);
                    !level
                        .iter()
                        .any(|r| r.min.x < space.max.x && space.min.x < r.max.x)
                        && holds(room, &space)
                })
            })
        })?;
        self.0
            .push(Rect::new(min, Point::new(min.x + w, min.y + h)));
        Some(min - part.min)
    }
}

/// Whether `r` lies in `outline`, edges included.
fn holds(outline: &Polygon, r: &Rect) -> bool {
    let corners = [
        r.min,
        Point::new(r.max.x, r.min.y),
        r.max,
        Point::new(r.min.x, r.max.y),
    ];
    corners.iter().all(|c| outline.contains(*c) != Some(false))
        && !outline
            .rings()
            .any(|ring| (0..ring.len()).any(|i| enters(ring[i], ring[(i + 1) % ring.len()], r)))
}

/// Whether the segment `a`-`b` passes through the inside of `r`.
fn enters(a: Point, b: Point, r: &Rect) -> bool {
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    let axes = [(a.x, b.x, r.min.x, r.max.x), (a.y, b.y, r.min.y, r.max.y)];
    for (from, to, low, high) in axes {
        let d = (to - from) as f64;
        if d == 0.0 {
            if from <= low || from >= high {
                return false;
            }
            continue;
        }
        let (p, q) = ((low - from) as f64 / d, (high - from) as f64 / d);
        t0 = t0.max(p.min(q));
        t1 = t1.min(p.max(q));
    }
    // A touch at one point of the edge has no length inside.
    (t1 - t0) * (b - a).len() > 1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Rect {
        Rect::new(Point::new(mm(x0), mm(y0)), Point::new(mm(x1), mm(y1)))
    }

    fn outline(points: &[(f64, f64)]) -> Polygon {
        Polygon::from_ring(
            points
                .iter()
                .map(|p| Point::new(mm(p.0), mm(p.1)))
                .collect(),
        )
    }

    fn placed(at: Point, part: Rect) -> Rect {
        Rect::new(part.min + at, part.max + at)
    }

    #[test]
    fn parts_fill_a_room_without_meeting_and_then_there_is_no_place() {
        let room = outline(&[(0.0, 0.0), (10.0, 0.0), (10.0, 6.0), (0.0, 6.0)]);
        // Its origin is its first pad, not its middle.
        let part = rect(-0.5, -0.5, 2.5, 1.5);
        let mut taken = Taken(vec![rect(4.0, 2.0, 6.0, 4.0)]);
        let mut boxes = taken.0.clone();
        while let Some(at) = taken.place(&room, part) {
            let now = placed(at, part);
            assert!(holds(&room, &now), "{now:?} is in the room");
            for b in &boxes {
                let apart = now.max.x <= b.min.x
                    || b.max.x <= now.min.x
                    || now.max.y <= b.min.y
                    || b.max.y <= now.min.y;
                assert!(apart, "{now:?} is clear of {b:?}");
            }
            boxes.push(now);
            assert!(boxes.len() < 11, "ten parts of 6 mm² are the room's 60 mm²");
        }
        assert!(boxes.len() > 4, "{} parts", boxes.len() - 1);
    }

    #[test]
    fn a_part_beside_the_room_and_a_corner_cut_from_it_are_in_the_way() {
        // An L: the top right quarter isn't the room's.
        let room = outline(&[
            (0.0, 0.0),
            (8.0, 0.0),
            (8.0, 4.0),
            (4.0, 4.0),
            (4.0, 8.0),
            (0.0, 8.0),
        ]);
        let part = rect(-1.5, -1.5, 1.5, 1.5);
        // One part covers the foot; another reaches in from outside at the top.
        let foot = rect(0.0, 0.0, 8.0, 4.0);
        let mut open = Taken(vec![foot]);
        let at = open.place(&room, part).expect("the stem is free");
        assert!(holds(&room, &placed(at, part)));
        let mut shut = Taken(vec![foot, rect(-3.0, 6.0, 1.5, 12.0)]);
        assert_eq!(shut.place(&room, part), None);
    }
}
