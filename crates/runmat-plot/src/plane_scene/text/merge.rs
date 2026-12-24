//! A letter's outline without its overlaps.
//!
//! Fonts draw some letters as pieces laid over each other (a stem and a bowl, two crossing bars).
//! The coverage sum counts an area once for each piece on it, so the pieces are cut where they cross
//! and only the parts with ink on one side are kept, turned to run one way around the ink. The
//! result is a set of curves in no particular order, which is all the sum needs.

use super::font::Curve;

type Point = [f64; 2];
type Quad = [Point; 3];

/// Closer than this (ems), two points are the same: a fifth of a font unit.
const NEAR: f64 = 1e-4;

/// The boundary of the area `outline` fills under the nonzero rule.
pub fn boundary(outline: &[Curve]) -> Vec<Curve> {
    let curves: Vec<Quad> = outline
        .iter()
        .flat_map(|c| one_way(c.map(|p| p.map(f64::from))))
        .collect();
    let mut kept: Vec<Quad> = Vec::new();
    for (i, curve) in curves.iter().enumerate() {
        let mut cuts = vec![0.0, 1.0];
        for (j, other) in curves.iter().enumerate() {
            if i != j {
                crossings(curve, (0.0, 1.0), other, 0, &mut cuts);
                for end in [other[0], other[2]] {
                    cuts.extend(touch(curve, end));
                }
            }
        }
        cuts.sort_by(f64::total_cmp);
        let mut from = 0.0;
        for to in cuts {
            if distance(at(curve, from), at(curve, to)) < NEAR && to < 1.0 {
                continue;
            }
            let piece = part(curve, from, to);
            from = to;
            let way = [piece[2][0] - piece[0][0], piece[2][1] - piece[0][1]];
            let long = way[0].hypot(way[1]);
            if long < NEAR / 10.0 {
                continue;
            }
            let middle = at(&piece, 0.5);
            // Just to the right of the way the piece runs, and just to the left.
            let aside = [way[1], -way[0]].map(|v| v / long * NEAR / 2.0);
            let [right, left] = [1.0, -1.0].map(|by| {
                winding(
                    &curves,
                    [middle[0] + aside[0] * by, middle[1] + aside[1] * by],
                ) != 0
            });
            if left == right {
                continue;
            }
            // Ink lies to the right of the way a piece runs.
            let piece = if right {
                piece
            } else {
                [piece[2], piece[1], piece[0]]
            };
            // Two pieces drawn along the same edge bound it once.
            if !kept.iter().any(|k| same(k, &piece)) {
                kept.push(piece);
            }
        }
    }
    kept.into_iter()
        .map(|c| c.map(|p| p.map(|v| v as f32)))
        .collect()
}

fn distance(a: Point, b: Point) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn same(a: &Quad, b: &Quad) -> bool {
    distance(a[0], b[0]) < 2.0 * NEAR
        && distance(a[2], b[2]) < 2.0 * NEAR
        && distance(at(a, 0.5), at(b, 0.5)) < 2.0 * NEAR
}

fn at(c: &Quad, t: f64) -> Point {
    let s = 1.0 - t;
    [0, 1].map(|i| s * s * c[0][i] + 2.0 * s * t * c[1][i] + t * t * c[2][i])
}

/// The stretch of a curve between two of its parameters.
fn part(c: &Quad, from: f64, to: f64) -> Quad {
    let control = [0, 1].map(|i| {
        (1.0 - from) * (1.0 - to) * c[0][i]
            + ((1.0 - from) * to + from * (1.0 - to)) * c[1][i]
            + from * to * c[2][i]
    });
    [at(c, from), control, at(c, to)]
}

/// The curve cut at its top or bottom, so that each part only climbs or only falls.
fn one_way(c: Quad) -> Vec<Quad> {
    let bend = c[0][1] - 2.0 * c[1][1] + c[2][1];
    let turn = (c[0][1] - c[1][1]) / bend;
    if bend != 0.0 && turn > 1e-9 && turn < 1.0 - 1e-9 {
        vec![part(&c, 0.0, turn), part(&c, turn, 1.0)]
    } else {
        vec![c]
    }
}

/// The parameters of `a` where it crosses `b`, found by halving both.
fn crossings(a: &Quad, span: (f64, f64), b: &Quad, depth: u32, out: &mut Vec<f64>) {
    let apart = |i: usize| {
        let low = |c: &Quad| c[0][i].min(c[1][i]).min(c[2][i]);
        let high = |c: &Quad| c[0][i].max(c[1][i]).max(c[2][i]);
        low(a) > high(b) || low(b) > high(a)
    };
    if apart(0) || apart(1) {
        return;
    }
    let bend =
        |c: &Quad| (c[0][0] - 2.0 * c[1][0] + c[2][0]).hypot(c[0][1] - 2.0 * c[1][1] + c[2][1]);
    if depth == 12 || bend(a).max(bend(b)) < 1e-6 {
        let d = [a[2][0] - a[0][0], a[2][1] - a[0][1]];
        let e = [b[2][0] - b[0][0], b[2][1] - b[0][1]];
        let gap = [b[0][0] - a[0][0], b[0][1] - a[0][1]];
        let turn = d[0] * e[1] - d[1] * e[0];
        if turn.abs() > 1e-14 {
            let t = (gap[0] * e[1] - gap[1] * e[0]) / turn;
            let u = (gap[0] * d[1] - gap[1] * d[0]) / turn;
            if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
                out.push(span.0 + t * (span.1 - span.0));
            }
        }
        return;
    }
    let middle = (span.0 + span.1) / 2.0;
    for (half, span) in [
        (part(a, 0.0, 0.5), (span.0, middle)),
        (part(a, 0.5, 1.0), (middle, span.1)),
    ] {
        crossings(&half, span, &part(b, 0.0, 0.5), depth + 1, out);
        crossings(&half, span, &part(b, 0.5, 1.0), depth + 1, out);
    }
}

/// Where another curve's end lies on `c`: pieces that share an edge part ways there.
fn touch(c: &Quad, p: Point) -> Option<f64> {
    let run = c[2][0] - c[0][0];
    let level = (c[2][1] - c[0][1]).abs() < NEAR && run != 0.0;
    let t = if level {
        ((p[0] - c[0][0]) / run).clamp(0.0, 1.0)
    } else {
        climb(c, p[1])?
    };
    (distance(at(c, t), p) < NEAR).then_some(t)
}

/// The parameter at which a one-way curve is at height `y`.
fn climb(c: &Quad, y: f64) -> Option<f64> {
    let (low, high) = (c[0][1].min(c[2][1]), c[0][1].max(c[2][1]));
    if y < low || y > high || low == high {
        return None;
    }
    let bend = c[0][1] - 2.0 * c[1][1] + c[2][1];
    let half = c[1][1] - c[0][1];
    let drop = c[0][1] - y;
    // The root in the form that stays exact as the curve straightens.
    let root = (half * half - bend * drop).max(0.0).sqrt();
    let along = half + if c[2][1] > c[0][1] { root } else { -root };
    Some(if along == 0.0 {
        0.0
    } else {
        (-drop / along).clamp(0.0, 1.0)
    })
}

/// How often one-way `curves` run around `p`.
fn winding(curves: &[Quad], p: Point) -> i32 {
    let mut wind = 0;
    for c in curves {
        if (c[0][1] <= p[1]) == (c[2][1] <= p[1]) {
            continue;
        }
        if climb(c, p[1]).is_some_and(|t| at(c, t)[0] > p[0]) {
            wind += if c[2][1] > c[0][1] { 1 } else { -1 };
        }
    }
    wind
}
