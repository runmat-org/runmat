//! Curves shaped by control points: the B-spline a control polygon defines, and the conic of
//! a start, shoulder and end point.
//!
//! [`control_polygon`] makes the points the poles of a uniform B-spline. An open curve is
//! clamped: it starts at the first point and ends at the last, tangent there to the polygon's
//! first and last legs, and is pulled toward the points between. A closed curve is the periodic
//! B-spline of the polygon, as smooth across its seam as elsewhere, written clamped from its
//! seam point (The NURBS Book, A5.1 knot insertion). With degree `points - 1` an open curve is
//! one Bezier span.
//!
//! [`conic`] is the rational quadratic from `start` to `end`, tangent there to the lines toward
//! `shoulder`. Its shape ratio `rho` places the curve's middle point on the line from the
//! chord's midpoint (0) to the shoulder (1): 0.5 is a parabola, less an elliptical arc, more a
//! hyperbolic arc.

use crate::op::SegmentKind;

/// The B-spline whose control polygon is `points`, of `degree` (lowered to what the points
/// allow: one less than their number open, closed at most their number less one). `None` with
/// fewer than two points (three closed), a zero degree, or two consecutive points coinciding.
pub fn control_polygon(points: &[[f64; 2]], degree: u32, closed: bool) -> Option<SegmentKind> {
    let n = points.len();
    if degree == 0 || n < if closed { 3 } else { 2 } {
        return None;
    }
    let ring = if closed { n } else { n - 1 };
    if (0..ring).any(|i| points[i] == points[(i + 1) % n]) {
        return None;
    }
    if closed {
        return periodic(points, (degree as usize).min(n - 1));
    }
    let p = (degree as usize).min(n - 1);
    let spans = n - p;
    let mut flat = vec![0.0; p + 1];
    flat.extend((1..spans).map(|i| i as f64 / spans as f64));
    flat.extend(std::iter::repeat_n(1.0, p + 1));
    let (knots, multiplicities) = distinct(&flat);
    Some(SegmentKind::Spline {
        degree: p as u32,
        poles: points.to_vec(),
        weights: Vec::new(),
        knots,
        multiplicities,
    })
}

/// The conic from `start` to `end` with shoulder `shoulder` and shape ratio `rho`, strictly
/// between 0 and 1; `None` outside it or when the three points are collinear.
pub fn conic(start: [f64; 2], shoulder: [f64; 2], end: [f64; 2], rho: f64) -> Option<SegmentKind> {
    if rho.is_nan() || rho <= 0.0 || rho >= 1.0 {
        return None;
    }
    let cross = (shoulder[0] - start[0]) * (end[1] - start[1])
        - (shoulder[1] - start[1]) * (end[0] - start[0]);
    let scale = (end[0] - start[0]).hypot(end[1] - start[1])
        * (shoulder[0] - start[0]).hypot(shoulder[1] - start[1]);
    if cross.is_nan() || cross.abs() <= 1e-12 * scale {
        return None;
    }
    Some(SegmentKind::Spline {
        degree: 2,
        poles: vec![start, shoulder, end],
        weights: vec![1.0, rho / (1.0 - rho), 1.0],
        knots: vec![0.0, 1.0],
        multiplicities: vec![3, 3],
    })
}

/// The periodic uniform B-spline of degree `p` on the closed polygon `points`, clamped at the
/// seam (the curve point at the polygon's first knot).
fn periodic(points: &[[f64; 2]], p: usize) -> Option<SegmentKind> {
    let n = points.len();
    // Wrapped poles and uniform knots 0..n+2p: the curve on [p, n + p] closes on itself.
    let mut poles: Vec<[f64; 2]> = (0..n + p).map(|i| points[i % n]).collect();
    let mut knots: Vec<f64> = (0..=n + 2 * p).map(|i| i as f64).collect();
    let (a, b) = (p as f64, (n + p) as f64);
    for _ in 1..p {
        insert(p, &mut knots, &mut poles, a);
        insert(p, &mut knots, &mut poles, b);
    }
    // Now `a` and `b` each have multiplicity `p`: the curve passes through a pole there.
    let first = knots.iter().position(|&k| k == a)?;
    let last = knots.iter().rposition(|&k| k == b)?;
    let mut flat = vec![a];
    flat.extend_from_slice(&knots[first..=last]);
    flat.push(b);
    let count = flat.len() - p - 1;
    let poles: Vec<[f64; 2]> = poles.get(first - 1..first - 1 + count)?.to_vec();
    let flat: Vec<f64> = flat.iter().map(|k| (k - a) / (b - a)).collect();
    let (knots, multiplicities) = distinct(&flat);
    Some(SegmentKind::Spline {
        degree: p as u32,
        poles,
        weights: Vec::new(),
        knots,
        multiplicities,
    })
}

/// Insert the knot `u` once (A5.1 with one insertion). `u` lies strictly inside the knot range.
fn insert(p: usize, knots: &mut Vec<f64>, poles: &mut Vec<[f64; 2]>, u: f64) {
    let k = knots
        .iter()
        .rposition(|&t| t <= u)
        .expect("u inside the knots");
    let mut out = Vec::with_capacity(poles.len() + 1);
    for i in 0..=poles.len() {
        if i + p <= k {
            out.push(poles[i]);
        } else if i > k || knots[i] >= u {
            // Past the span, or where `u` is already a knot: the pole is unchanged.
            out.push(poles[i - 1]);
        } else {
            let alpha = (u - knots[i]) / (knots[i + p] - knots[i]);
            let (q, r) = (poles[i], poles[i - 1]);
            out.push([
                alpha * q[0] + (1.0 - alpha) * r[0],
                alpha * q[1] + (1.0 - alpha) * r[1],
            ]);
        }
    }
    knots.insert(k + 1, u);
    *poles = out;
}

fn distinct(flat: &[f64]) -> (Vec<f64>, Vec<u32>) {
    let mut knots: Vec<f64> = Vec::new();
    let mut mults: Vec<u32> = Vec::new();
    for &k in flat {
        match knots.last() {
            Some(&last) if (k - last).abs() <= 1e-12 => *mults.last_mut().expect("paired") += 1,
            _ => {
                knots.push(k);
                mults.push(1);
            }
        }
    }
    (knots, mults)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::SketchEntityId;
    use crate::op::ProfileSegment;

    fn segment(kind: SegmentKind, start: [f64; 2], end: [f64; 2]) -> ProfileSegment {
        ProfileSegment {
            curve: SketchEntityId::new("s"),
            kind,
            start,
            end,
        }
    }

    fn near(a: [f64; 2], b: [f64; 2]) -> bool {
        (a[0] - b[0]).hypot(a[1] - b[1]) < 1e-9
    }

    #[test]
    fn an_open_polygon_starts_and_ends_on_its_end_points_and_bends_toward_the_rest() {
        let pts = [[0.0, 0.0], [10.0, 20.0], [30.0, 20.0], [40.0, 0.0]];
        let s = segment(control_polygon(&pts, 3, false).unwrap(), pts[0], pts[3]);
        assert!(near(s.point_at(0.0), pts[0]));
        assert!(near(s.point_at(1.0), pts[3]));
        // One Bezier span: its middle is (P0 + 3 P1 + 3 P2 + P3) / 8.
        assert!(near(s.point_at(0.5), [20.0, 15.0]));
        // Degree 2 on four points: two spans, still clamped.
        let SegmentKind::Spline { degree, knots, .. } = control_polygon(&pts, 2, false).unwrap()
        else {
            panic!("a spline")
        };
        assert_eq!((degree, knots), (2, vec![0.0, 0.5, 1.0]));
        assert!(control_polygon(&[[0.0, 0.0], [0.0, 0.0]], 3, false).is_none());
    }

    #[test]
    fn a_closed_polygon_closes_smoothly() {
        let pts = [[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0]];
        let kind = control_polygon(&pts, 3, true).unwrap();
        let SegmentKind::Spline { poles, .. } = &kind else {
            panic!("a spline")
        };
        let seam = poles[0];
        assert!(near(*poles.last().unwrap(), seam));
        let s = segment(kind, seam, seam);
        assert!(near(s.point_at(0.0), s.point_at(1.0)));
        // Uniform cubic on a square: the seam point is (P0 + 4 P1 + P2) / 6.
        assert!(near(seam, [50.0 / 3.0, 10.0 / 3.0]));
        let h = 1e-6;
        let (a, b) = (s.point_at(h), s.point_at(1.0 - h));
        let t0 = [(a[0] - seam[0]) / h, (a[1] - seam[1]) / h];
        let t1 = [(seam[0] - b[0]) / h, (seam[1] - b[1]) / h];
        assert!((t0[0] - t1[0]).abs() < 1e-3 * t0[0].hypot(t0[1]));
        assert!((t0[1] - t1[1]).abs() < 1e-3 * t0[0].hypot(t0[1]));
    }

    #[test]
    fn a_half_rho_conic_is_a_parabola() {
        let (a, c, b) = ([20.0, -10.0], [-20.0, 0.0], [20.0, 10.0]);
        let s = segment(conic(a, c, b, 0.5).unwrap(), a, b);
        // x = 20 (y / 10)^2 with its vertex at the origin.
        assert!(near(s.point_at(0.5), [0.0, 0.0]));
        for t in [0.1, 0.3, 0.7] {
            let p = s.point_at(t);
            assert!((p[0] - 20.0 * (p[1] / 10.0).powi(2)).abs() < 1e-9, "{p:?}");
        }
        assert!(conic(a, c, b, 1.0).is_none());
        assert!(conic(a, [20.0, 0.0], b, 0.5).is_none());
    }
}
