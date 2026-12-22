//! Shared first-kind Nédélec kernel on tetrahedra, orders 1 and 2.
//!
//! Every edge-element space in this crate evaluates its basis here, so one sign and
//! orientation convention holds everywhere:
//!
//! - An edge runs from its corner with the lesser key to its corner with the greater key.
//!   The key is whatever persistent node order the calling space owns (stable node
//!   identities in `TetrahedralEdgeSpace`, node indices in the full-wave space).
//! - A face lists its corners in increasing key order.
//!
//! Order 1 is the Whitney space: w = λa ∇λb − λb ∇λa per oriented edge (a, b), with
//! curl w = 2 ∇λa × ∇λb. Order 2 is the hierarchical complete-linear-tangential,
//! quadratic-normal space of Webb (IEEE TAP 47(8), 1999): the six Whitney functions,
//! six edge gradients ∇(λa λb), and two face functions per face (a < b < c):
//!
//! - f1 = λa (λb ∇λc − λc ∇λb)
//! - f2 = λb (λc ∇λa − λa ∇λc)
//!
//! The third cyclic face function is their negative sum, so 6 + 6 + 8 = 20 functions span
//! the degree-2 first-kind space. Face functions depend only on the face's own
//! barycentrics, so their tangential traces agree on both sides of a shared face when both
//! sides order the face by the same keys.

use super::element::cross;

/// Local corner pairs of the six tetrahedron edges.
pub const TET_EDGES: [[usize; 2]; 6] = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];
/// Local corners of the four faces; face `f` is opposite corner `f`.
pub const TET_FACES: [[usize; 3]; 4] = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]];

/// Basis count per element for a polynomial order.
pub const fn nedelec_dimension(order: usize) -> usize {
    match order {
        1 => 6,
        _ => 20,
    }
}

/// Orientation of one tetrahedron's edges and faces derived from its corner keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NedelecFrame {
    /// Local edge `e` oriented from its lesser to its greater corner key.
    pub edges: [[usize; 2]; 6],
    /// +1 when `TET_EDGES[e]` already runs from lesser to greater key, else −1.
    pub edge_signs: [i8; 6],
    /// Local face corners sorted by key.
    pub faces: [[usize; 3]; 4],
}

impl NedelecFrame {
    pub fn from_keys<K: Ord>(keys: &[K; 4]) -> Self {
        let mut edges = TET_EDGES;
        let mut edge_signs = [1i8; 6];
        for (edge, pair) in edges.iter_mut().enumerate() {
            if keys[pair[1]] < keys[pair[0]] {
                pair.swap(0, 1);
                edge_signs[edge] = -1;
            }
        }
        let mut faces = TET_FACES;
        for face in &mut faces {
            face.sort_by(|a, b| keys[*a].cmp(&keys[*b]));
        }
        Self {
            edges,
            edge_signs,
            faces,
        }
    }
}

/// Whitney function of the edge running from corner `a` to corner `b`.
#[inline]
pub fn whitney(lambda: &[f64; 4], gradients: &[[f64; 3]; 4], a: usize, b: usize) -> [f64; 3] {
    std::array::from_fn(|axis| lambda[a] * gradients[b][axis] - lambda[b] * gradients[a][axis])
}

/// Curl of `whitney(.., a, b)`: constant on the element.
#[inline]
pub fn whitney_curl(gradients: &[[f64; 3]; 4], a: usize, b: usize) -> [f64; 3] {
    cross(gradients[a], gradients[b]).map(|value| 2.0 * value)
}

/// Values and curls of the full basis at one point, in the order
/// `[6 Whitney][6 edge gradients][2 per face, faces 0..4]` (order 2) or `[6 Whitney]`
/// (order 1). Writes `nedelec_dimension(order)` entries.
pub fn evaluate(
    frame: &NedelecFrame,
    order: usize,
    lambda: &[f64; 4],
    gradients: &[[f64; 3]; 4],
    values: &mut [[f64; 3]],
    curls: &mut [[f64; 3]],
) {
    for (edge, [a, b]) in frame.edges.iter().copied().enumerate() {
        values[edge] = whitney(lambda, gradients, a, b);
        curls[edge] = whitney_curl(gradients, a, b);
    }
    if order == 1 {
        return;
    }
    for (edge, [a, b]) in frame.edges.iter().copied().enumerate() {
        values[6 + edge] = std::array::from_fn(|axis| {
            lambda[a] * gradients[b][axis] + lambda[b] * gradients[a][axis]
        });
        curls[6 + edge] = [0.0; 3];
    }
    for (face, [a, b, c]) in frame.faces.iter().copied().enumerate() {
        let (la, lb, lc) = (lambda[a], lambda[b], lambda[c]);
        let (ga, gb, gc) = (gradients[a], gradients[b], gradients[c]);
        values[12 + 2 * face] = std::array::from_fn(|axis| la * (lb * gc[axis] - lc * gb[axis]));
        values[13 + 2 * face] = std::array::from_fn(|axis| lb * (lc * ga[axis] - la * gc[axis]));
        let (ga_gc, ga_gb, gb_gc) = (cross(ga, gc), cross(ga, gb), cross(gb, gc));
        curls[12 + 2 * face] = std::array::from_fn(|axis| {
            lb * ga_gc[axis] - lc * ga_gb[axis] + 2.0 * la * gb_gc[axis]
        });
        // curl f2 = λc ∇λb×∇λa − λa ∇λb×∇λc + 2 λb ∇λc×∇λa
        curls[13 + 2 * face] = std::array::from_fn(|axis| {
            -lc * ga_gb[axis] - la * gb_gc[axis] - 2.0 * lb * ga_gc[axis]
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradients_of(corners: &[[f64; 3]; 4]) -> [[f64; 3]; 4] {
        let d = |i: usize| -> [f64; 3] { std::array::from_fn(|a| corners[i][a] - corners[0][a]) };
        let (d1, d2, d3) = (d(1), d(2), d(3));
        let det = d1[0] * (d2[1] * d3[2] - d2[2] * d3[1]) - d1[1] * (d2[0] * d3[2] - d2[2] * d3[0])
            + d1[2] * (d2[0] * d3[1] - d2[1] * d3[0]);
        let g1 = cross(d2, d3).map(|v| v / det);
        let g2 = cross(d3, d1).map(|v| v / det);
        let g3 = cross(d1, d2).map(|v| v / det);
        let g0 = std::array::from_fn(|a| -g1[a] - g2[a] - g3[a]);
        [g0, g1, g2, g3]
    }

    fn lambda_at(corners: &[[f64; 3]; 4], g: &[[f64; 3]; 4], x: [f64; 3]) -> [f64; 4] {
        let mut l = [0.0; 4];
        for (value, gradient) in l.iter_mut().zip(g).skip(1) {
            *value = (0..3).map(|a| gradient[a] * (x[a] - corners[0][a])).sum();
        }
        l[0] = 1.0 - l[1] - l[2] - l[3];
        l
    }

    #[test]
    fn curls_match_finite_differences() {
        let corners = [
            [0.1, 0.0, 0.2],
            [1.3, 0.1, 0.0],
            [0.2, 1.1, 0.3],
            [0.0, 0.3, 0.9],
        ];
        let g = gradients_of(&corners);
        let frame = NedelecFrame::from_keys(&[7, 2, 9, 4]);
        let x = [0.4, 0.35, 0.3];
        let h = 1e-6;
        let eval = |p: [f64; 3]| {
            let mut v = [[0.0; 3]; 20];
            let mut c = [[0.0; 3]; 20];
            evaluate(&frame, 2, &lambda_at(&corners, &g, p), &g, &mut v, &mut c);
            (v, c)
        };
        let (_, curls) = eval(x);
        for (i, curl) in curls.iter().enumerate() {
            let deriv = |comp: usize, axis: usize| {
                let mut p = x;
                p[axis] += h;
                let plus = eval(p).0[i][comp];
                p[axis] -= 2.0 * h;
                let minus = eval(p).0[i][comp];
                (plus - minus) / (2.0 * h)
            };
            let fd = [
                deriv(2, 1) - deriv(1, 2),
                deriv(0, 2) - deriv(2, 0),
                deriv(1, 0) - deriv(0, 1),
            ];
            for (a, (fd, exact)) in fd.iter().zip(curl).enumerate() {
                assert!((fd - exact).abs() < 1e-6, "basis {i} axis {a}");
            }
        }
    }

    #[test]
    fn whitney_has_unit_circulation_on_its_edge_only() {
        let corners = [
            [0.0, 0.0, 0.0],
            [1.0, 0.2, 0.0],
            [0.1, 1.0, 0.0],
            [0.0, 0.2, 1.0],
        ];
        let g = gradients_of(&corners);
        let frame = NedelecFrame::from_keys(&[3, 1, 0, 2]);
        for (i, [a, b]) in frame.edges.iter().copied().enumerate() {
            for (j, [p, q]) in frame.edges.iter().copied().enumerate() {
                // Circulation along edge p -> q by 3-point Gauss rule on the segment.
                let t: [f64; 3] = std::array::from_fn(|k| corners[q][k] - corners[p][k]);
                let mut circulation = 0.0;
                for (s, w) in [
                    (0.5, 8.0 / 18.0),
                    (0.5 - 0.3873, 5.0 / 18.0),
                    (0.5 + 0.3873, 5.0 / 18.0),
                ] {
                    let x = std::array::from_fn(|k| corners[p][k] + s * t[k]);
                    let v = whitney(&lambda_at(&corners, &g, x), &g, a, b);
                    circulation += w * (v[0] * t[0] + v[1] * t[1] + v[2] * t[2]);
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((circulation - expected).abs() < 1e-9, "edge {i} on {j}");
            }
        }
    }
}
