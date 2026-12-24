//! Linear contact facets of the solid surface.
use super::super::model::SurfaceFace;
use super::super::tensor::{add_scaled, cross, dot, norm, sub, unit};

#[derive(Debug, Clone, Copy, PartialEq)]
pub(in super::super) struct Facet {
    pub nodes: [u32; 3],
    pub body: u32,
}

/// Splits faces into outward facets. A six-node face gives four.
pub(in super::super) fn facets(faces: &[SurfaceFace]) -> Vec<Facet> {
    let mut out = Vec::with_capacity(faces.len() * 4);
    for face in faces {
        let n = &face.nodes;
        let mut push = |a: usize, b: usize, c: usize| {
            out.push(Facet {
                nodes: [n[a], n[b], n[c]],
                body: face.body,
            })
        };
        if n.len() == 6 {
            push(0, 3, 5);
            push(3, 1, 4);
            push(5, 4, 2);
            push(3, 4, 5);
        } else {
            push(0, 1, 2);
        }
    }
    out
}

/// Closest point of a facet to a point.
#[derive(Debug, Clone, Copy)]
pub(in super::super) struct Projection {
    pub weights: [f64; 3],
    pub normal: [f64; 3],
    /// Signed distance along the normal, positive outside.
    pub gap: f64,
    /// Distance to the closest point.
    pub distance: f64,
}

/// Closest-point projection by region tests on the barycentric coordinates (Ericson, *Real-Time
/// Collision Detection*, 2005, section 5.1.5).
#[inline]
pub(in super::super) fn project(p: [f64; 3], t: &[[f64; 3]; 3]) -> Option<Projection> {
    let ab = sub(t[1], t[0]);
    let ac = sub(t[2], t[0]);
    let normal = unit(cross(ab, ac))?;
    let ap = sub(p, t[0]);
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    let bp = sub(p, t[1]);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    let cp = sub(p, t[2]);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    let va = d3 * d6 - d5 * d4;
    let vb = d5 * d2 - d1 * d6;
    let vc = d1 * d4 - d3 * d2;
    let weights = if d1 <= 0.0 && d2 <= 0.0 {
        [1.0, 0.0, 0.0]
    } else if d3 >= 0.0 && d4 <= d3 {
        [0.0, 1.0, 0.0]
    } else if d6 >= 0.0 && d5 <= d6 {
        [0.0, 0.0, 1.0]
    } else if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let s = d1 / (d1 - d3);
        [1.0 - s, s, 0.0]
    } else if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let s = d2 / (d2 - d6);
        [1.0 - s, 0.0, s]
    } else if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let s = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        [0.0, 1.0 - s, s]
    } else {
        let sum = (va + vb + vc).recip();
        [va * sum, vb * sum, vc * sum]
    };
    let offset = sub(p, interpolate(&weights, t));
    Some(Projection {
        weights,
        normal,
        gap: dot(offset, normal),
        distance: norm(offset),
    })
}

#[inline(always)]
pub(in super::super) fn interpolate(w: &[f64; 3], t: &[[f64; 3]; 3]) -> [f64; 3] {
    add_scaled(
        add_scaled([t[0][0] * w[0], t[0][1] * w[0], t[0][2] * w[0]], w[1], t[1]),
        w[2],
        t[2],
    )
}

#[inline(always)]
pub(in super::super) fn corners(facet: &Facet, values: &[[f64; 3]]) -> [[f64; 3]; 3] {
    facet.nodes.map(|node| values[node as usize])
}
