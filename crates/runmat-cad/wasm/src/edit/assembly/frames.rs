//! Frames on a component's faces and edges, from its compiled display geometry, in the
//! definition's own coordinates (metres): what a mate connector anchors to.
//!
//! - A planar face: its area-weighted centroid, Z along the outward normal.
//! - A cylindrical (or conical) face: a point on its axis level with the face's middle, Z along
//!   the axis, and the radius.
//! - A circular edge: its centre, Z along the circle's normal, and the radius.
//! - A straight edge: its midpoint, Z along the edge.
//! - A vertex: its point, with the world axes.
//! - A datum plane, axis, point or frame (a mate connector too), from the lines the display draws
//!   it with: a plane's square (X along its first side, Z its normal), an axis's line, a point's
//!   cross, a frame's three axis lines.

use runmat_cad::display::wire;
use serde_json::Value;

pub type V3 = [f64; 3];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FrameKind {
    /// A plane through `origin` with normal `z`.
    Plane,
    /// A line through `origin` along `z` (a cylinder's or circle's axis, a straight edge).
    Axis,
    /// A point at `origin` (a vertex, a datum point).
    Point,
    /// A whole frame (a mate connector or coordinate system).
    Frame,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    pub kind: FrameKind,
    pub origin: V3,
    pub z: V3,
    pub x: V3,
    /// A cylinder's or circle's radius.
    pub radius: Option<f64>,
}

pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}
pub fn unit(a: V3) -> V3 {
    let l = norm(a);
    if l > 1e-15 {
        scale(a, 1.0 / l)
    } else {
        [0.0, 0.0, 1.0]
    }
}

pub use runmat_cad::assembly::polyline_frame::perpendicular;
use runmat_cad::assembly::polyline_frame::{fit_circle, polyline_frame};

/// A display number array as points. The array is inline or, while the CAD host writes meshes
/// as bytes beside the JSON (the Desktop's framed calls), a mesh reference into those bytes:
/// [`wire::numbers`] reads both.
pub fn points(values: &Value) -> Vec<V3> {
    wire::numbers(values)
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect()
}

/// A display index array (triangles), inline or a mesh reference ([`points`]).
pub fn indices(values: &Value) -> Vec<usize> {
    wire::numbers(values)
        .into_iter()
        .map(|n| n as usize)
        .collect()
}

/// The frame of display face `face` (positions, triangles). A curved face whose `surface` row
/// carries an axis (a cylinder, a cone) takes the kernel's `axis_direction`, so the axis and
/// its sign don't depend on the order the mesh lists its triangles; one without takes the axis
/// its mesh implies ([`mesh_frame`]).
pub fn face_frame(face: &Value) -> Option<Frame> {
    let surface = &face["surface"];
    let axis = if surface["surface"] == "plane" {
        None
    } else {
        points(&surface["axis_direction"])
            .first()
            .copied()
            .filter(|d| norm(*d) > 1e-12)
            .map(unit)
    };
    mesh_frame_about(
        &points(&face["positions"]),
        &indices(&face["triangles"]),
        axis,
    )
}

/// The frame of a face mesh: `p` its points, `t` its triangles (three indices each). A planar
/// face gives a plane whatever its loops (a plate's top with holes through it); a curved one an
/// axis.
pub fn mesh_frame(p: &[V3], t: &[usize]) -> Option<Frame> {
    mesh_frame_about(p, t, None)
}

/// [`mesh_frame`], with a curved face's axis given (`axis`, unit) rather than taken from the
/// mesh's two most different triangle normals.
fn mesh_frame_about(p: &[V3], t: &[usize], axis: Option<V3>) -> Option<Frame> {
    let mut normals = Vec::new();
    let (mut area_normal, mut centroid, mut area) = ([0.0; 3], [0.0; 3], 0.0);
    for tri in t.chunks_exact(3) {
        let (a, b, c) = (*p.get(tri[0])?, *p.get(tri[1])?, *p.get(tri[2])?);
        let n = cross(sub(b, a), sub(c, a));
        let w = norm(n) / 2.0;
        if w <= 0.0 {
            continue;
        }
        normals.push((unit(n), w));
        area_normal = add(area_normal, scale(n, 0.5));
        centroid = add(centroid, scale(add(add(a, b), c), w / 3.0));
        area += w;
    }
    if area <= 0.0 {
        return None;
    }
    let centroid = scale(centroid, 1.0 / area);
    let mean = unit(area_normal);
    // Planar when every triangle faces the same way (within about a degree).
    if normals.iter().all(|(n, _)| dot(*n, mean) > 0.9998) {
        return Some(Frame {
            kind: FrameKind::Plane,
            origin: centroid,
            z: mean,
            x: perpendicular(mean),
            radius: None,
        });
    }
    // Curved: the surface's own axis, else the axis normal to the triangle normals (the two most
    // different give it).
    let axis = axis.unwrap_or_else(|| {
        let mut best = ([0.0; 3], 0.0);
        for (i, (a, _)) in normals.iter().enumerate() {
            for (b, _) in normals.iter().skip(i + 1) {
                let c = cross(*a, *b);
                let l = norm(c);
                if l > best.1 {
                    best = (c, l);
                }
            }
        }
        unit(best.0)
    });
    let (centre, radius) = fit_circle(p, centroid, axis)?;
    Some(Frame {
        kind: FrameKind::Axis,
        origin: centre,
        z: axis,
        x: perpendicular(axis),
        radius: Some(radius),
    })
}

/// The frame of display edge `edge` (a polyline of points): see
/// [`polyline_frame`](runmat_cad::assembly::polyline_frame::polyline_frame).
pub fn edge_frame(edge: &Value) -> Option<Frame> {
    let f = polyline_frame(&points(&edge["points"]))?;
    Some(Frame {
        kind: FrameKind::Axis,
        origin: f.origin,
        z: f.z,
        x: f.x,
        radius: f.radius,
    })
}

/// The frame of display vertex `vertex`.
pub fn vertex_frame(vertex: &Value) -> Option<Frame> {
    let p = points(&vertex["point"]);
    Some(Frame {
        kind: FrameKind::Point,
        origin: *p.first()?,
        z: [0.0, 0.0, 1.0],
        x: [1.0, 0.0, 0.0],
        radius: None,
    })
}

/// The frame of display reference `reference` (`{ id, kind, lines }`): a datum plane, axis,
/// point, frame or mate connector.
pub fn datum_frame(reference: &Value) -> Option<Frame> {
    let lines: Vec<Vec<V3>> = reference["lines"].as_array()?.iter().map(points).collect();
    let first = lines.first()?;
    let frame = |kind, origin, z: V3, x: V3| {
        Some(Frame {
            kind,
            origin,
            z: unit(z),
            x: unit(x),
            radius: None,
        })
    };
    match reference["kind"].as_str()? {
        "plane" if first.len() >= 4 => {
            let x = sub(first[1], first[0]);
            let y = sub(first[3], first[0]);
            let centre = scale(add(first[0], first[2]), 0.5);
            frame(FrameKind::Plane, centre, cross(x, y), x)
        }
        "axis" if first.len() >= 2 => {
            let z = sub(first[1], first[0]);
            frame(
                FrameKind::Axis,
                scale(add(first[0], first[1]), 0.5),
                z,
                perpendicular(unit(z)),
            )
        }
        "point" if first.len() >= 2 => frame(
            FrameKind::Point,
            scale(add(first[0], first[1]), 0.5),
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ),
        "frame" | "connector" if lines.len() >= 3 && lines.iter().all(|l| l.len() >= 2) => {
            let origin = first[0];
            frame(
                FrameKind::Frame,
                origin,
                sub(lines[2][1], origin),
                sub(first[1], origin),
            )
        }
        _ => None,
    }
}

/// `frame` in world coordinates under a display transform (row-major rotation, then translation).
pub fn to_world(frame: Frame, t: &[f64]) -> Frame {
    if t.len() < 12 {
        return frame;
    }
    let rotate = |v: V3| {
        [
            t[0] * v[0] + t[1] * v[1] + t[2] * v[2],
            t[3] * v[0] + t[4] * v[1] + t[5] * v[2],
            t[6] * v[0] + t[7] * v[1] + t[8] * v[2],
        ]
    };
    Frame {
        origin: add(rotate(frame.origin), [t[9], t[10], t[11]]),
        z: rotate(frame.z),
        x: rotate(frame.x),
        ..frame
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Half a cylinder of radius 10 mm about Z, 8 strips from z = 0 to 5 mm, triangles in the
    /// order given or reversed.
    fn half_cylinder(reversed: bool, axis_direction: Option<V3>) -> Value {
        let (r, h, n) = (0.01, 0.005, 8);
        let mut positions = Vec::new();
        for k in 0..=n {
            let a = std::f64::consts::PI * k as f64 / n as f64;
            positions.extend([r * a.cos(), r * a.sin(), 0.0, r * a.cos(), r * a.sin(), h]);
        }
        let mut triangles: Vec<[usize; 3]> = Vec::new();
        for k in 0..n {
            let (a, b, c, d) = (2 * k, 2 * k + 2, 2 * k + 3, 2 * k + 1);
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        }
        if reversed {
            triangles.reverse();
        }
        let mut face = json!({ "positions": positions, "triangles": triangles.concat() });
        if let Some(d) = axis_direction {
            face["surface"] = json!({ "surface": "cylinder", "axis_point": [0.0, 0.0, 0.0], "axis_direction": d, "radius": r });
        }
        face
    }

    #[test]
    fn a_curved_faces_axis_follows_its_surface_not_its_triangle_order() {
        for reversed in [false, true] {
            let f = face_frame(&half_cylinder(reversed, Some([0.0, 0.0, -2.0]))).unwrap();
            assert_eq!(f.kind, FrameKind::Axis);
            assert!(
                dot(f.z, [0.0, 0.0, -1.0]) > 1.0 - 1e-12,
                "{reversed}: {f:?}"
            );
            assert!(norm(sub(f.origin, [0.0, 0.0, 0.0025])) < 1e-9, "{f:?}");
            assert!((f.radius.unwrap() - 0.01).abs() < 1e-9, "{f:?}");
        }
        // Without a surface row the mesh's own axis stands (along Z, either way).
        let f = face_frame(&half_cylinder(true, None)).unwrap();
        assert!(dot(f.z, [0.0, 0.0, 1.0]).abs() > 1.0 - 1e-12, "{f:?}");
    }
}
