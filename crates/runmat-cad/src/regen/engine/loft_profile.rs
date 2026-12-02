//! A loft's sections: a sketch profile's closed loops, or a planar face's outer boundary read
//! from the body it lies on (its holes are left out: a loft blends outlines).

use super::sheet::convert_loops::{face_loops, Piece};
use super::*;
use crate::ids::SketchEntityId;

/// Where 3D point `p` lies in `frame`'s plane.
fn local(frame: &Frame, p: [f64; 3]) -> [f64; 2] {
    let d = sub(p, frame.origin);
    [dot(d, frame.x), dot(d, frame.y)]
}

impl<'a, 'b> Run<'a, 'b> {
    /// Section `param` of loft `id`: a sketch's loops as drawn, or a planar face's outer loop in
    /// a frame on the face (origin at its centroid, z along its normal), one segment per edge
    /// named `e<k>` in loop order.
    pub(super) fn loft_section(
        &mut self,
        i: usize,
        id: &FeatureId,
        param: &str,
        p: &ProfileSource,
    ) -> Result<CanonicalProfile, Halt> {
        let face = match p {
            ProfileSource::Sketch(s) => return self.profile(i, id, param, s),
            ProfileSource::Face(face) => face,
        };
        let h = self.face_entity(i, id, param, face)?;
        let topo = &self.st.bodies[h.body as usize].topology;
        let fi = h.index as usize;
        let g = topo.faces[fi].geom;
        let refuse = |s: &mut Self, m: String| {
            s.error(id, Some(param), DiagCode::RefKindMismatch, m, Vec::new())
        };
        let SurfaceKind::Plane { normal } = g.surface else {
            return Err(refuse(
                self,
                "a loft's face section must be flat: pick a planar face, or sketch the section on a plane".into(),
            ));
        };
        let z = normalize(normal);
        let pick = if z[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let x = normalize(sub(pick, scale(z, dot(pick, z))));
        let frame = Frame {
            origin: g.centroid,
            x,
            y: cross(z, x),
            z,
        };
        let tol = 1e-6
            * (1.0
                + (0..3)
                    .map(|k| g.bbox_max[k] - g.bbox_min[k])
                    .fold(0.0, f64::max));
        let mine: Vec<usize> = (0..topo.edges.len())
            .filter(|&k| topo.edges[k].faces.contains(&(fi as _)))
            .collect();
        let outer = match face_loops(topo, fi, &mine, z, tol, "the section face") {
            Ok(l) => l.outer,
            Err(m) => return Err(refuse(self, m)),
        };
        let m = outer.len();
        let segments = outer
            .iter()
            .enumerate()
            .map(|(k, e)| {
                let start = local(&frame, e.from);
                let end = local(&frame, outer[(k + 1) % m].from);
                let kind = match e.piece {
                    Piece::Line => SegmentKind::Line,
                    Piece::Arc {
                        center, clockwise, ..
                    } => SegmentKind::Arc {
                        center: local(&frame, center),
                        clockwise,
                    },
                    Piece::Circle { center, radius } => SegmentKind::Circle {
                        center: local(&frame, center),
                        radius,
                    },
                };
                ProfileSegment {
                    curve: SketchEntityId::new(format!("e{k}")),
                    kind,
                    start,
                    end,
                }
            })
            .collect();
        Ok(CanonicalProfile {
            frame,
            loops: vec![segments],
            merge_collinear: false,
        })
    }
}
