//! A sweep with guide curves: the profile placed at stations along the path, grown or shrunk
//! about the path so its size follows the guides' distance from the path, and lofted through
//! those sections.

use super::*;
use runmat_geometry_kernel::op::{CanonicalProfile, SegmentKind};

/// Sections along the path; the loft runs through all of them.
const STATIONS: usize = 24;

impl<'a, 'b> Run<'a, 'b> {
    /// The guided sweep's tool shape: a loft through the profile at each station.
    pub(super) fn guided_sweep_shape(
        &mut self,
        i: usize,
        id: &FeatureId,
        s: &Sweep,
        profile: CanonicalProfile,
        path: &[[f64; 3]],
    ) -> Result<ToolShape, Halt> {
        let mut guides = Vec::with_capacity(s.guides.len());
        for (k, g) in s.guides.iter().enumerate() {
            guides.push(self.path(i, id, &format!("guides[{k}]"), g)?.0);
        }
        match guided_sections(&profile, path, &guides, s.follow_path) {
            Ok(profiles) => Ok(ToolShape::Loft { profiles }),
            Err(msg) => Err(self.error(
                id,
                Some("guides"),
                DiagCode::RegenInvalid,
                msg.to_owned(),
                Vec::new(),
            )),
        }
    }
}

/// The point at fraction `f` of a polyline's length.
fn at_fraction(line: &[[f64; 3]], lengths: &[f64], f: f64) -> [f64; 3] {
    let total = *lengths.last().expect("a polyline");
    let s = f.clamp(0.0, 1.0) * total;
    let k = lengths.partition_point(|&l| l < s).clamp(1, line.len() - 1);
    let span = lengths[k] - lengths[k - 1];
    let t = if span > 0.0 {
        (s - lengths[k - 1]) / span
    } else {
        0.0
    };
    add(line[k - 1], scale(sub(line[k], line[k - 1]), t))
}

fn arc_lengths(line: &[[f64; 3]]) -> Vec<f64> {
    let mut out = vec![0.0];
    for w in line.windows(2) {
        let d = sub(w[1], w[0]);
        out.push(out[out.len() - 1] + dot(d, d).sqrt());
    }
    out
}

/// The profile at each station along `path`: moved with the path (turning with it when
/// `follow`) and scaled about the path by the guides' mean distance ratio.
fn guided_sections(
    profile: &CanonicalProfile,
    path: &[[f64; 3]],
    guides: &[Vec<[f64; 3]>],
    follow: bool,
) -> Result<Vec<CanonicalProfile>, &'static str> {
    if path.len() < 2 || guides.iter().any(|g| g.len() < 2) {
        return Err("a guided sweep needs a path and guides with length");
    }
    let path_len = arc_lengths(path);
    let guide_len: Vec<Vec<f64>> = guides.iter().map(|g| arc_lengths(g)).collect();
    let positive = |l: &[f64]| l[l.len() - 1] > 0.0;
    if !positive(&path_len) || !guide_len.iter().all(|l| positive(l)) {
        return Err("a guided sweep needs a path and guides with length");
    }
    let reach = |f: f64| -> Vec<f64> {
        let p = at_fraction(path, &path_len, f);
        guides
            .iter()
            .zip(&guide_len)
            .map(|(g, l)| {
                let d = sub(at_fraction(g, l, f), p);
                dot(d, d).sqrt()
            })
            .collect()
    };
    let start = reach(0.0);
    if start.iter().any(|r| r.is_nan() || *r <= 1e-9) {
        return Err("each guide starts away from the path, so the profile's size can follow it");
    }
    let tangent = |f: f64| {
        let h = 1e-3;
        let (a, b) = ((f - h).max(0.0), (f + h).min(1.0));
        normalize(sub(
            at_fraction(path, &path_len, b),
            at_fraction(path, &path_len, a),
        ))
    };
    let origin = path[0];
    let mut turn: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut previous = tangent(0.0);
    let mut out = Vec::with_capacity(STATIONS + 1);
    for k in 0..=STATIONS {
        let f = k as f64 / STATIONS as f64;
        let ratio = reach(f)
            .iter()
            .zip(&start)
            .map(|(r, r0)| r / r0)
            .sum::<f64>()
            / start.len() as f64;
        if ratio.is_nan() || ratio <= 1e-6 {
            return Err("a guide meets the path, so the profile would shrink to nothing there");
        }
        if follow {
            let t = tangent(f);
            turn = compose(between(previous, t), turn);
            previous = t;
        }
        let here = at_fraction(path, &path_len, f);
        let apply =
            |v: [f64; 3]| -> [f64; 3] { [dot(turn[0], v), dot(turn[1], v), dot(turn[2], v)] };
        let frame = runmat_geometry_kernel::frame::Frame {
            origin: add(here, scale(apply(sub(profile.frame.origin, origin)), ratio)),
            x: apply(profile.frame.x),
            y: apply(profile.frame.y),
            z: apply(profile.frame.z),
        };
        let grow = |p: [f64; 2]| [p[0] * ratio, p[1] * ratio];
        let loops = profile
            .loops
            .iter()
            .map(|l| {
                l.iter()
                    .map(|seg| {
                        let mut seg = seg.clone();
                        seg.kind = match seg.kind.mapped(&grow) {
                            SegmentKind::Circle { center, radius } => SegmentKind::Circle {
                                center,
                                radius: radius * ratio,
                            },
                            other => other,
                        };
                        seg.start = grow(seg.start);
                        seg.end = grow(seg.end);
                        seg
                    })
                    .collect()
            })
            .collect();
        out.push(CanonicalProfile {
            frame,
            loops,
            merge_collinear: profile.merge_collinear,
        });
    }
    Ok(out)
}

/// The rotation (rows) taking unit `u` to unit `v` about their common normal.
fn between(u: [f64; 3], v: [f64; 3]) -> [[f64; 3]; 3] {
    let axis = cross(u, v);
    let s = dot(axis, axis).sqrt();
    let c = dot(u, v);
    if s < 1e-12 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let k = scale(axis, 1.0 / s);
    let angle = s.atan2(c);
    let column = |e: [f64; 3]| super::profiles::rotate(e, k, angle);
    let (a, b, d) = (
        column([1.0, 0.0, 0.0]),
        column([0.0, 1.0, 0.0]),
        column([0.0, 0.0, 1.0]),
    );
    [[a[0], b[0], d[0]], [a[1], b[1], d[1]], [a[2], b[2], d[2]]]
}

/// `a` after `b`, both as rows.
fn compose(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = (0..3).map(|m| a[r][m] * b[m][c]).sum();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::SketchEntityId;
    use runmat_geometry_kernel::frame::Frame;
    use runmat_geometry_kernel::op::ProfileSegment;

    #[test]
    fn a_guide_moving_away_grows_the_profile_and_a_bent_path_turns_it() {
        let circle = CanonicalProfile {
            frame: Frame {
                origin: [0.0; 3],
                x: [1.0, 0.0, 0.0],
                y: [0.0, 1.0, 0.0],
                z: [0.0, 0.0, 1.0],
            },
            loops: vec![vec![ProfileSegment {
                curve: SketchEntityId::new("c1"),
                kind: SegmentKind::Circle {
                    center: [0.0, 0.0],
                    radius: 1.0,
                },
                start: [1.0, 0.0],
                end: [1.0, 0.0],
            }]],
            merge_collinear: false,
        };
        let path = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 10.0]];
        let guide = vec![[1.0, 0.0, 0.0], [3.0, 0.0, 10.0]];
        let out = guided_sections(&circle, &path, std::slice::from_ref(&guide), false).unwrap();
        assert_eq!(out.len(), STATIONS + 1);
        let SegmentKind::Circle { radius, .. } = out[STATIONS].loops[0][0].kind else {
            panic!("a circle")
        };
        assert!((radius - 3.0).abs() < 1e-9);
        assert!((out[STATIONS].frame.origin[2] - 10.0).abs() < 1e-9);
        // An L-shaped path turns the last section to face along x.
        let bent = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 10.0], [10.0, 0.0, 10.0]];
        let side = vec![[0.0, 1.0, 0.0], [0.0, 1.0, 10.0], [10.0, 1.0, 10.0]];
        let out = guided_sections(&circle, &bent, &[side], true).unwrap();
        let z = out[STATIONS].frame.z;
        assert!((z[0] - 1.0).abs() < 1e-6, "{z:?}");
        assert!(guided_sections(&circle, &path, std::slice::from_ref(&path), false).is_err());
    }
}
