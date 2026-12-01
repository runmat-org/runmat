//! Sketch text's outline: the single-line font's strokes laid on a straight baseline, or bent
//! along a sketch curve, then outlined at the stroke width.

use super::{PointRole, SolvedSketch};
use crate::ids::SketchEntityId;
use runmat_geometry_kernel::op::ProfileSegment;

impl SolvedSketch {
    /// Sketch text's outline as closed loops of lines and arcs (outers counter-clockwise, holes
    /// clockwise), each tagged with the text's id; empty when the text has nothing to draw.
    ///
    /// With `along` (the solved curve the text follows) the baseline is that curve: the text
    /// starts at the curve point nearest its anchor and runs in the curve's direction, each
    /// glyph standing on the curve's left; the text's angle is not used. Past the curve's end
    /// the baseline runs on along its last tangent.
    pub fn text_loops(
        &self,
        entity: &SketchEntityId,
        text: &str,
        along: Option<&ProfileSegment>,
    ) -> Vec<Vec<ProfileSegment>> {
        use runmat_types::font::{layout, Anchor, CAP};
        let (Some(at), Some(t)) = (self.point(entity, PointRole::At), self.texts.get(entity))
        else {
            return Vec::new();
        };
        if t.height.is_nan() || t.height <= 0.0 {
            return Vec::new();
        }
        let u = t.height / CAP;
        let glyphs = layout(text, Anchor::BaselineLeft);
        let strokes: Vec<Vec<[f64; 2]>> = match along.and_then(|c| Baseline::new(c, at)) {
            None => {
                let (s, c) = t.angle.sin_cos();
                glyphs
                    .into_iter()
                    .map(|pl| {
                        pl.into_iter()
                            .map(|(gx, gy)| {
                                let (x, y) = (gx * u, gy * u);
                                [at[0] + x * c - y * s, at[1] + x * s + y * c]
                            })
                            .collect()
                    })
                    .collect()
            }
            Some(base) => glyphs
                .into_iter()
                .map(|pl| {
                    let pts: Vec<[f64; 2]> =
                        pl.into_iter().map(|(gx, gy)| [gx * u, gy * u]).collect();
                    // Short pieces, so straight strokes bend with the curve.
                    densify(&pts, t.height / 8.0)
                        .into_iter()
                        .map(|[x, y]| base.place(x, y))
                        .collect()
                })
                .collect(),
        };
        runmat_geometry_kernel::stroke::stroke_outline(&strokes, t.stroke / 2.0, entity)
    }
}

/// A curve as an arc-length table: the baseline text along a curve is set on.
struct Baseline {
    points: Vec<[f64; 2]>,
    lengths: Vec<f64>,
    /// The arc length where the text starts.
    start: f64,
}

impl Baseline {
    fn new(curve: &ProfileSegment, anchor: [f64; 2]) -> Option<Self> {
        let points = curve.polyline(512);
        let mut lengths = vec![0.0];
        for w in points.windows(2) {
            let last = *lengths.last()?;
            lengths.push(last + (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]));
        }
        if lengths.last()?.is_nan() || *lengths.last()? <= 0.0 {
            return None;
        }
        let nearest = points
            .iter()
            .enumerate()
            .min_by(|a, b| {
                let d = |p: &[f64; 2]| (p[0] - anchor[0]).hypot(p[1] - anchor[1]);
                d(a.1).total_cmp(&d(b.1))
            })?
            .0;
        Some(Baseline {
            start: lengths[nearest],
            points,
            lengths,
        })
    }

    /// The point `x` along the baseline from the text's start and `y` to its left.
    fn place(&self, x: f64, y: f64) -> [f64; 2] {
        let s = self.start + x;
        let n = self.points.len();
        // The piece holding `s`; before the start or past the end, the first or last piece.
        let i = match self.lengths.partition_point(|&l| l <= s) {
            0 => 0,
            k if k >= n => n - 2,
            k => k - 1,
        };
        let (a, b) = (self.points[i], self.points[i + 1]);
        let len = self.lengths[i + 1] - self.lengths[i];
        let (tx, ty) = if len > 0.0 {
            ((b[0] - a[0]) / len, (b[1] - a[1]) / len)
        } else {
            (1.0, 0.0)
        };
        let along = s - self.lengths[i];
        [a[0] + tx * along - ty * y, a[1] + ty * along + tx * y]
    }
}

/// `pts` with each piece split so no piece is longer than `step`.
fn densify(pts: &[[f64; 2]], step: f64) -> Vec<[f64; 2]> {
    let mut out = Vec::with_capacity(pts.len());
    for (k, p) in pts.iter().enumerate() {
        if let Some(q) = k.checked_sub(1).map(|j| pts[j]) {
            let pieces = ((p[0] - q[0]).hypot(p[1] - q[1]) / step).ceil().max(1.0) as usize;
            for j in 1..pieces {
                let f = j as f64 / pieces as f64;
                out.push([q[0] + f * (p[0] - q[0]), q[1] + f * (p[1] - q[1])]);
            }
        }
        out.push(*p);
    }
    out
}
