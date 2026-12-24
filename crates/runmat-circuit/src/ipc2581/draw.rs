//! The XML of shapes: numbers, polygons, the dictionaries of primitives and lines, and the
//! strokes of text and graphics.

use crate::geom::poly::{Polygon, Ring};
use crate::geom::{to_mm, Coord, Point};
use crate::library::{Graphic, PadShape};
use std::collections::BTreeMap;
use std::fmt::Write as _;

pub(super) fn n(v: Coord) -> String {
    let s = format!("{:.6}", to_mm(v));
    let s = s.trim_end_matches('0').trim_end_matches('.').to_string();
    if s == "-0" {
        "0".into()
    } else {
        s
    }
}

pub(super) fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

pub(super) fn polygon(out: &mut String, tag: &str, r: &Ring, ind: &str) {
    if r.len() < 3 {
        return;
    }
    let _ = writeln!(out, "{ind}<{tag}>");
    let _ = writeln!(
        out,
        "{ind}  <PolyBegin x=\"{}\" y=\"{}\"/>",
        n(r[0].x),
        n(r[0].y)
    );
    for p in r.iter().skip(1).chain(std::iter::once(&r[0])) {
        let _ = writeln!(
            out,
            "{ind}  <PolyStepSegment x=\"{}\" y=\"{}\"/>",
            n(p.x),
            n(p.y)
        );
    }
    let _ = writeln!(out, "{ind}</{tag}>");
}

pub(super) fn contour(out: &mut String, p: &Polygon, ind: &str) {
    let _ = writeln!(out, "{ind}<Contour>");
    polygon(out, "Polygon", &p.outer, &format!("{ind}  "));
    for h in &p.holes {
        let mut h = h.clone();
        h.reverse();
        polygon(out, "Cutout", &h, &format!("{ind}  "));
    }
    let _ = writeln!(out, "{ind}</Contour>");
}

/// Standard-primitive dictionary entries, keyed by their XML body.
#[derive(Default)]
pub(super) struct Dict {
    pub(super) shapes: BTreeMap<String, String>,
    pub(super) lines: BTreeMap<Coord, String>,
}

impl Dict {
    pub(super) fn shape(&mut self, body: String) -> String {
        let k = self.shapes.len();
        self.shapes
            .entry(body)
            .or_insert_with(|| format!("PRIM_{k}"))
            .clone()
    }
    pub(super) fn line(&mut self, w: Coord) -> String {
        let k = self.lines.len();
        self.lines
            .entry(w)
            .or_insert_with(|| format!("LINE_{k}"))
            .clone()
    }
    /// A pad shape as a standard primitive (local frame, unrotated).
    pub(super) fn pad(&mut self, s: &PadShape) -> String {
        let body = match s {
            PadShape::Circle { d } => format!("<Circle diameter=\"{}\"/>", n(*d)),
            PadShape::Rect { w, h } => {
                format!("<RectCenter width=\"{}\" height=\"{}\"/>", n(*w), n(*h))
            }
            PadShape::Oval { w, h } => format!("<Oval width=\"{}\" height=\"{}\"/>", n(*w), n(*h)),
            PadShape::RoundRect { w, h, ratio } => format!(
                "<RectRound width=\"{}\" height=\"{}\" radius=\"{}\" upperRight=\"true\" upperLeft=\"true\" lowerRight=\"true\" lowerLeft=\"true\"/>",
                n(*w),
                n(*h),
                n(((*w).min(*h) as f64 * ratio.clamp(0.0, 0.5)) as Coord)
            ),
            PadShape::Chamfered { w, h, chamfer, corners } => format!(
                "<RectCham width=\"{}\" height=\"{}\" chamfer=\"{}\" upperRight=\"{}\" upperLeft=\"{}\" lowerRight=\"{}\" lowerLeft=\"{}\"/>",
                n(*w),
                n(*h),
                n(*chamfer),
                corners & 2 != 0,
                corners & 1 != 0,
                corners & 8 != 0,
                corners & 4 != 0
            ),
            PadShape::Trapezoid { w, h, delta } => {
                let (hw, hh, hd) = (w / 2, h / 2, delta / 2);
                let r = vec![
                    Point::new(-hw + hd, -hh),
                    Point::new(hw - hd, -hh),
                    Point::new(hw + hd, hh),
                    Point::new(-hw - hd, hh),
                ];
                let mut s = String::new();
                contour(&mut s, &Polygon { outer: r, holes: vec![] }, "");
                s
            }
            PadShape::Custom { points, holes } => {
                let mut s = String::new();
                contour(
                    &mut s,
                    &Polygon {
                        outer: points.clone(),
                        holes: holes.clone(),
                    },
                    "",
                );
                s
            }
        };
        self.shape(body)
    }
}

pub(super) fn polyline(out: &mut String, dict: &mut Dict, pts: &[Point], w: Coord, ind: &str) {
    let lid = dict.line(w.max(1));
    if pts.len() == 1 {
        let prim = dict.pad(&PadShape::Circle { d: w.max(1) });
        let _ = writeln!(
            out,
            "{ind}<Pad><Location x=\"{}\" y=\"{}\"/><StandardPrimitiveRef id=\"{prim}\"/></Pad>",
            n(pts[0].x),
            n(pts[0].y)
        );
        return;
    }
    let _ = writeln!(out, "{ind}<Features><Polyline>");
    let _ = writeln!(
        out,
        "{ind}  <PolyBegin x=\"{}\" y=\"{}\"/>",
        n(pts[0].x),
        n(pts[0].y)
    );
    for p in &pts[1..] {
        let _ = writeln!(
            out,
            "{ind}  <PolyStepSegment x=\"{}\" y=\"{}\"/>",
            n(p.x),
            n(p.y)
        );
    }
    let _ = writeln!(
        out,
        "{ind}  <LineDescRef id=\"{lid}\"/>\n{ind}</Polyline></Features>"
    );
}

pub(super) fn text_lines(
    out: &mut String,
    dict: &mut Dict,
    t: &crate::layout::BoardText,
    ind: &str,
) {
    let th = if t.thickness > 0 {
        t.thickness
    } else {
        crate::font::default_thickness(t.size)
    };
    for pl in crate::font::strokes(&t.text, t.at, t.size, t.angle, t.mirrored) {
        polyline(out, dict, &pl, th, ind);
    }
}

pub(super) fn graphic_lines(
    out: &mut String,
    dict: &mut Dict,
    g: &Graphic,
    t: &crate::geom::Transform,
    ind: &str,
) {
    let tf = |ps: &[Point]| ps.iter().map(|p| t.apply(*p)).collect::<Vec<_>>();
    match g {
        Graphic::Line { points, width } => polyline(out, dict, &tf(points), *width, ind),
        Graphic::Rect { a, b, width, .. } => {
            let c = [*a, Point::new(b.x, a.y), *b, Point::new(a.x, b.y), *a];
            polyline(out, dict, &tf(&c), *width, ind);
        }
        Graphic::Polygon { points, width, .. } => {
            let mut p = points.clone();
            if let Some(f) = p.first().copied() {
                p.push(f);
            }
            polyline(out, dict, &tf(&p), *width, ind);
        }
        Graphic::Circle {
            center,
            radius,
            width,
            ..
        } => {
            let mut r = crate::geom::poly::circle_ring(*center, *radius, crate::geom::mm(0.01));
            r.push(r[0]);
            polyline(out, dict, &tf(&r), *width, ind);
        }
        Graphic::Arc {
            start,
            mid,
            end,
            width,
        } => {
            if let Some((c, sw)) = crate::geom::shape::arc_from_three(*start, *mid, *end) {
                let p = crate::geom::shape::arc_points(c, *start, sw, crate::geom::mm(0.01));
                polyline(out, dict, &tf(&p), *width, ind);
            }
        }
        Graphic::Text {
            at,
            text,
            size,
            angle,
        } => {
            if !runmat_language::template::fields(text).is_empty() {
                return;
            }
            let ang = t.apply_angle(*angle) - if t.mirror { 180.0 } else { 0.0 };
            for pl in crate::font::strokes(text, t.apply(*at), *size, ang, t.mirror) {
                polyline(out, dict, &pl, crate::font::default_thickness(*size), ind);
            }
        }
    }
}
