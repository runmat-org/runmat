//! The one text form of a [`Package`]: `footprint <name> = { … }` in a library `.circuit` or a
//! design's own file, and `package <name> = { … }` in a `.circuit.layout` (where `footprint`
//! places a part). A generated package prints to the same form.
//!
//! ```text
//! footprint gps_module_lcc18 = {
//!     description = "18-pad LCC GPS module, 10.1 x 9.7 mm",
//!     pads = [
//!         { number = "1", shape = rect, size = [0.8, 1.5] mm, at = [-4.05, -3.81] mm, layers = smd },
//!         { number = "19", shape = circle, size = [1.6, 1.6] mm, at = [0, 0] mm, drill = 1.0 mm, layers = through }
//!     ],
//!     courtyard = rect([-5.3, -5.1] mm, [5.3, 5.1] mm),
//!     silk = [line([-5.05, -4.85] mm, [5.05, -4.85] mm), circle([-5.6, -4.6] mm, 0.15 mm)],
//!     fab = [rect([-5.05, -4.85] mm, [5.05, 4.85] mm)],
//!     body = { height = 2.4 mm, material = "material.mold_compound_epoxy", model = "gps_module.step" }
//! }
//! ```
//!
//! Lengths are mm. A pad's `layers` is `smd` (top copper, paste and mask), `through` (every
//! copper layer and mask, with a plated `drill`), `hole` (an unplated mechanical hole) or
//! `edge` (edge-connector fingers: copper and mask, no paste). A pad's `side` (`front`, `back`
//! or `all`) and `plated` are written only when they differ from what its `layers` gives.
//! `uuid` and `smd` are written only when they differ from the ones the name and the pads
//! give. Drawings take `line`, `rect`,
//! `circle`, `arc`, `polygon` and `text`. The courtyard is closed: a rectangle, a polygon, a
//! circle, or lines and arcs that join end to end.

use super::printer::{list, record, PrintError};
use super::values::{
    angle, boolean, deg_text, len, len_text, mm_text, num, pair_text, point, pt_text, text, val,
    Fields, Val, V,
};
use super::*;
use crate::geom::poly::{rect_ring, Ring};
use crate::geom::{mm, Coord, Point, Rect};
use crate::library::make::uuid;
use crate::library::{
    Body, CopperSpan, Drill, Graphic, Model3d, Package, PadDef, PadKind, PadShape,
};

/// Silkscreen line width when a drawing gives none, mm.
pub const SILK_WIDTH: f64 = 0.12;
/// Fabrication drawing line width when a drawing gives none, mm.
pub const FAB_WIDTH: f64 = 0.10;
/// The corner ratio of a `roundrect` pad that gives none.
pub const ROUND_RATIO: f64 = 0.25;

/// A written value whose lists may hold drawing calls (`rect([0, 0], [1, 1])`).
pub(crate) enum Drawn {
    Call {
        name: String,
        args: Vec<Val>,
        named: Vec<(String, Val)>,
        span: Span,
    },
    List(Vec<Drawn>),
    Plain(Val),
}

pub(crate) fn drawn(expr: &Expr) -> Read<Drawn> {
    match expr {
        Expr::Call(call) => {
            let span = expr.syntax().span();
            let name = match call.callee() {
                Some(Expr::Reference(r)) => r.segments().join("."),
                _ => {
                    return Err(diagnostic(
                        "circuit.footprint.invalid",
                        span,
                        "a drawing is `line`, `rect`, `circle`, `arc`, `polygon` or `text`",
                    ))
                }
            };
            let mut args = Vec::new();
            let mut named = Vec::new();
            for a in call.arguments() {
                match a {
                    ast::Argument::Positional(e) => args.push(val(&e)?),
                    ast::Argument::Named(n) => {
                        let key = n.name().map(|n| n.text()).unwrap_or_default();
                        let value = n.value().ok_or_else(|| {
                            diagnostic(
                                "circuit.footprint.invalid",
                                span,
                                format!("`{key}` needs a value"),
                            )
                        })?;
                        named.push((key, val(&value)?));
                    }
                }
            }
            Ok(Drawn::Call {
                name,
                args,
                named,
                span,
            })
        }
        Expr::List(l) => Ok(Drawn::List(
            l.items().iter().map(drawn).collect::<Read<_>>()?,
        )),
        other => Ok(Drawn::Plain(val(other)?)),
    }
}

type DrawingCall = (String, Vec<Val>, Vec<(String, Val)>, Span);

/// The drawing calls a field holds: one call or a list of them.
fn calls(d: Drawn) -> Read<Vec<DrawingCall>> {
    match d {
        Drawn::Call {
            name,
            args,
            named,
            span,
        } => Ok(vec![(name, args, named, span)]),
        Drawn::List(items) => {
            let mut out = Vec::new();
            for item in items {
                out.extend(calls(item)?);
            }
            Ok(out)
        }
        Drawn::Plain(v) => Err(diagnostic(
            "circuit.footprint.invalid",
            v.span,
            "expected a drawing: `line`, `rect`, `circle`, `arc`, `polygon` or `text`",
        )),
    }
}

/// One drawing call as a [`Graphic`], with `width` defaulting to `default_width` mm.
pub(crate) fn graphic(
    name: &str,
    args: &[Val],
    named: &[(String, Val)],
    span: Span,
    default_width: f64,
) -> Read<Graphic> {
    let opt = |key: &str| named.iter().find(|(k, _)| k == key).map(|(_, v)| v);
    for (k, v) in named {
        if !["width", "fill", "size", "angle"].contains(&k.as_str()) {
            return Err(diagnostic(
                "circuit.footprint.invalid",
                v.span,
                format!("`{name}` has no `{k}`; it takes width, fill, size and angle"),
            ));
        }
    }
    let width = match opt("width") {
        Some(v) => len(v)?,
        None => mm(default_width),
    };
    let fill = opt("fill").map(boolean).transpose()?.unwrap_or(false);
    let arity = |n: usize, form: &str| -> Read<()> {
        if args.len() == n {
            Ok(())
        } else {
            Err(diagnostic(
                "circuit.footprint.invalid",
                span,
                format!("`{name}` is `{form}`"),
            ))
        }
    };
    Ok(match name {
        "line" => {
            if args.len() < 2 {
                return Err(diagnostic(
                    "circuit.footprint.invalid",
                    span,
                    "`line` is `line([x, y], [x, y], …)`",
                ));
            }
            Graphic::Line {
                points: args.iter().map(point).collect::<Read<_>>()?,
                width,
            }
        }
        "rect" => {
            arity(2, "rect([x, y] mm, [x, y] mm)")?;
            Graphic::Rect {
                a: point(&args[0])?,
                b: point(&args[1])?,
                width,
                fill,
            }
        }
        "circle" => {
            arity(2, "circle([x, y] mm, <radius> mm)")?;
            Graphic::Circle {
                center: point(&args[0])?,
                radius: len(&args[1])?,
                width,
                fill,
            }
        }
        "arc" => {
            arity(3, "arc([start], [mid], [end])")?;
            Graphic::Arc {
                start: point(&args[0])?,
                mid: point(&args[1])?,
                end: point(&args[2])?,
                width,
            }
        }
        "polygon" => {
            arity(1, "polygon([[x, y], …] mm)")?;
            Graphic::Polygon {
                points: super::values::ring(&args[0])?,
                width,
                fill,
            }
        }
        "text" => {
            arity(2, "text([x, y] mm, \"words\", size = 1 mm)")?;
            Graphic::Text {
                at: point(&args[0])?,
                text: text(&args[1])?,
                size: opt("size").map(len).transpose()?.unwrap_or(mm(1.0)),
                angle: opt("angle").map(angle).transpose()?.unwrap_or(0.0),
            }
        }
        other => {
            return Err(diagnostic(
                "circuit.footprint.invalid",
                span,
                format!("`{other}` is not a drawing; use line, rect, circle, arc, polygon or text"),
            ))
        }
    })
}

/// A drawing call as written, `width` left out when it is `default_width` mm.
pub(crate) fn graphic_text(g: &Graphic, default_width: f64) -> String {
    let mut named = Vec::new();
    let width = |w: Coord, named: &mut Vec<String>| {
        if w != mm(default_width) {
            named.push(format!("width = {}", len_text(w)));
        }
    };
    let fill = |f: bool, named: &mut Vec<String>| {
        if f {
            named.push("fill = true".into());
        }
    };
    let (name, args) = match g {
        Graphic::Line { points, width: w } => {
            width(*w, &mut named);
            (
                "line",
                points.iter().map(|p| pt_text(*p)).collect::<Vec<_>>(),
            )
        }
        Graphic::Rect {
            a,
            b,
            width: w,
            fill: f,
        } => {
            width(*w, &mut named);
            fill(*f, &mut named);
            ("rect", vec![pt_text(*a), pt_text(*b)])
        }
        Graphic::Circle {
            center,
            radius,
            width: w,
            fill: f,
        } => {
            width(*w, &mut named);
            fill(*f, &mut named);
            ("circle", vec![pt_text(*center), len_text(*radius)])
        }
        Graphic::Arc {
            start,
            mid,
            end,
            width: w,
        } => {
            width(*w, &mut named);
            ("arc", vec![pt_text(*start), pt_text(*mid), pt_text(*end)])
        }
        Graphic::Polygon {
            points,
            width: w,
            fill: f,
        } => {
            width(*w, &mut named);
            fill(*f, &mut named);
            ("polygon", vec![super::values::ring_text(points)])
        }
        Graphic::Text {
            at,
            text,
            size,
            angle,
        } => {
            if *size != mm(1.0) {
                named.push(format!("size = {}", len_text(*size)));
            }
            if *angle != 0.0 {
                named.push(format!("angle = {}", deg_text(*angle)));
            }
            ("text", vec![pt_text(*at), quote(text)])
        }
    };
    let mut all = args;
    all.extend(named);
    format!("{name}({})", all.join(", "))
}

/// A list of drawings, one per line when long.
pub(crate) fn graphics_text(gs: &[Graphic], default_width: f64) -> String {
    let items: Vec<String> = gs.iter().map(|g| graphic_text(g, default_width)).collect();
    let inline = list(&items);
    if inline.len() <= 84 {
        return inline;
    }
    format!("[\n{INDENT}{},\n]", items.join(&format!(",\n{INDENT}")))
}

/// Pad layer words: the pad kind and its copper span.
const LAYERS: &[(&str, PadKind)] = &[
    ("smd", PadKind::Smd),
    ("through", PadKind::Tht),
    ("hole", PadKind::Npth),
    ("edge", PadKind::Connector),
];

const CORNERS: &[(&str, u8)] = &[
    ("top_left", 1),
    ("top_right", 2),
    ("bottom_left", 4),
    ("bottom_right", 8),
];

fn size_of(v: &Val) -> Read<(Coord, Coord)> {
    match &v.v {
        V::List(items) if items.len() == 2 => Ok((len(&items[0])?, len(&items[1])?)),
        V::Num(_) | V::Qty(..) => {
            let d = len(v)?;
            Ok((d, d))
        }
        _ => Err(diagnostic(
            "circuit.footprint.invalid",
            v.span,
            "a size is `[width, height]`",
        )),
    }
}

fn pad_of(v: &Val, footprint: &str) -> Read<PadDef> {
    let mut f = Fields::of(v, "pad")?;
    let number = f.opt("number", text)?.unwrap_or_default();
    let layers = f.opt("layers", text)?.unwrap_or_else(|| "smd".into());
    let kind = LAYERS
        .iter()
        .find(|(w, _)| *w == layers)
        .map(|(_, k)| *k)
        .ok_or_else(|| diagnostic("circuit.footprint.invalid", v.span, format!("footprint `{footprint}`: pad `{number}` has layers `{layers}`; a pad is `smd`, `through`, `hole` or `edge`")))?;
    let shape_word = f.opt("shape", text)?.unwrap_or_else(|| "rect".into());
    let size = f.opt("size", size_of)?;
    let need_size = |what: &str| {
        size.ok_or_else(|| {
            diagnostic(
                "circuit.footprint.invalid",
                v.span,
                format!(
                    "footprint `{footprint}`: pad `{number}` is {what} and needs `size = [w, h]`"
                ),
            )
        })
    };
    let shape = match shape_word.as_str() {
        "rect" => {
            let (w, h) = need_size("a rect")?;
            PadShape::Rect { w, h }
        }
        "roundrect" => {
            let (w, h) = need_size("a roundrect")?;
            PadShape::RoundRect { w, h, ratio: f.or("ratio", ROUND_RATIO, num)? }
        }
        "circle" => PadShape::Circle { d: need_size("a circle")?.0 },
        "oval" => {
            let (w, h) = need_size("an oval")?;
            PadShape::Oval { w, h }
        }
        "trapezoid" => {
            let (w, h) = need_size("a trapezoid")?;
            PadShape::Trapezoid { w, h, delta: f.need("delta").and_then(len)? }
        }
        "chamfered" => {
            let (w, h) = need_size("a chamfered rect")?;
            let mut corners = 0u8;
            for c in super::values::texts(f.need("corners")?)? {
                corners |= CORNERS
                    .iter()
                    .find(|(w, _)| *w == c)
                    .map(|(_, b)| *b)
                    .ok_or_else(|| diagnostic("circuit.footprint.invalid", v.span, format!("`{c}` is not a corner; use top_left, top_right, bottom_left or bottom_right")))?;
            }
            PadShape::Chamfered { w, h, chamfer: f.need("chamfer").and_then(len)?, corners }
        }
        "custom" => PadShape::Custom {
            points: super::values::ring(f.need("polygon")?)?,
            holes: f.opt("holes", super::values::rings)?.unwrap_or_default(),
        },
        other => {
            return Err(diagnostic("circuit.footprint.invalid", v.span, format!("footprint `{footprint}`: pad `{number}` has shape `{other}`; a pad is rect, roundrect, circle, oval, trapezoid, chamfered or custom")))
        }
    };
    let at = f.or("at", Point::ORIGIN, point)?;
    // `drill = no_hole` writes a through pad with no hole, as an imported board can hold.
    if let Some(d) = f.get("drill") {
        if matches!(&d.v, V::Word(w) if w == "none") {
            return Err(diagnostic("circuit.form.replaced", 
                d.span,
                format!("footprint `{footprint}`: pad `{number}` writes `drill = no_hole` in place of `drill = none`"),
            ));
        }
    }
    let no_drill =
        matches!(f.get("drill"), Some(d) if matches!(&d.v, V::Word(w) if w == "no_hole"));
    let drill = match f.get("drill") {
        None => None,
        Some(_) if no_drill => None,
        Some(d) => Some(match &d.v {
            V::Rec(_) => {
                let mut df = Fields::of(d, "drill")?;
                let drill = Drill {
                    diameter: len(df.need("diameter")?)?,
                    slot: df.opt("slot", len)?,
                    plated: kind == PadKind::Tht,
                };
                df.finish()?;
                drill
            }
            _ => Drill {
                diameter: len(d)?,
                slot: None,
                plated: kind == PadKind::Tht,
            },
        }),
    };
    match kind {
        PadKind::Tht | PadKind::Npth if drill.is_none() && !no_drill => {
            return Err(diagnostic("circuit.footprint.invalid", v.span, format!("footprint `{footprint}`: pad `{number}` goes through the board and needs a `drill`")))
        }
        PadKind::Smd | PadKind::Connector if drill.is_some() => {
            return Err(diagnostic("circuit.footprint.invalid", v.span, format!("footprint `{footprint}`: pad `{number}` is `{layers}` and takes no `drill`; use `layers = through`")))
        }
        _ => {}
    }
    let drill = match drill {
        Some(mut d) => {
            d.plated = f.or("plated", d.plated, boolean)?;
            Some(d)
        }
        None => None,
    };
    let copper = match f.opt("side", text)?.as_deref() {
        None => default_copper(kind),
        Some("front") => CopperSpan::Front,
        Some("back") => CopperSpan::Back,
        Some("all") => CopperSpan::All,
        Some(other) => {
            return Err(diagnostic(
                "circuit.footprint.invalid",
                v.span,
                format!("`side = {other}`: a pad's side is `front`, `back` or `all`"),
            ))
        }
    };
    let pad = PadDef {
        name: number,
        kind,
        shape,
        at,
        rotation: f.or("rotation", 0.0, angle)?,
        drill,
        copper,
        mask: f.or("mask", true, boolean)?,
        paste: f.or("paste", kind == PadKind::Smd, boolean)?,
        mask_margin: f.opt("mask_expand", len)?,
        paste_margin: f.opt("paste_expand", len)?,
        thermal_pad: f.or("thermal", false, boolean)?,
    };
    f.finish()?;
    Ok(pad)
}

/// The copper a pad's `layers` gives: the front for a surface pad, every layer for a hole.
fn default_copper(kind: PadKind) -> CopperSpan {
    match kind {
        PadKind::Smd | PadKind::Connector => CopperSpan::Front,
        PadKind::Tht | PadKind::Npth => CopperSpan::All,
    }
}

fn pad_text(p: &PadDef) -> String {
    let mut r: Vec<(String, String)> = vec![("number".into(), quote(&p.name))];
    let mut put = |k: &str, v: String| r.push((k.into(), v));
    let size = pair_text;
    match &p.shape {
        PadShape::Rect { w, h } => {
            put("shape", "rect".into());
            put("size", size(*w, *h));
        }
        PadShape::RoundRect { w, h, ratio } => {
            put("shape", "roundrect".into());
            put("size", size(*w, *h));
            if *ratio != ROUND_RATIO {
                put("ratio", format_f64(*ratio));
            }
        }
        PadShape::Circle { d } => {
            put("shape", "circle".into());
            put("size", size(*d, *d));
        }
        PadShape::Oval { w, h } => {
            put("shape", "oval".into());
            put("size", size(*w, *h));
        }
        PadShape::Trapezoid { w, h, delta } => {
            put("shape", "trapezoid".into());
            put("size", size(*w, *h));
            put("delta", len_text(*delta));
        }
        PadShape::Chamfered {
            w,
            h,
            chamfer,
            corners,
        } => {
            put("shape", "chamfered".into());
            put("size", size(*w, *h));
            put("chamfer", len_text(*chamfer));
            let words: Vec<String> = CORNERS
                .iter()
                .filter(|(_, b)| corners & b != 0)
                .map(|(w, _)| w.to_string())
                .collect();
            put("corners", list(&words));
        }
        PadShape::Custom { points, holes } => {
            put("shape", "custom".into());
            put("polygon", super::values::ring_text(points));
            if !holes.is_empty() {
                put("holes", super::values::rings_text(holes));
            }
        }
    }
    put("at", pt_text(p.at));
    if p.rotation != 0.0 {
        put("rotation", deg_text(p.rotation));
    }
    let layers = LAYERS
        .iter()
        .find(|(_, k)| *k == p.kind)
        .map(|(w, _)| *w)
        .unwrap_or("smd");
    put("layers", layers.into());
    if p.drill.is_none() && matches!(p.kind, PadKind::Tht | PadKind::Npth) {
        put("drill", "no_hole".into());
    }
    if let Some(d) = &p.drill {
        match d.slot {
            None => put("drill", len_text(d.diameter)),
            Some(s) => put(
                "drill",
                format!(
                    "{{ diameter = {}, slot = {} }}",
                    len_text(d.diameter),
                    len_text(s)
                ),
            ),
        }
    }
    if let Some(d) = &p.drill {
        if d.plated != (p.kind == PadKind::Tht) {
            put("plated", d.plated.to_string());
        }
    }
    if p.copper != default_copper(p.kind) {
        let side = match p.copper {
            CopperSpan::Front => "front",
            CopperSpan::Back => "back",
            CopperSpan::All => "all",
        };
        put("side", side.into());
    }
    if !p.mask {
        put("mask", "false".into());
    }
    if p.paste != (p.kind == PadKind::Smd) {
        put("paste", p.paste.to_string());
    }
    if let Some(m) = p.mask_margin {
        put("mask_expand", len_text(m));
    }
    if let Some(m) = p.paste_margin {
        put("paste_expand", len_text(m));
    }
    if p.thermal_pad {
        put("thermal", "true".into());
    }
    let inner: Vec<String> = r.iter().map(|(k, v)| format!("{k} = {v}")).collect();
    format!("{{ {} }}", inner.join(", "))
}

/// Joins courtyard lines and arcs end to end into closed rings; `None` names an open end.
fn chain(segments: Vec<Vec<Point>>) -> Result<Vec<Ring>, Point> {
    let mut left = segments;
    let mut rings = Vec::new();
    while let Some(first) = left.pop() {
        let mut ring = first;
        loop {
            let (start, end) = (ring[0], *ring.last().unwrap());
            if ring.len() > 2 && start == end {
                ring.pop();
                rings.push(ring);
                break;
            }
            let Some(i) = left
                .iter()
                .position(|s| s[0] == end || *s.last().unwrap() == end)
            else {
                return Err(end);
            };
            let mut next = left.swap_remove(i);
            if next[0] != end {
                next.reverse();
            }
            ring.extend(next.into_iter().skip(1));
        }
    }
    Ok(rings)
}

/// Points along an arc through `start`, `mid` and `end`, for a courtyard edge.
fn arc_points(start: Point, mid: Point, end: Point) -> Vec<Point> {
    let (ax, ay) = start.to_f();
    let (bx, by) = mid.to_f();
    let (cx, cy) = end.to_f();
    let d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
    if d.abs() < 1e-9 {
        return vec![start, end];
    }
    let ux = ((ax * ax + ay * ay) * (by - cy)
        + (bx * bx + by * by) * (cy - ay)
        + (cx * cx + cy * cy) * (ay - by))
        / d;
    let uy = ((ax * ax + ay * ay) * (cx - bx)
        + (bx * bx + by * by) * (ax - cx)
        + (cx * cx + cy * cy) * (bx - ax))
        / d;
    let r = ((ax - ux).powi(2) + (ay - uy).powi(2)).sqrt();
    let a0 = (ay - uy).atan2(ax - ux);
    let a1 = (by - uy).atan2(bx - ux);
    let a2 = (cy - uy).atan2(cx - ux);
    let tau = std::f64::consts::TAU;
    let ccw = |from: f64, to: f64| (to - from).rem_euclid(tau);
    let sweep = if ccw(a0, a1) <= ccw(a0, a2) {
        ccw(a0, a2)
    } else {
        -(tau - ccw(a0, a2))
    };
    let n = 16;
    let mut out = vec![start];
    for i in 1..n {
        let a = a0 + sweep * i as f64 / n as f64;
        out.push(Point::from_f(ux + r * a.cos(), uy + r * a.sin()));
    }
    out.push(end);
    out
}

fn courtyard_of(d: Drawn, footprint: &str) -> Read<Vec<Ring>> {
    let mut rings = Vec::new();
    let mut segments = Vec::new();
    let mut at = Span::default();
    for (name, args, named, span) in calls(d)? {
        at = span;
        match graphic(&name, &args, &named, span, 0.0)? {
            Graphic::Rect { a, b, .. } => rings.push(rect_ring(Rect::new(a, b))),
            Graphic::Polygon { points, .. } => rings.push(points),
            Graphic::Circle { center, radius, .. } => rings.push(
                (0..32)
                    .map(|i| {
                        let a = std::f64::consts::TAU * i as f64 / 32.0;
                        center + Point::from_f(radius as f64 * a.cos(), radius as f64 * a.sin())
                    })
                    .collect(),
            ),
            Graphic::Line { points, .. } => segments.push(points),
            Graphic::Arc {
                start, mid, end, ..
            } => segments.push(arc_points(start, mid, end)),
            Graphic::Text { .. } => {
                return Err(diagnostic(
                    "circuit.footprint.invalid",
                    span,
                    format!("footprint `{footprint}`: a courtyard is an outline, not text"),
                ))
            }
        }
    }
    let joined = chain(segments).map_err(|p| {
        diagnostic("circuit.footprint.invalid", at, format!("footprint `{footprint}`: the courtyard is not closed; its outline ends at [{}, {}]", mm_text(p.x), mm_text(p.y)))
    })?;
    rings.extend(joined);
    Ok(rings)
}

fn courtyard_text(rings: &[Ring]) -> String {
    let one = |r: &Ring| {
        if r.len() == 4 {
            let b = Rect::from_points(r.iter().copied());
            if rect_ring(b) == *r {
                return format!("rect({}, {})", pt_text(b.min), pt_text(b.max));
            }
        }
        format!("polygon({})", super::values::ring_text(r))
    };
    match rings {
        [r] => one(r),
        rs => list(&rs.iter().map(one).collect::<Vec<_>>()),
    }
}

/// The body outline a footprint's `body` takes when it gives no `size`: the fab drawing's
/// extent, else the courtyard's, else the pads'.
fn derived_size(fab: &[Graphic], courtyard: &[Ring], pads: &[PadDef]) -> (Coord, Coord) {
    let mut pts: Vec<Point> = Vec::new();
    for g in fab {
        match g {
            Graphic::Line { points, .. } | Graphic::Polygon { points, .. } => pts.extend(points),
            Graphic::Rect { a, b, .. } => pts.extend([*a, *b]),
            Graphic::Circle { center, radius, .. } => pts.extend([
                *center - Point::new(*radius, *radius),
                *center + Point::new(*radius, *radius),
            ]),
            Graphic::Arc {
                start, mid, end, ..
            } => pts.extend([*start, *mid, *end]),
            Graphic::Text { .. } => {}
        }
    }
    if pts.is_empty() {
        pts.extend(courtyard.iter().flatten());
    }
    if pts.is_empty() {
        for p in pads {
            let (w, h) = p.shape.size();
            pts.extend([
                p.at - Point::new(w / 2, h / 2),
                p.at + Point::new(w / 2, h / 2),
            ]);
        }
    }
    if pts.is_empty() {
        return (0, 0);
    }
    let r = Rect::from_points(pts);
    (r.width(), r.height())
}

fn triple(v: &Val) -> Read<(f64, f64, f64)> {
    match &v.v {
        V::List(items) if items.len() == 3 => {
            Ok((num(&items[0])?, num(&items[1])?, num(&items[2])?))
        }
        _ => Err(diagnostic(
            "circuit.footprint.invalid",
            v.span,
            "expected `[x, y, z]`",
        )),
    }
}

fn triple_text(t: (f64, f64, f64)) -> String {
    format!(
        "[{}, {}, {}]",
        format_f64(t.0),
        format_f64(t.1),
        format_f64(t.2)
    )
}

/// Reads `footprint <name> = { … }`. A declared footprint needs its pads.
pub(super) fn read(name: String, expr: Option<Expr>, span: Span) -> Read<Package> {
    let package = read_fields(name, record_of(expr, span)?)?;
    if package.pads.is_empty() {
        return Err(diagnostic(
            "circuit.footprint.invalid",
            span,
            format!("footprint `{}` needs its `pads`", package.name),
        ));
    }
    Ok(package)
}

/// Whether every pad of a package sits on a surface (the package's `smd` unless written).
fn all_surface(pads: &[PadDef]) -> bool {
    pads.iter()
        .all(|p| matches!(p.kind, PadKind::Smd | PadKind::Connector))
}

/// Reads the fields of a footprint record into the package `name`. A layout's packages read
/// here too; one with no pads (a logo, a mounting mark) reads as one.
pub(crate) fn read_fields(name: String, fields: Vec<(String, Expr)>) -> Read<Package> {
    let mut description = String::new();
    let mut uuid_text: Option<Val> = None;
    let mut smd: Option<bool> = None;
    let mut pads = Vec::new();
    let mut courtyard = Vec::new();
    let mut silk = Vec::new();
    let mut fab = Vec::new();
    let mut body_val: Option<Val> = None;
    for (field, value) in fields {
        match field.as_str() {
            "description" => description = text(&val(&value)?)?,
            "uuid" => uuid_text = Some(val(&value)?),
            "smd" => smd = Some(boolean(&val(&value)?)?),
            "pads" => {
                let v = val(&value)?;
                pads = super::values::list(&v)?.iter().map(|p| pad_of(p, &name)).collect::<Read<_>>()?;
            }
            "courtyard" => courtyard = courtyard_of(drawn(&value)?, &name)?,
            "silk" => silk = layer(drawn(&value)?, SILK_WIDTH)?,
            "fab" => fab = layer(drawn(&value)?, FAB_WIDTH)?,
            "body" => body_val = Some(val(&value)?),
            other => {
                return Err(diagnostic("circuit.footprint.invalid", 
                    value.span(),
                    format!("a footprint has no `{other}`; it takes description, pads, courtyard, silk, fab, body, uuid and smd"),
                ))
            }
        }
    }
    let (mut body, mut model) = (None, None);
    if let Some(v) = body_val {
        let mut f = Fields::of(&v, "body")?;
        if let Some(height) = f.opt("height", len)? {
            let (width, length) = match f.opt("size", size_of)? {
                Some(s) => s,
                None => derived_size(&fab, &courtyard, &pads),
            };
            body = Some(Body {
                width,
                length,
                height,
                material: f.opt("material", text)?,
            });
        } else if f.get("size").is_some() || f.get("material").is_some() {
            return Err(diagnostic(
                "circuit.footprint.invalid",
                v.span,
                format!(
                    "footprint `{name}`: a body with a `size` or `material` needs its `height`"
                ),
            ));
        }
        if let Some(path) = f.opt("model", text)? {
            model = Some(Model3d {
                path,
                offset: f.or("model_offset", (0.0, 0.0, 0.0), triple)?,
                rotation: f.or("model_rotation", (0.0, 0.0, 0.0), triple)?,
                scale: f.or("model_scale", (1.0, 1.0, 1.0), triple)?,
                origin: f.or("model_origin", "footprint".to_string(), text)?,
            });
        }
        f.finish()?;
    }
    let smd = smd.unwrap_or_else(|| all_surface(&pads));
    let uuid = match uuid_text {
        None => uuid("package", &name),
        Some(v) => {
            let t = text(&v)?;
            crate::ids::Uuid::parse(&t).ok_or_else(|| {
                diagnostic(
                    "circuit.footprint.invalid",
                    v.span,
                    format!("`{t}` is not a UUID"),
                )
            })?
        }
    };
    Ok(Package {
        uuid,
        name,
        description,
        pads,
        courtyard,
        silk,
        fab,
        model,
        body,
        smd,
    })
}

fn layer(d: Drawn, width: f64) -> Read<Vec<Graphic>> {
    calls(d)?
        .into_iter()
        .map(|(n, a, named, s)| graphic(&n, &a, &named, s, width))
        .collect()
}

/// The value written after `footprint <name> = `, which [`read`] reads back to `package`
/// (named `name`).
pub fn print(package: &Package) -> Result<String, PrintError> {
    if package.pads.is_empty() {
        return Err(PrintError(format!(
            "footprint `{}` has no pads",
            package.name
        )));
    }
    Ok(record(&entries(package)))
}

/// The fields of `package`'s record, in print order: [`print`] without the record braces, so a
/// layout can put its own `name` first.
pub(crate) fn entries(package: &Package) -> Vec<(String, String)> {
    let mut entries: Vec<(String, String)> = Vec::new();
    if !package.description.is_empty() {
        entries.push(("description".into(), quote(&package.description)));
    }
    if package.uuid != uuid("package", &package.name) {
        entries.push(("uuid".into(), quote(&package.uuid.to_string())));
    }
    if package.smd != all_surface(&package.pads) {
        entries.push(("smd".into(), package.smd.to_string()));
    }
    let pads: Vec<String> = package.pads.iter().map(pad_text).collect();
    if !pads.is_empty() {
        entries.push((
            "pads".into(),
            format!("[\n{INDENT}{},\n]", pads.join(&format!(",\n{INDENT}"))),
        ));
    }
    if !package.courtyard.is_empty() {
        entries.push(("courtyard".into(), courtyard_text(&package.courtyard)));
    }
    if !package.silk.is_empty() {
        entries.push(("silk".into(), graphics_text(&package.silk, SILK_WIDTH)));
    }
    if !package.fab.is_empty() {
        entries.push(("fab".into(), graphics_text(&package.fab, FAB_WIDTH)));
    }
    let mut body: Vec<(String, String)> = Vec::new();
    if let Some(b) = &package.body {
        if (b.width, b.length) != derived_size(&package.fab, &package.courtyard, &package.pads) {
            body.push(("size".into(), pair_text(b.width, b.length)));
        }
        body.push(("height".into(), len_text(b.height)));
        if let Some(m) = &b.material {
            // A library material is a reference (`material.pa66_gf30`), never a string.
            let reference = m.strip_prefix("material.").is_some_and(|rest| {
                !rest.is_empty() && rest.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
            });
            body.push((
                "material".into(),
                if reference { m.clone() } else { quote(m) },
            ));
        }
    }
    if let Some(m) = &package.model {
        body.push(("model".into(), quote(&m.path)));
        if m.offset != (0.0, 0.0, 0.0) {
            body.push(("model_offset".into(), triple_text(m.offset)));
        }
        if m.rotation != (0.0, 0.0, 0.0) {
            body.push(("model_rotation".into(), triple_text(m.rotation)));
        }
        if m.scale != (1.0, 1.0, 1.0) {
            body.push(("model_scale".into(), triple_text(m.scale)));
        }
        if m.origin != "footprint" {
            body.push(("model_origin".into(), super::values::name_text(&m.origin)));
        }
    }
    if !body.is_empty() {
        entries.push(("body".into(), record(&body)));
    }
    entries
}

/// The whole statement, `footprint <name> = { … }`.
pub fn statement(name: &str, package: &Package) -> Result<String, PrintError> {
    Ok(format!(
        "{} {} = {}",
        words::FOOTPRINT,
        super::printer::name(name),
        print(package)?
    ))
}
