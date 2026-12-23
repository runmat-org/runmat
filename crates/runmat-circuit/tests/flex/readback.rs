//! Readers of the fabrication outputs that share no code with their writers. Each turns a
//! layer into plain shapes in millimetres, and an area is measured by sampling points, so a
//! writer's own geometry never checks itself.

use std::collections::BTreeMap;

pub type P = (f64, f64);

#[derive(Clone, Debug)]
pub enum Shape {
    /// Everything within `r` of the segment.
    Capsule(P, P, f64),
    Rect(P, f64, f64),
    /// Rings, the inside by the even-odd rule.
    Rings(Vec<Vec<P>>),
}

impl Shape {
    pub fn holds(&self, p: P) -> bool {
        match self {
            Shape::Capsule(a, b, r) => {
                let (dx, dy) = (b.0 - a.0, b.1 - a.1);
                let l = dx * dx + dy * dy;
                let t = if l > 0.0 {
                    (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / l).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (p.0 - a.0 - t * dx).hypot(p.1 - a.1 - t * dy) <= *r
            }
            Shape::Rect(c, w, h) => (p.0 - c.0).abs() <= w / 2.0 && (p.1 - c.1).abs() <= h / 2.0,
            Shape::Rings(rings) => {
                let mut inside = false;
                for r in rings {
                    for k in 0..r.len() {
                        let (a, b) = (r[k], r[(k + 1) % r.len()]);
                        if (a.1 > p.1) != (b.1 > p.1)
                            && p.0 < a.0 + (p.1 - a.1) / (b.1 - a.1) * (b.0 - a.0)
                        {
                            inside = !inside;
                        }
                    }
                }
                inside
            }
        }
    }
}

/// Shapes in drawing order: `true` adds, `false` clears.
pub type Image = Vec<(bool, Shape)>;

pub fn holds(image: &Image, p: P) -> bool {
    let mut on = false;
    for (dark, s) in image {
        if on != *dark && s.holds(p) {
            on = *dark;
        }
    }
    on
}

/// The step of the sample points, mm. A layout's edges are on round numbers, so
/// the points stand off them.
const STEP: f64 = 0.05;
const PHASE: f64 = 0.4137;

/// The area of `image` in the window, mm².
pub fn area(image: &Image, low: P, high: P) -> f64 {
    count(low, high, |p| holds(image, p))
}

/// The area where two images differ in the window, mm².
pub fn differing(a: &Image, b: &Image, low: P, high: P) -> f64 {
    count(low, high, |p| holds(a, p) != holds(b, p))
}

fn count(low: P, high: P, on: impl Fn(P) -> bool) -> f64 {
    let n = |a: f64, b: f64| ((b - a) / STEP).round() as usize;
    let mut k = 0usize;
    for i in 0..n(low.0, high.0) {
        for j in 0..n(low.1, high.1) {
            let at = |v: f64, i: usize| v + (i as f64 + PHASE) * STEP;
            k += usize::from(on((at(low.0, i), at(low.1, j))));
        }
    }
    k as f64 * STEP * STEP
}

fn obround(c: P, w: f64, h: f64) -> Shape {
    let (r, d) = (w.min(h) / 2.0, (w - h).abs() / 2.0);
    let (dx, dy) = if w > h { (d, 0.0) } else { (0.0, d) };
    Shape::Capsule((c.0 - dx, c.1 - dy), (c.0 + dx, c.1 + dy), r)
}

/// A Gerber layer: flat C, R and O apertures, straight draws, regions and polarity.
pub fn gerber(text: &str) -> Image {
    assert!(text.contains("%MOMM*%"), "millimetres");
    let mut apertures: BTreeMap<u32, (char, Vec<f64>)> = BTreeMap::new();
    let mut scale = 0.0;
    let (mut out, mut dark, mut at, mut ap) = (Image::new(), true, (0.0, 0.0), 0);
    let mut region: Option<Vec<Vec<P>>> = None;
    for line in text.lines() {
        if let Some(f) = line.strip_prefix("%FSLAX") {
            let decimals: i32 = f[1..2].parse().unwrap();
            scale = 10f64.powi(-decimals);
        } else if let Some(d) = line.strip_prefix("%ADD") {
            let d = d.trim_end_matches("*%");
            let k = d.find(|c: char| c.is_ascii_alphabetic()).unwrap();
            let (shape, sizes) = d[k..].split_once(',').unwrap();
            let sizes = sizes.split('X').map(|v| v.parse().unwrap()).collect();
            apertures.insert(
                d[..k].parse().unwrap(),
                (shape.chars().next().unwrap(), sizes),
            );
        } else if line == "%LPD*%" || line == "%LPC*%" {
            dark = line == "%LPD*%";
        } else if line == "G36*" {
            region = Some(Vec::new());
        } else if line == "G37*" {
            // One contour per region: every ring drawn adds to the image.
            for r in region.take().unwrap() {
                out.push((dark, Shape::Rings(vec![r])));
            }
        } else if let Some(k) = line.strip_prefix('D').and_then(|l| l.strip_suffix('*')) {
            ap = k.parse().unwrap();
        } else if line.starts_with(['X', 'Y']) {
            let (body, op) = line.trim_end_matches('*').rsplit_once('D').unwrap();
            let mut to = at;
            if let Some((x, y)) = body.trim_start_matches('X').split_once('Y') {
                to = (
                    x.parse::<f64>().unwrap() * scale,
                    y.parse::<f64>().unwrap() * scale,
                );
            }
            match (op, region.as_mut()) {
                ("02", Some(r)) => r.push(vec![to]),
                ("01", Some(r)) => r.last_mut().unwrap().push(to),
                ("02", None) => {}
                ("01", None) => {
                    let (shape, size) = &apertures[&ap];
                    assert_eq!(*shape, 'C', "a draw with a round aperture");
                    out.push((dark, Shape::Capsule(at, to, size[0] / 2.0)));
                }
                ("03", None) => {
                    let (shape, size) = &apertures[&ap];
                    out.push((
                        dark,
                        match shape {
                            'C' => Shape::Capsule(to, to, size[0] / 2.0),
                            'R' => Shape::Rect(to, size[0], size[1]),
                            'O' => obround(to, size[0], size[1]),
                            other => panic!("aperture {other}"),
                        },
                    ));
                }
                other => panic!("{line}: {other:?}"),
            }
            at = to;
        } else {
            let known = ["G04", "%", "G01*", "G75*", "M02*"];
            assert!(known.iter().any(|k| line.starts_with(k)), "{line}");
        }
    }
    out
}

/// An ODB++ features file: round, rectangular and oval symbols, lines, pads and surfaces.
pub fn odb_features(text: &str) -> Image {
    assert!(text.starts_with("UNITS=MM"));
    let mut symbols: Vec<String> = Vec::new();
    let mut out = Image::new();
    let mut rings: Vec<Vec<P>> = Vec::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        let num = |k: usize| f[k].parse::<f64>().unwrap();
        // Symbol sizes are microns.
        let sizes = |s: &str| -> Vec<f64> {
            s.split('x')
                .map(|v| v.parse::<f64>().unwrap() / 1e3)
                .collect()
        };
        match f.first().copied() {
            Some(s) if s.starts_with('$') => symbols.push(f[1].to_owned()),
            Some("P") => {
                let (c, s) = ((num(1), num(2)), symbols[num(3) as usize].as_str());
                assert_eq!(f[4], "P", "positive");
                let shape = if let Some(s) = s.strip_prefix("rect") {
                    let s = sizes(s);
                    Shape::Rect(c, s[0], s[1])
                } else if let Some(s) = s.strip_prefix("oval") {
                    let s = sizes(s);
                    obround(c, s[0], s[1])
                } else {
                    Shape::Capsule(c, c, sizes(s.strip_prefix('r').unwrap())[0] / 2.0)
                };
                out.push((true, shape));
            }
            Some("L") => {
                let d = sizes(symbols[num(5) as usize].strip_prefix('r').unwrap())[0];
                out.push((
                    true,
                    Shape::Capsule((num(1), num(2)), (num(3), num(4)), d / 2.0),
                ));
            }
            Some("S") => assert_eq!(f[1], "P", "positive"),
            Some("OB" | "OS") => {
                if f[0] == "OB" {
                    rings.push(Vec::new());
                    assert_eq!(f[3], if rings.len() == 1 { "I" } else { "H" });
                }
                rings.last_mut().unwrap().push((num(1), num(2)));
            }
            Some("SE") => out.push((true, Shape::Rings(std::mem::take(&mut rings)))),
            Some("OE" | "UNITS=MM") | None => {}
            Some(c) if c.starts_with('#') => {}
            other => panic!("{other:?}: {line}"),
        }
    }
    out
}

/// The tags of an XML text in order: name (with `/` in front of an end tag) and attributes.
pub fn tags(text: &str) -> Vec<(String, BTreeMap<String, String>)> {
    let mut out = Vec::new();
    for part in text.split('<').skip(1) {
        let body = part.split('>').next().unwrap();
        let closed = body.ends_with('/');
        let body = body.trim_end_matches('/');
        let name = match body.strip_prefix('/') {
            Some(n) => format!("/{n}"),
            None => body.split_whitespace().next().unwrap_or("").to_owned(),
        };
        let mut attributes = BTreeMap::new();
        let mut rest = &body[body.find(' ').unwrap_or(body.len())..];
        while let Some((k, after)) = rest.split_once("=\"") {
            let (v, after) = after.split_once('"').unwrap();
            attributes.insert(k.trim().to_owned(), v.to_owned());
            rest = after;
        }
        out.push((name.clone(), attributes));
        if closed {
            out.push((format!("/{name}"), BTreeMap::new()));
        }
    }
    out
}

/// The artwork of every layer of an IPC-2581 file, by layer name, and its holes and slots by
/// drill layer: centre, diameter and plating.
pub struct Ipc {
    pub layers: BTreeMap<String, Image>,
    pub holes: BTreeMap<String, Vec<(P, f64, String)>>,
}

pub fn ipc2581(text: &str) -> Ipc {
    let mut shapes: BTreeMap<String, (String, Vec<f64>)> = BTreeMap::new();
    let mut lines: BTreeMap<String, f64> = BTreeMap::new();
    let mut ipc = Ipc {
        layers: BTreeMap::new(),
        holes: BTreeMap::new(),
    };
    let (mut entry, mut layer) = (String::new(), None::<String>);
    let (mut at, mut turn, mut from_to) = ((0.0, 0.0), 0.0f64, None);
    let mut rings: Vec<Vec<P>> = Vec::new();
    for (name, a) in tags(text) {
        let num = |k: &str| a[k].parse::<f64>().unwrap();
        match name.as_str() {
            "EntryStandard" | "EntryLineDesc" => entry = a["id"].clone(),
            "Circle" if layer.is_none() => {
                shapes.insert(entry.clone(), ("circle".into(), vec![num("diameter")]));
            }
            "RectCenter" | "Oval" if layer.is_none() => {
                shapes.insert(entry.clone(), (name, vec![num("width"), num("height")]));
            }
            "LineDesc" if layer.is_none() => {
                lines.insert(entry.clone(), num("lineWidth"));
            }
            "LayerFeature" => {
                layer = Some(a["layerRef"].clone());
                ipc.layers.entry(a["layerRef"].clone()).or_default();
            }
            "/LayerFeature" => layer = None,
            "Pad" | "Features" => (at, turn) = ((0.0, 0.0), 0.0),
            "Xform" => turn = a.get("rotation").map_or(0.0, |r| r.parse().unwrap()),
            "Location" => at = (num("x"), num("y")),
            "Hole" => {
                let l = layer.clone().unwrap();
                let hole = (
                    (num("x"), num("y")),
                    num("diameter"),
                    a["platingStatus"].clone(),
                );
                ipc.holes.entry(l).or_default().push(hole);
            }
            "StandardPrimitiveRef" => {
                let Some(l) = &layer else { continue };
                let (kind, size) = &shapes[&a["id"]];
                assert_eq!(turn % 90.0, 0.0);
                let (w, h) = match (size.get(1), turn % 180.0 == 0.0) {
                    (None, _) => (size[0], size[0]),
                    (Some(h), true) => (size[0], *h),
                    (Some(h), false) => (*h, size[0]),
                };
                let shape = match kind.as_str() {
                    "RectCenter" => Shape::Rect(at, w, h),
                    _ => obround(at, w, h),
                };
                ipc.layers.get_mut(l).unwrap().push((true, shape));
            }
            "Line" => from_to = Some(((num("startX"), num("startY")), (num("endX"), num("endY")))),
            "LineDescRef" => {
                if let (Some(l), Some((p, q))) = (&layer, from_to.take()) {
                    let s = Shape::Capsule(p, q, lines[&a["id"]] / 2.0);
                    ipc.layers.get_mut(l).unwrap().push((true, s));
                }
            }
            "PolyBegin" => rings.push(vec![(num("x"), num("y"))]),
            "PolyStepSegment" => rings.last_mut().unwrap().push((num("x"), num("y"))),
            "/Contour" => {
                let s = Shape::Rings(std::mem::take(&mut rings));
                if let Some(l) = &layer {
                    ipc.layers.get_mut(l).unwrap().push((true, s));
                }
            }
            "/BendArea" | "/Profile" | "/Outline" => rings.clear(),
            _ => {}
        }
    }
    ipc
}

/// The matrix of an ODB++ job: each layer's fields.
pub fn matrix(text: &str) -> Vec<BTreeMap<String, String>> {
    text.split("LAYER {")
        .skip(1)
        .map(|b| {
            b.split('}')
                .next()
                .unwrap()
                .lines()
                .filter_map(|l| l.trim().split_once('='))
                .map(|(k, v)| (k.to_owned(), v.to_owned()))
                .collect()
        })
        .collect()
}

/// The hits of an Excellon file: centre (of a slot: its first end) and diameter.
pub fn excellon(text: &str) -> Vec<(P, f64)> {
    let mut tools = BTreeMap::new();
    let mut tool = String::new();
    let mut out = Vec::new();
    for l in text.lines() {
        if let Some((t, d)) = l.strip_prefix('T').and_then(|t| t.split_once('C')) {
            tools.insert(t.to_owned(), d.parse::<f64>().unwrap());
        } else if let Some(t) = l.strip_prefix('T') {
            tool = t.to_owned();
        } else if let Some(hit) = l.strip_prefix('X') {
            let (x, y) = hit.split("G85").next().unwrap().split_once('Y').unwrap();
            out.push(((x.parse().unwrap(), y.parse().unwrap()), tools[&tool]));
        }
    }
    out
}
