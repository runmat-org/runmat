//! The board as a flat drawing: outline, pours, tracks, pads, parts, texts and findings as
//! [`plane`](runmat_types::plane) items in millimeters, in draw order within each layer.
//!
//! Each item picks as the row it comes from (`track:17`, `pad:R1.2`, `component:R1`).

use super::board::{BoardIndex, CopperRow, FootprintRow, PadRow};
use super::flex::{BendRow, FlexIndex};
use crate::display::{DimensionRow, TextGeometry, Xy};
use held::{Row, Stretch};
use runmat_types::plane::{Bounds, Item, Scene, Shape, SmallText, Text, TextAnchor};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;

pub mod held;

/// The longest pad-to-via stub drawn as a plane connection, in millimeters.
const PLANE_STUB: f64 = 2.0;

/// Segments to a quarter circle of a pad's corner: enough to read round at any zoom.
const CORNER_STEPS: u32 = 6;

/// The board's drawing.
pub fn board_scene(board: &BoardIndex) -> Scene {
    let copper = copper_layers(board);
    let Drawn {
        items, outlined, ..
    } = Drawn::board(board, &copper, &poured(board), None);
    let framed = items.iter().filter(|i| !outlined || i.layer == "Edge.Cuts");
    Scene {
        bounds: Bounds::of(framed),
        layers: order(&copper),
        items,
        notes: notes(board, outlined),
    }
}

fn copper_layers(board: &BoardIndex) -> Vec<&str> {
    let copper = board.layers.iter().filter(|l| l.kind == "copper");
    copper.map(|l| l.name.as_str()).collect()
}

/// The layers each net is poured on.
type Poured = BTreeMap<String, BTreeSet<String>>;

fn poured(board: &BoardIndex) -> Poured {
    let mut poured = Poured::new();
    for zone in &board.zones {
        if let Some(net) = zone.net.as_ref().filter(|n| !n.is_empty()) {
            let layers = zone.polygons.iter().map(|p| p.layer.clone());
            poured.entry(net.clone()).or_default().extend(layers);
        }
    }
    poured
}

fn notes(board: &BoardIndex, outlined: bool) -> Vec<String> {
    let mut notes = Vec::new();
    if !outlined {
        notes.push("The board has no outline yet: draw one with Outline".to_owned());
    }
    match board.unrouted.len() {
        0 => {}
        1 => notes.push("1 unrouted connection".to_owned()),
        n => notes.push(format!("{n} unrouted connections")),
    }
    notes
}

impl<'a> Drawn<'a> {
    /// Draws the board, but for the rows `reuse` takes from the last drawing.
    fn board(
        board: &BoardIndex,
        copper: &'a [&'a str],
        poured: &Poured,
        reuse: Option<held::Reuse<'a>>,
    ) -> Self {
        let mut out = Drawn {
            items: Vec::new(),
            stretches: Vec::new(),
            rows: Vec::new(),
            count: 0,
            reuse,
            outlined: false,
            top: copper.first().copied().unwrap_or("F.Cu"),
            bottom: copper.last().copied().unwrap_or("B.Cu"),
            copper,
        };
        for (i, ring) in board.outline.polygons.iter().enumerate() {
            let kind = if i == 0 { "outline" } else { "cutout" };
            out.ring("board:outline", kind, "Edge.Cuts", "outline", ring);
        }
        out.outlined = !out.items.is_empty();
        out.pours(&board.zones);
        out.tracks(board, poured);
        for pad in &board.pads {
            let with_part = (out.reuse.as_ref()).is_some_and(|r| r.has_part(&pad.component));
            out.row(Row::Pad(pad.id.clone()), with_part, |out| out.pad(pad));
        }
        for via in &board.vias {
            out.row(Row::Via(via.id), true, |out| out.via(via));
        }
        let mut pads: HashMap<&str, Vec<&PadRow>> = HashMap::new();
        for pad in &board.pads {
            pads.entry(&pad.component).or_default().push(pad);
        }
        for part in &board.footprints {
            let own = pads.get(part.reference.as_str());
            let own = own.map_or(&[][..], Vec::as_slice);
            let row = Row::Part(part.reference.clone());
            out.row(row, true, |out| out.part(part, own));
        }
        for k in &board.keepouts {
            for ring in std::iter::once(&k.outline).chain(&k.holes) {
                let id = format!("keepout:{}", k.id);
                out.ring(&id, "keepout", "Keepout", "keepout", ring);
                out.last().layers.clone_from(&k.layers);
            }
        }
        if let Some(flex) = &board.flex {
            out.flex(flex);
        }
        for room in &board.rooms {
            let (x, y) = (room.x_mm, room.y_mm);
            let (right, top) = (x + room.width_mm, y + room.height_mm);
            let square = vec![[x, y], [right, y], [right, top], [x, top]];
            let ring = if room.outline.is_empty() {
                &square
            } else {
                &room.outline
            };
            let id = format!("room:{}", room.name);
            out.ring(&id, "room", "Rooms", "room", ring);
            // The name sits outside the room, over its top left corner, clear of the pads inside.
            let name = text([x, top + 0.5], &room.name, 1.1, TextAnchor::Start);
            out.put("", "label", "Rooms", "label", name);
        }
        for t in &board.texts {
            let id = t.id.map_or(String::new(), |id| format!("text:{id}"));
            let style = if t.layer.ends_with(".Cu") {
                "track"
            } else {
                "silktext"
            };
            let shape = Shape::Text(legend(t, t.text.clone(), false));
            out.put(&id, "text", &t.layer, style, shape);
        }
        for g in &board.graphics {
            let style = if g.layer == "Edge.Cuts" {
                "outline"
            } else {
                "silk"
            };
            let id = format!("graphic:{}", g.id);
            let line = path(&g.stroke.points, false);
            out.put(&id, "graphic", &g.layer, style, line);
            out.last().width = Some(g.stroke.width_mm);
        }
        for f in &board.fiducials {
            let layer = if f.side == "bottom" {
                out.bottom
            } else {
                out.top
            };
            let (x, y, r) = (f.x_mm, f.y_mm, f.diameter_mm / 2.0);
            let id = format!("fiducial:{}", f.name);
            out.put(&id, "fiducial", layer, "pad", Shape::Circle { x, y, r });
        }
        for d in &board.dimensions {
            out.dimension(d);
        }
        for (n, row) in board.drc.iter().enumerate() {
            let Some([x, y]) = row.at else {
                continue;
            };
            let id = format!("drc:{n}");
            let style = if row.severity == "error" {
                "drc"
            } else {
                "drc-warning"
            };
            // One circle to a finding: what picks, and where its mark is drawn.
            out.put(&id, "drc", "DRC", style, Shape::Circle { x, y, r: 0.55 });
            if let Some(ends) = row.gap {
                out.gap(&id, ends, &row.message);
            }
        }
        for a in &board.unrouted {
            let id = format!("net:{}", a.net);
            let line = path(&[a.from, a.to], false);
            out.put(&id, "net", "Ratsnest", "ratsnest", line);
            out.last().net = Some(a.net.clone());
        }
        out.close();
        out
    }
}

/// The layers in draw order, bottom first.
fn order(copper: &[&str]) -> Vec<String> {
    let under = ["B.SilkS", "B.CrtYd", "B.Paste", "B.Mask"];
    let over = [
        "Pads.TH",
        "Vias",
        "Drills",
        "F.Mask",
        "F.Paste",
        "F.CrtYd",
        "F.Fab",
        "F.SilkS",
        "Dwgs.User",
        "Edge.Cuts",
        "Keepout",
        "Rooms",
        "Ratsnest",
        "Dimensions",
        "DRC",
        "Preview",
    ];
    let all = under.iter().chain(copper.iter().rev()).chain(&over);
    all.map(|l| (*l).to_owned()).collect()
}

struct Drawn<'a> {
    /// The items drawn, without those of the last drawing.
    items: Vec<Item>,
    stretches: Vec<Stretch>,
    rows: Vec<(Row, Range<usize>)>,
    /// How many items the stretches have.
    count: usize,
    reuse: Option<held::Reuse<'a>>,
    outlined: bool,
    copper: &'a [&'a str],
    top: &'a str,
    bottom: &'a str,
}

fn flat(points: &[Xy]) -> Vec<f64> {
    points.iter().flatten().copied().collect()
}

fn path(points: &[Xy], closed: bool) -> Shape {
    Shape::Polyline {
        points: flat(points),
        closed,
    }
}

fn text([x, y]: Xy, text: &str, size: f64, anchor: TextAnchor) -> Shape {
    Shape::Text(Text::new([x, y], text.to_owned(), size, anchor))
}

fn number(mm: f64) -> String {
    let text = format!("{mm:.3}");
    text.trim_end_matches('0').trim_end_matches('.').to_owned()
}

/// A rectangle with rounded corners, turned about its middle.
fn pad_ring([cx, cy]: Xy, [w, h]: [f64; 2], r: f64, rotation: f64) -> Shape {
    let r = r.min(w / 2.0).min(h / 2.0).max(0.0);
    let (hw, hh) = (w / 2.0 - r, h / 2.0 - r);
    let (sin, cos) = rotation.to_radians().sin_cos();
    let mut points = Vec::new();
    for (x, y, start) in [
        (hw, -hh, -90.0),
        (hw, hh, 0.0),
        (-hw, hh, 90.0),
        (-hw, -hh, 180.0),
    ] {
        let steps = if r == 0.0 { 0 } else { CORNER_STEPS };
        for k in 0..=steps {
            let turn = (start + 90.0 * f64::from(k) / f64::from(CORNER_STEPS)).to_radians();
            let (x, y) = (x + r * turn.cos(), y + r * turn.sin());
            points.extend([cx + x * cos - y * sin, cy + x * sin + y * cos]);
        }
    }
    Shape::Polyline {
        points,
        closed: true,
    }
}

/// A text row as the board's Gerber legend draws it: centered on its point, turned by its angle and,
/// on the bottom side, reflected before turning. A part's text carries the part's angle, which the
/// legend turns half around when mirrored; a board text's angle is drawn as written. Text is drawn
/// from its baseline, a third of the height below the middle along the text's own down.
fn legend(t: &TextGeometry, text: String, placed: bool) -> Text {
    let size = t.size_mm.max(0.6);
    let half = if placed && t.mirrored { 180.0 } else { 0.0 };
    let angle = (t.rotation - half + 180.0).rem_euclid(360.0) - 180.0;
    // Quarter turns are exact, so text stays on its point to the last digit.
    let exact = |v: f64| (v * 1e12).round() / 1e12;
    let (sin, cos) = angle.to_radians().sin_cos();
    let drop = size * 0.33;
    let at = [t.x_mm + drop * exact(sin), t.y_mm - drop * exact(cos)];
    Text {
        rotation: angle,
        mirrored: t.mirrored,
        ..Text::new(at, text, size, TextAnchor::Middle)
    }
}

impl Drawn<'_> {
    /// The row's items: the last drawing's when it has them and `may` they be reused, else drawn.
    fn row(&mut self, row: Row, may: bool, draw: impl FnOnce(&mut Self)) {
        self.close();
        let start = self.count;
        let held = self
            .reuse
            .as_mut()
            .filter(|_| may)
            .and_then(|r| r.take(&row));
        if let Some(items) = held {
            self.count += items.len();
            match self.stretches.last_mut() {
                Some(Stretch::Kept(last)) if last.end == items.start => last.end = items.end,
                _ => self.stretches.push(Stretch::Kept(items)),
            }
        } else {
            draw(self);
            self.close();
        }
        self.rows.push((row, start..self.count));
    }

    /// Lists the items drawn since the last stretch.
    fn close(&mut self) {
        let listed = self.stretches.iter().rev().find_map(|s| match s {
            Stretch::Drawn(range) => Some(range.end),
            Stretch::Kept(_) => None,
        });
        let range = listed.unwrap_or(0)..self.items.len();
        self.count += range.len();
        match self.stretches.last_mut() {
            _ if range.is_empty() => {}
            Some(Stretch::Drawn(last)) => last.end = range.end,
            _ => self.stretches.push(Stretch::Drawn(range)),
        }
    }

    fn put(&mut self, id: &str, kind: &str, layer: &str, style: &str, shape: Shape) {
        self.items.push(Item {
            id: id.to_owned(),
            kind: kind.to_owned(),
            layer: layer.to_owned(),
            style: style.to_owned(),
            shape,
            net: None,
            width: None,
            layers: Vec::new(),
        });
    }

    fn ring(&mut self, id: &str, kind: &str, layer: &str, style: &str, points: &[Xy]) {
        self.put(id, kind, layer, style, path(points, true));
    }

    /// The item just put.
    fn last(&mut self) -> &mut Item {
        self.items.last_mut().expect("an item was put")
    }

    /// Copper left after clearances, then each pour's own outline over it.
    fn pours(&mut self, zones: &[CopperRow]) {
        for zone in zones {
            self.row(Row::Zone(zone.id), true, |out| out.pour(zone));
        }
    }

    fn pour(&mut self, zone: &CopperRow) {
        let id = format!("zone:{}", zone.id);
        let net = Some(zone.net.clone().unwrap_or_default());
        for pour in &zone.polygons {
            for filled in &pour.filled {
                let rings = filled.iter().map(|r| flat(r)).collect();
                self.put(&id, "zone", &pour.layer, "fill", Shape::Polygon { rings });
                self.last().net.clone_from(&net);
            }
            self.ring(&id, "zone", &pour.layer, "zone", &pour.outline);
            self.last().net.clone_from(&net);
        }
    }

    /// Tracks at their widths. A short stub on a net poured on another layer joins a pad to its via
    /// (a ball grid's power and ground fanout) and has a style of its own.
    fn tracks(&mut self, board: &BoardIndex, poured: &Poured) {
        for track in board.tracks.iter().filter(|t| !t.points.is_empty()) {
            self.row(Row::Track(track.id), true, |out| out.track(track, poured));
        }
    }

    fn track(&mut self, track: &CopperRow, poured: &Poured) {
        let elsewhere = |l: &BTreeSet<String>| l.iter().any(|l| *l != track.layer);
        let planes = track.net.as_ref().and_then(|n| poured.get(n));
        let legs = track.points.windows(2);
        let length: f64 = legs
            .map(|p| (p[1][0] - p[0][0]).hypot(p[1][1] - p[0][1]))
            .sum();
        let style = if planes.is_some_and(elsewhere) && length <= PLANE_STUB {
            "planetrack"
        } else {
            "track"
        };
        let id = format!("track:{}", track.id);
        let line = path(&track.points, false);
        self.put(&id, "track", &track.layer, style, line);
        let item = self.last();
        item.net = Some(track.net.clone().unwrap_or_default());
        item.width = Some(track.values.get("width").copied().unwrap_or(0.2));
    }

    /// A pad with its mask openings, the paste of a surface pad, and its hole.
    fn pad(&mut self, pad: &PadRow) {
        let names = pad.layer.split(',').map(str::trim);
        let layers: Vec<String> = names.filter(|l| !l.is_empty()).map(str::to_owned).collect();
        let through = layers.len() > 1 || pad.drill_mm.is_some();
        let on = |layer: &str| layers.iter().any(|l| l == layer);
        let sides: &[&str] = if through {
            &["F", "B"]
        } else if on(self.top) {
            &["F"]
        } else if on(self.bottom) {
            &["B"]
        } else {
            &[]
        };
        let (layer, style) = if through {
            ("Pads.TH", "padth")
        } else {
            (layers.first().map_or(self.top, String::as_str), "pad")
        };
        let layer = layer.to_owned();
        let at = [pad.x_mm, pad.y_mm];
        let [x, y] = at;
        let size = [pad.size_x_mm, pad.size_y_mm];
        let shape = match &pad.outline {
            Some(rings) if !rings.is_empty() => Shape::Polygon {
                rings: rings.iter().map(|r| flat(r)).collect(),
            },
            _ if pad.shape == "circle" => Shape::Circle {
                x,
                y,
                r: size[0] / 2.0,
            },
            _ => pad_ring(at, size, pad.corner_radius_mm.unwrap_or(0.0), pad.rotation),
        };
        let id = format!("pad:{}", pad.id);
        self.put(&id, "pad", &layer, style, shape.clone());
        let item = self.last();
        item.net = Some(pad.net.clone().unwrap_or_default());
        item.layers = layers;
        for side in sides {
            let mask = format!("{side}.Mask");
            self.put("", "mask", &mask, "mask", shape.clone());
            if !through {
                let paste = format!("{side}.Paste");
                self.put("", "paste", &paste, "paste", shape.clone());
            }
        }
        if let Some(drill) = pad.drill_mm.filter(|d| *d != 0.0) {
            let hole = match pad.slot_mm.filter(|s| *s > drill) {
                Some(slot) => pad_ring(at, [slot, drill], drill / 2.0, pad.rotation),
                None => Shape::Circle {
                    x,
                    y,
                    r: drill / 2.0,
                },
            };
            self.put(&id, "pad", "Drills", "drill", hole);
        }
    }

    fn via(&mut self, via: &CopperRow) {
        let (Some(x), Some(y)) = (via.x_mm, via.y_mm) else {
            return;
        };
        let nth = |layer: &str| self.copper.iter().position(|l| *l == layer);
        let mut ends = via.layer.split('-');
        let span = match (ends.next(), ends.next()) {
            (Some(from), Some(to)) if !from.is_empty() && !to.is_empty() => {
                let first = nth(from).unwrap_or(0);
                let end = nth(to).map_or(0, |i| i + 1);
                self.copper.get(first..end).unwrap_or(&[])
            }
            _ => self.copper,
        };
        let layers = span.iter().map(|l| (*l).to_owned()).collect();
        let id = format!("via:{}", via.id);
        let across = |name: &str, usual: f64| via.values.get(name).copied().unwrap_or(usual) / 2.0;
        let r = across("diameter", 0.6);
        self.put(&id, "via", "Vias", "via", Shape::Circle { x, y, r });
        let item = self.last();
        item.net = Some(via.net.clone().unwrap_or_default());
        item.layers = layers;
        let r = across("drill", 0.3);
        self.put(&id, "via", "Drills", "drill", Shape::Circle { x, y, r });
    }

    fn part(&mut self, part: &FootprintRow, pads: &[&PadRow]) {
        let side = if part.side == "bottom" { "B" } else { "F" };
        let id = format!("component:{}", part.reference);
        let body = format!("{side}.CrtYd");
        for ring in &part.courtyard {
            self.ring(&id, "component", &body, "courtyard", ring);
        }
        for s in &part.silkscreen {
            let shape = if s.filled {
                Shape::Polygon {
                    rings: vec![flat(&s.points)],
                }
            } else {
                path(&s.points, false)
            };
            self.put("", "silk", &format!("{side}.SilkS"), "silk", shape);
            self.last().width = Some(s.width_mm);
        }
        for s in &part.fab {
            let line = path(&s.points, false);
            self.put("", "fab", &format!("{side}.Fab"), "fab", line);
            self.last().width = Some(s.width_mm);
        }
        if part.courtyard.is_empty() && !pads.is_empty() {
            // A package with no courtyard picks as the extent of its pads.
            let (mut low, mut high) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
            for pad in pads {
                let (at, size) = ([pad.x_mm, pad.y_mm], [pad.size_x_mm, pad.size_y_mm]);
                for k in 0..2 {
                    low[k] = low[k].min(at[k] - size[k] / 2.0);
                    high[k] = high[k].max(at[k] + size[k] / 2.0);
                }
            }
            let [[x0, y0], [x1, y1]] = [low.map(|v| v - 0.25), high.map(|v| v + 0.25)];
            let ring = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
            self.ring(&id, "component", &body, "courtyard", &ring);
        }
        self.part_texts(part, &id);
    }

    /// A part's texts. When the silkscreen names the part, the fabrication layer's copy over its
    /// pads is left out. The name on the silkscreen picks the part.
    fn part_texts(&mut self, part: &FootprintRow, id: &str) {
        let ends = |t: &TextGeometry, with: &str| t.layer.to_ascii_lowercase().ends_with(with);
        let names = |t: &TextGeometry| {
            t.text == part.reference || t.text.contains("${REFERENCE}") || t.text.contains("%R")
        };
        let named = part.texts.iter().any(|t| ends(t, "silks") && names(t));
        for t in &part.texts {
            let fab = ends(t, "fab");
            if fab && named && names(t) {
                continue;
            }
            let written = (t.text)
                .replace("${REFERENCE}", &part.reference)
                .replace("%R", &part.reference)
                .replace("${VALUE}", &part.value)
                .replace("%V", &part.value);
            let mut line = legend(t, written, true);
            if fab {
                (line.lod, line.small) = (0, SmallText::Hide);
            }
            let (id, kind) = if t.text == part.reference && ends(t, "silks") {
                (id, "component")
            } else {
                ("", "label")
            };
            self.put(id, kind, &t.layer, "silktext", Shape::Text(line));
        }
    }

    /// A finding's gap: a line across it with a tick at each end, and its figures beside it.
    fn gap(&mut self, id: &str, [a, b]: [Xy; 2], message: &str) {
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let length = dx.hypot(dy);
        // Copper that touches has no gap to measure; the mark says where.
        let u = if length > 1e-6 {
            [dx / length, dy / length]
        } else {
            [1.0, 0.0]
        };
        let n = [-u[1], u[0]];
        let from = |p: Xy, way: Xy, by: f64| [p[0] + way[0] * by, p[1] + way[1] * by];
        let middle = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
        for line in [
            [from(a, u, -0.3), from(b, u, 0.3)],
            [from(a, n, 0.25), from(a, n, -0.25)],
            [from(b, n, 0.25), from(b, n, -0.25)],
            [from(middle, n, 0.15), from(middle, n, 0.8)],
        ] {
            self.put(id, "drc-gap", "DRC", "drcgap", path(&line, false));
        }
        let label = gap_label(message);
        let figures = text(from(middle, n, 1.0), &label, 0.22, TextAnchor::Middle);
        self.put(id, "drc-gap", "DRC", "drcgaptext", figures);
    }

    /// Extension lines, the dimension line with its arrowheads, and its text.
    fn dimension(&mut self, d: &DimensionRow) {
        let id = format!("dimension:{}", d.id);
        let (dx, dy) = (d.b[0] - d.a[0], d.b[1] - d.a[1]);
        let length = Some(dx.hypot(dy)).filter(|l| *l != 0.0).unwrap_or(1.0);
        let u = [dx / length, dy / length];
        let n = [-u[1], u[0]];
        let from = |p: Xy, way: Xy, by: f64| [p[0] + way[0] * by, p[1] + way[1] * by];
        let (a, b) = (from(d.a, n, d.offset_mm), from(d.b, n, d.offset_mm));
        let over = if d.offset_mm < 0.0 { -0.6 } else { 0.6 };
        let head = (length / 4.0).min(1.0);
        let arrow = |p: Xy, way: f64| {
            let back = from(p, u, way * head);
            [from(back, n, head * 0.35), p, from(back, n, -head * 0.35)]
        };
        for line in [
            &[d.a, from(a, n, over)][..],
            &[d.b, from(b, n, over)],
            &[a, b],
            &arrow(a, 1.0),
            &arrow(b, -1.0),
        ] {
            let line = path(line, false);
            self.put(&id, "dimension", "Dimensions", "dimline", line);
        }
        let angle = u[1].atan2(u[0]).to_degrees();
        let upright = if angle > 90.001 || angle <= -90.0 {
            angle + 180.0
        } else {
            angle
        };
        let at = from([(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0], n, 0.5);
        let line = Text {
            rotation: upright,
            ..Text::new(at, d.text.clone(), 1.2, TextAnchor::Middle)
        };
        self.put(
            &id,
            "dimension",
            "Dimensions",
            "dimension",
            Shape::Text(line),
        );
    }

    /// Regions, films, stiffeners and bends over the flat board. Under each bend line are the strip
    /// it curves and the band kept clear of holes and parts; an arrow points to the side that moves.
    fn flex(&mut self, flex: &FlexIndex) {
        const LAYER: &str = "Flex";
        for r in &flex.regions {
            let style = if r.flexible {
                "flexregion"
            } else {
                "rigidregion"
            };
            for ring in &r.rings {
                self.ring(
                    &format!("region:{}", r.name),
                    "board_area",
                    LAYER,
                    style,
                    ring,
                );
            }
            if let Some(outer) = r.rings.first().filter(|r| !r.is_empty()) {
                let left = outer.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
                let top = outer.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
                let thick = number(r.thickness_mm);
                let label = format!("{} ({}, {thick} mm)", r.name, r.stackup);
                let shape = text([left, top + 0.4], &label, 0.9, TextAnchor::Start);
                self.put("", "label", LAYER, "label", shape);
            }
        }
        for c in &flex.coverlays {
            for ring in &c.windows {
                let id = format!("coverlay:{}", c.name);
                self.ring(&id, "coverlay", LAYER, "coverwindow", ring);
            }
        }
        for s in &flex.stiffeners {
            let kind = if s.tape { "tape" } else { "stiffener" };
            for ring in &s.rings {
                self.ring(&format!("{kind}:{}", s.name), kind, LAYER, kind, ring);
            }
        }
        for b in &flex.bends {
            let id = format!("bend:{}", b.name);
            for ring in &b.keep_clear {
                self.ring("", "bend-clear", LAYER, "bendclear", ring);
            }
            for ring in &b.strip {
                self.ring(&id, "bend", LAYER, "bendstrip", ring);
            }
            let style = if b.angle < 0.0 { "benddown" } else { "bendup" };
            self.put(&id, "bend", LAYER, style, path(&[b.a, b.b], false));
            if let Some(u) = b.moves {
                let middle = [(b.a[0] + b.b[0]) / 2.0, (b.a[1] + b.b[1]) / 2.0];
                let reach = (b.length_mm / 2.0 + 0.6).max(1.2);
                let tip = [middle[0] + u[0] * reach, middle[1] + u[1] * reach];
                let barb = |side: f64| {
                    [
                        tip[0] - u[0] * 0.5 - u[1] * 0.3 * side,
                        tip[1] - u[1] * 0.5 + u[0] * 0.3 * side,
                    ]
                };
                for line in [&[middle, tip][..], &[barb(1.0), tip, barb(-1.0)]] {
                    let line = path(line, false);
                    self.put("", "bend-arrow", LAYER, "bendarrow", line);
                }
            }
            let low = if b.a[1] < b.b[1] { b.a } else { b.b };
            let at = [low[0], low[1] - 1.2];
            let shape = text(at, &bend_label(b), 0.9, TextAnchor::Middle);
            self.put(&id, "bend", LAYER, "label", shape);
        }
    }
}

/// A bend's name, angle, side and inside radius.
fn bend_label(b: &BendRow) -> String {
    let way = if b.angle < 0.0 { "down" } else { "up" };
    let (angle, radius) = (number(b.angle.abs()), number(b.radius_mm));
    format!("{} {angle}° {way}, R{radius}", b.name)
}

/// The figures of a finding's message: `clearance 0.1036 mm < 0.1500 mm` gives
/// `0.104 mm, min 0.150 mm`.
fn gap_label(message: &str) -> String {
    let figures = message.split_once(" mm < ").and_then(|(before, after)| {
        let is_figure = |c: char| c.is_ascii_digit() || c == '.';
        let found = before.rsplit(|c| !is_figure(c)).next()?;
        let (needed, _) = after.split_once(" mm")?;
        Some((found.parse::<f64>().ok()?, needed.parse::<f64>().ok()?))
    });
    match figures {
        Some((found, needed)) => format!("{found:.3} mm, min {needed:.3} mm"),
        None => message.to_owned(),
    }
}

#[cfg(test)]
mod tests;
