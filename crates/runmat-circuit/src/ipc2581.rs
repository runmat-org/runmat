//! IPC-2581 revision C export: one XML file carrying the whole fabrication and assembly
//! data set.
//!
//! Written from the structure of the published standard (IPC-2581C, "Generic Requirements
//! for Printed Board Assembly Products Manufacturing Description Data and Transfer
//! Methodology"): `Content` (function mode, step and layer references, dictionaries of
//! standard primitives and line descriptions), `LogisticHeader`, `HistoryRecord`, `Bom`, and
//! `Ecad` with the layer list, the stackup, and one `Step` holding the profile, packages
//! (pins with their pad primitives), components, logical nets and per-layer features
//! (tracks as lines, pads, vias, zone fills as contours with cutouts, legend graphics and text
//! strokes, solder mask and paste openings, drilled holes and slots per span).
//!
//! A board with regions or flex statements also has ([`rigid_flex`]) a `Stackup` for each
//! construction, a `StackupZone` for each region with its layers, the coverlay, stiffeners and
//! adhesives as layers with their artwork, and a `BendArea` for each bend.
//!
//! Units are millimetres; coordinates are the board's (y up). Output is deterministic.
//! The file has not been validated against the consortium's XSD inside this crate (no XML
//! schema dependency); element order follows the standard's sequences.

use crate::fab::flex::{flex_model, layer_shapes};
use crate::fab::GerberLayer;
use crate::geom::poly::PolySet;
use crate::geom::shape::Core;
use crate::geom::{Coord, Point};
use crate::layer_set::CopperIndex;
use crate::layout::{copper_name, Board, Layer, Side, TrackGeom};
use crate::library::{PadKind, PadShape};
use crate::stack::DielectricRole;
use draw::{contour, esc, graphic_lines, n, polygon, text_lines, Dict};
use std::collections::BTreeMap;
use std::fmt::Write as _;

mod draw;
mod rigid_flex;

fn layer_names(board: &Board) -> Vec<(String, &'static str, &'static str)> {
    let c = board.copper_count();
    let mut v = vec![
        ("SILK_TOP".to_string(), "SILKSCREEN", "TOP"),
        ("PASTE_TOP".to_string(), "SOLDERPASTE", "TOP"),
        ("MASK_TOP".to_string(), "SOLDERMASK", "TOP"),
    ];
    for i in 0..c {
        let side = if i == 0 {
            "TOP"
        } else if i + 1 == c {
            "BOTTOM"
        } else {
            "INTERNAL"
        };
        v.push((copper_name(i, c), "SIGNAL", side));
    }
    v.push(("MASK_BOTTOM".into(), "SOLDERMASK", "BOTTOM"));
    v.push(("PASTE_BOTTOM".into(), "SOLDERPASTE", "BOTTOM"));
    v.push(("SILK_BOTTOM".into(), "SILKSCREEN", "BOTTOM"));
    v
}

/// The IPC-2581C document for a board. `bom_parts` maps a reference designator to its part
/// number (MPN) for the BOM section (components without one use their value).
pub fn export(board: &Board, bom_parts: &BTreeMap<String, String>) -> String {
    let c = board.copper_count();
    let mut dict = Dict::default();
    let mut step = String::new();
    let ind = "      ";
    // Profile.
    let _ = writeln!(step, "{ind}<Datum x=\"0\" y=\"0\"/>");
    let _ = writeln!(step, "{ind}<Profile>");
    polygon(
        &mut step,
        "Polygon",
        &board.outline.outer,
        &format!("{ind}  "),
    );
    for h in &board.outline.holes {
        let mut h = h.clone();
        h.reverse();
        polygon(&mut step, "Cutout", &h, &format!("{ind}  "));
    }
    let _ = writeln!(step, "{ind}</Profile>");
    // Packages, once per package name.
    let mut packages: BTreeMap<String, &crate::library::Package> = BTreeMap::new();
    for f in board.footprints.values() {
        packages.entry(f.package.name.clone()).or_insert(&f.package);
    }
    for (name, pkg) in &packages {
        let _ = writeln!(
            step,
            "{ind}<Package name=\"{}\" type=\"OTHER\" pinOne=\"{}\" pinOneOrientation=\"OTHER\" height=\"{}\">",
            esc(name),
            esc(pkg.pads.first().map(|p| p.name.as_str()).unwrap_or("1")),
            n(pkg.body.as_ref().map(|b| b.height).unwrap_or(0))
        );
        // The outline: the courtyard, else the box around the pads.
        let pad_box = || {
            let b = pkg
                .pads
                .iter()
                .map(|p| crate::layout::pad_prim(p, &crate::geom::Transform::IDENTITY).bbox())
                .reduce(|a, b| a.union(b))
                .unwrap_or(crate::geom::Rect::new(Point::ORIGIN, Point::ORIGIN))
                .inflate(crate::geom::mm(0.05));
            vec![
                b.min,
                Point::new(b.max.x, b.min.y),
                b.max,
                Point::new(b.min.x, b.max.y),
            ]
        };
        let outline = pkg.courtyard.first().cloned().unwrap_or_else(pad_box);
        {
            let _ = writeln!(step, "{ind}  <Outline>");
            polygon(&mut step, "Polygon", &outline, &format!("{ind}    "));
            let lid = dict.line(crate::geom::mm(0.05));
            let _ = writeln!(step, "{ind}    <LineDescRef id=\"{lid}\"/>");
            let _ = writeln!(step, "{ind}  </Outline>");
        }
        for p in &pkg.pads {
            let (kind, mount) = match p.kind {
                PadKind::Tht => ("THRU", "THROUGH_HOLE_PIN"),
                PadKind::Npth => ("NONPLATED", "HOLE"),
                _ => ("SURFACE", "SURFACE_MOUNT_PAD"),
            };
            let prim = dict.pad(&p.shape);
            let _ = writeln!(
                step,
                "{ind}  <Pin number=\"{}\" type=\"{kind}\" electricalType=\"ELECTRICAL\" mountType=\"{mount}\">",
                esc(&p.name)
            );
            if p.rotation != 0.0 {
                let _ = writeln!(step, "{ind}    <Xform rotation=\"{}\"/>", p.rotation);
            }
            let _ = writeln!(
                step,
                "{ind}    <Location x=\"{}\" y=\"{}\"/>",
                n(p.at.x),
                n(p.at.y)
            );
            let _ = writeln!(step, "{ind}    <StandardPrimitiveRef id=\"{prim}\"/>");
            let _ = writeln!(step, "{ind}  </Pin>");
        }
        let _ = writeln!(step, "{ind}</Package>");
    }
    let part_of = part_names(board, bom_parts);
    // Components.
    for f in board.footprints.values() {
        let side = land_layer(board, f);
        let mount = if f.package.smd { "SMT" } else { "THMT" };
        let part = part_of(f);
        let _ = writeln!(
            step,
            "{ind}<Component refDes=\"{}\" packageRef=\"{}\" layerRef=\"{}\" mountType=\"{mount}\" part=\"{}\">",
            esc(&f.reference),
            esc(&f.package.name),
            esc(&side),
            esc(&part)
        );
        let _ = writeln!(
            step,
            "{ind}  <Xform rotation=\"{}\" mirror=\"{}\"/>",
            f.rotation,
            f.side == Side::Bottom
        );
        let _ = writeln!(
            step,
            "{ind}  <Location x=\"{}\" y=\"{}\"/>",
            n(f.at.x),
            n(f.at.y)
        );
        let _ = writeln!(step, "{ind}</Component>");
    }
    // Logical nets.
    let mut net_pins: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    for f in board.footprints.values() {
        for (pad, net) in &f.pad_nets {
            net_pins
                .entry(board.net_name(*net).to_string())
                .or_default()
                .push((f.reference.clone(), pad.clone()));
        }
    }
    for (net, pins) in &net_pins {
        let _ = writeln!(step, "{ind}<LogicalNet name=\"{}\">", esc(net));
        for (r, p) in pins {
            let _ = writeln!(
                step,
                "{ind}  <PinRef componentRef=\"{}\" pin=\"{}\"/>",
                esc(r),
                esc(p)
            );
        }
        let _ = writeln!(step, "{ind}</LogicalNet>");
    }
    // Copper features per layer, grouped by net.
    let net_of = |x: Option<crate::layout::NetId>| x.map(|k| board.net_name(k).to_string());
    for l in 0..c {
        let mut sets: BTreeMap<Option<String>, String> = BTreeMap::new();
        let fi = format!("{ind}    ");
        for t in board.tracks.values().filter(|t| t.layer == l) {
            let lid = dict.line(t.width);
            let s = sets.entry(net_of(t.net)).or_default();
            let pts: Vec<Point> = match t.geom {
                TrackGeom::Segment { a, b } => vec![a, b],
                TrackGeom::Arc { .. } => {
                    let ps = t.prims();
                    let mut v: Vec<Point> = ps
                        .iter()
                        .filter_map(|p| match p.core {
                            Core::Segment(a, _) => Some(a),
                            _ => None,
                        })
                        .collect();
                    if let Some(Core::Segment(_, b)) = ps.last().map(|p| &p.core) {
                        v.push(*b);
                    }
                    v
                }
            };
            for w in pts.windows(2) {
                let _ = writeln!(
                    s,
                    "{fi}<Features><Line startX=\"{}\" startY=\"{}\" endX=\"{}\" endY=\"{}\"><LineDescRef id=\"{lid}\"/></Line></Features>",
                    n(w[0].x), n(w[0].y), n(w[1].x), n(w[1].y)
                );
            }
        }
        for v in board.vias.values().filter(|v| v.layers().any(|x| x == l)) {
            let prim = dict.pad(&PadShape::Circle { d: v.diameter });
            let s = sets.entry(net_of(v.net)).or_default();
            let _ = writeln!(
                s,
                "{fi}<Pad><Location x=\"{}\" y=\"{}\"/><StandardPrimitiveRef id=\"{prim}\"/></Pad>",
                n(v.at.x),
                n(v.at.y)
            );
        }
        for f in board.footprints.values() {
            for (pd, pp) in f.package.pads.iter().zip(f.pads(c)) {
                if !pp.layers.contains(&l) || pd.kind == PadKind::Npth {
                    continue;
                }
                let prim = dict.pad(&pd.shape);
                let rot = f.transform().apply_angle(pd.rotation);
                let s = sets.entry(net_of(pp.net)).or_default();
                let _ = writeln!(
                    s,
                    "{fi}<Pad><Xform rotation=\"{}\" mirror=\"{}\"/><Location x=\"{}\" y=\"{}\"/><StandardPrimitiveRef id=\"{prim}\"/><PinRef componentRef=\"{}\" pin=\"{}\"/></Pad>",
                    crate::geom::normalize_deg(rot),
                    f.side == Side::Bottom,
                    n(pp.center.x),
                    n(pp.center.y),
                    esc(&f.reference),
                    esc(&pd.name)
                );
            }
        }
        for z in board.zones.values() {
            if let Some(fill) = z.fill.get(&l) {
                let s = sets.entry(net_of(z.net)).or_default();
                for p in &fill.polys {
                    let _ = writeln!(s, "{fi}<Features>");
                    contour(s, p, &format!("{fi}  "));
                    let _ = writeln!(s, "{fi}</Features>");
                }
            }
        }
        for t in board.texts.values().filter(|t| t.layer == Layer::Copper(l)) {
            text_lines(sets.entry(None).or_default(), &mut dict, t, &fi);
        }
        write_layer(&mut step, &copper_name(l, c), &sets, ind);
    }
    // Legend.
    for (side, lname) in [(Side::Top, "SILK_TOP"), (Side::Bottom, "SILK_BOTTOM")] {
        let mut s = String::new();
        let fi = format!("{ind}    ");
        for f in board.footprints.values().filter(|f| f.side == side) {
            let t = f.transform();
            for g in &f.package.silk {
                graphic_lines(&mut s, &mut dict, g, &t, &fi);
            }
        }
        for g in board
            .graphics
            .values()
            .filter(|g| g.layer == Layer::Silk(side))
        {
            graphic_lines(
                &mut s,
                &mut dict,
                &g.graphic,
                &crate::geom::Transform::IDENTITY,
                &fi,
            );
        }
        for t in board
            .texts
            .values()
            .filter(|t| t.layer == Layer::Silk(side))
        {
            text_lines(&mut s, &mut dict, t, &fi);
        }
        write_layer(&mut step, lname, &BTreeMap::from([(None, s)]), ind);
    }
    // Solder mask openings and paste, as their Gerber files have them.
    for (name, layer) in [
        ("MASK_TOP", GerberLayer::Mask(Side::Top)),
        ("PASTE_TOP", GerberLayer::Paste(Side::Top)),
        ("PASTE_BOTTOM", GerberLayer::Paste(Side::Bottom)),
        ("MASK_BOTTOM", GerberLayer::Mask(Side::Bottom)),
    ] {
        let set = layer_shapes(board, layer);
        write_layer(
            &mut step,
            name,
            &BTreeMap::from([(None, area_features(&set, ind))]),
            ind,
        );
    }
    let flex = flex_model(board);
    let extra = flex.as_ref().map(|f| rigid_flex::Extra::of(board, f));
    if let Some(x) = &extra {
        step.push_str(&x.artwork(ind));
    }
    // Drills per span.
    let mut spans: BTreeMap<(CopperIndex, CopperIndex, bool), String> = BTreeMap::new();
    for v in board.vias.values() {
        let s = spans.entry((v.from, v.to, true)).or_default();
        let _ = writeln!(
            s,
            "{ind}    <Hole name=\"V{}\" diameter=\"{}\" platingStatus=\"VIA\" plusTol=\"0\" minusTol=\"0\" x=\"{}\" y=\"{}\"/>",
            v.id.0, n(v.drill), n(v.at.x), n(v.at.y)
        );
    }
    let slots: Vec<Point> = crate::fab::drill::footprint_holes(board)
        .into_iter()
        .enumerate()
        .filter_map(|(k, (plated, h))| {
            let (a, b) = h.slot?;
            let s = spans.entry((0, c - 1, plated)).or_default();
            let (dx, dy) = ((b.x - a.x) as f64, (b.y - a.y) as f64);
            let shape = dict.pad(&PadShape::Oval {
                w: a.dist(b).round() as Coord + h.dia,
                h: h.dia,
            });
            let _ = writeln!(
                s,
                "{ind}    <SlotCavity name=\"S{}\" platingStatus=\"{}\" plusTol=\"0\" minusTol=\"0\"><Location x=\"{}\" y=\"{}\"/><Xform rotation=\"{}\"/><StandardPrimitiveRef id=\"{shape}\"/></SlotCavity>",
                k + 1,
                if plated { "PLATED" } else { "NONPLATED" },
                n(h.at.x),
                n(h.at.y),
                crate::geom::normalize_deg(dy.atan2(dx).to_degrees())
            );
            Some(h.at)
        })
        .collect();
    for p in board.all_pads() {
        if let Some(d) = p.drill {
            let s = spans.entry((0, c - 1, p.plated)).or_default();
            if slots.contains(&p.center) {
                continue;
            }
            let _ = writeln!(
                s,
                "{ind}    <Hole name=\"{}\" diameter=\"{}\" platingStatus=\"{}\" plusTol=\"0\" minusTol=\"0\" x=\"{}\" y=\"{}\"/>",
                esc(&format!("{}-{}", p.footprint.0, p.name)),
                n(d),
                if p.plated { "PLATED" } else { "NONPLATED" },
                n(p.center.x),
                n(p.center.y)
            );
        }
    }
    let drill_name = |(a, b, pl): (CopperIndex, CopperIndex, bool)| {
        format!("DRILL_{}_{}{}", a + 1, b + 1, if pl { "" } else { "_NPTH" })
    };
    for (k, body) in &spans {
        let _ = writeln!(step, "{ind}<LayerFeature layerRef=\"{}\">", drill_name(*k));
        let _ = writeln!(step, "{ind}  <Set>");
        step.push_str(body);
        let _ = writeln!(step, "{ind}  </Set>");
        let _ = writeln!(step, "{ind}</LayerFeature>");
    }

    if let Some(x) = &extra {
        step.push_str(&x.areas(&mut dict, ind));
    }

    // Assemble.
    let mut layers = layer_names(board);
    if let Some(x) = &extra {
        layers = x.layers.clone();
    }
    let mut x = String::new();
    x.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    x.push_str("<IPC-2581 revision=\"C\" xmlns=\"http://webstds.ipc.org/2581\" xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\">\n");
    x.push_str("  <Content roleRef=\"Owner\">\n    <FunctionMode mode=\"USERDEF\"/>\n");
    let _ = writeln!(x, "    <StepRef name=\"{}\"/>", esc(&board.name));
    for (l, _, _) in &layers {
        let _ = writeln!(x, "    <LayerRef name=\"{}\"/>", esc(l));
    }
    for k in spans.keys() {
        let _ = writeln!(x, "    <LayerRef name=\"{}\"/>", drill_name(*k));
    }
    x.push_str("    <BomRef name=\"BOM\"/>\n");
    x.push_str("    <DictionaryLineDesc units=\"MILLIMETER\">\n");
    let mut lines: Vec<(&String, &Coord)> = dict.lines.iter().map(|(w, id)| (id, w)).collect();
    lines.sort();
    for (id, w) in lines {
        let _ = writeln!(
            x,
            "      <EntryLineDesc id=\"{id}\"><LineDesc lineEnd=\"ROUND\" lineWidth=\"{}\"/></EntryLineDesc>",
            n(*w)
        );
    }
    x.push_str("    </DictionaryLineDesc>\n");
    x.push_str("    <DictionaryStandard units=\"MILLIMETER\">\n");
    let mut shapes: Vec<(&String, &String)> = dict.shapes.iter().map(|(b, id)| (id, b)).collect();
    shapes.sort();
    for (id, body) in shapes {
        if body.starts_with("<Contour") {
            continue;
        }
        let _ = writeln!(x, "      <EntryStandard id=\"{id}\">{body}</EntryStandard>");
    }
    x.push_str("    </DictionaryStandard>\n    <DictionaryUser units=\"MILLIMETER\">\n");
    for (body, id) in &dict.shapes {
        if body.starts_with("<Contour") {
            let _ = writeln!(x, "      <EntryUser id=\"{id}\"><UserSpecial>\n{body}      </UserSpecial></EntryUser>");
        }
    }
    x.push_str("    </DictionaryUser>\n  </Content>\n");
    x.push_str("  <LogisticHeader>\n    <Role id=\"Owner\" roleFunction=\"SENDER\"/>\n    <Enterprise id=\"RunMat\" code=\"NONE\"/>\n    <Person name=\"RunMat\" enterpriseRef=\"RunMat\" roleRef=\"Owner\"/>\n  </LogisticHeader>\n");
    let _ = writeln!(
        x,
        "  <HistoryRecord number=\"1\" origination=\"2000-01-01T00:00:00\" software=\"RunMat\" lastChange=\"2000-01-01T00:00:00\">\n    <FileRevision fileRevisionId=\"1\" comment=\"\" label=\"\">\n      <SoftwarePackage name=\"runmat-circuit\" revision=\"{}\" vendor=\"Dystr\"><Certification certificationStatus=\"SELFTEST\"/></SoftwarePackage>\n    </FileRevision>\n  </HistoryRecord>",
        env!("CARGO_PKG_VERSION")
    );
    // BOM: one item per part, with its designators.
    let mut items: BTreeMap<(String, String), Vec<&crate::layout::Footprint>> = BTreeMap::new();
    for f in board.footprints.values().filter(|f| f.fitted) {
        let part = part_of(f);
        items
            .entry((part, f.package.name.clone()))
            .or_default()
            .push(f);
    }
    let _ = writeln!(x, "  <Bom name=\"BOM\">\n    <BomHeader assembly=\"{}\" revision=\"1\"><StepRef name=\"{}\"/></BomHeader>", esc(&board.name), esc(&board.name));
    for ((part, pkg), fs) in &items {
        let _ = writeln!(
            x,
            "    <BomItem OEMDesignNumberRef=\"{}\" quantity=\"{}\" pinCount=\"{}\" category=\"ELECTRICAL\">",
            esc(part),
            fs.len(),
            fs[0].package.pads.len()
        );
        for f in fs {
            let side = land_layer(board, f);
            let _ = writeln!(
                x,
                "      <RefDes name=\"{}\" packageRef=\"{}\" populate=\"true\" layerRef=\"{}\"/>",
                esc(&f.reference),
                esc(pkg),
                esc(&side)
            );
        }
        x.push_str("      <Characteristics category=\"ELECTRICAL\"/>\n    </BomItem>\n");
    }
    x.push_str("  </Bom>\n");
    let _ = writeln!(
        x,
        "  <Ecad name=\"{}\">\n    <CadHeader units=\"MILLIMETER\">{}</CadHeader>\n    <CadData>",
        esc(&board.name),
        extra.as_ref().map(|x| x.specs()).unwrap_or_default()
    );
    for (l, func, side) in &layers {
        let _ = writeln!(
            x,
            "      <Layer name=\"{}\" layerFunction=\"{func}\" side=\"{side}\" polarity=\"POSITIVE\"/>",
            esc(l)
        );
    }
    for (k, sl) in board.stackup.layers.iter().enumerate() {
        // A flex board's dielectrics are in its layer list.
        if let (Some(role), None) = (sl.role(), &extra) {
            let _ = writeln!(
                x,
                "      <Layer name=\"{}\" layerFunction=\"{}\" side=\"INTERNAL\" polarity=\"POSITIVE\"/>",
                stack_layer_name(board, k),
                dielectric_function(role)
            );
        }
    }
    for k in spans.keys() {
        let _ = writeln!(
            x,
            "      <Layer name=\"{}\" layerFunction=\"DRILL\" side=\"ALL\" polarity=\"POSITIVE\"><Span fromLayer=\"{}\" toLayer=\"{}\"/></Layer>",
            drill_name(*k),
            esc(&copper_name(k.0, c)),
            esc(&copper_name(k.1, c))
        );
    }
    // Stackup.
    if let Some(extra) = &extra {
        x.push_str(&extra.stackups());
    } else {
        primary_stackup(board, &mut x);
    }
    let _ = writeln!(x, "      <Step name=\"{}\">", esc(&board.name));
    x.push_str(&step);
    x.push_str("      </Step>\n    </CadData>\n  </Ecad>\n</IPC-2581>\n");
    x
}

fn dielectric_function(role: DielectricRole) -> &'static str {
    match role {
        DielectricRole::Core | DielectricRole::Air => "DIELCORE",
        DielectricRole::Adhesive => "DIELADHV",
        DielectricRole::Bondply => "DIELBONDPLY",
        DielectricRole::Prepreg | DielectricRole::LowFlow => "DIELPREG",
    }
}

/// One `Features` per polygon of `set`.
fn area_features(set: &PolySet, ind: &str) -> String {
    let mut s = String::new();
    for p in &set.polys {
        let _ = writeln!(s, "{ind}    <Features>");
        contour(&mut s, p, &format!("{ind}      "));
        let _ = writeln!(s, "{ind}    </Features>");
    }
    s
}

fn primary_stackup(board: &Board, x: &mut String) {
    let c = board.copper_count();
    let total = board.stackup.thickness();
    let _ = writeln!(
        x,
        "      <Stackup name=\"PRIMARY\" overallThickness=\"{}\" tolPlus=\"0\" tolMinus=\"0\" whereMeasured=\"METAL\" stackupStatus=\"PROPOSED\">\n        <StackupGroup name=\"PRIMARY\" thickness=\"{}\" tolPlus=\"0\" tolMinus=\"0\">",
        n(total),
        n(total)
    );
    let mut seq = 1;
    for (k, sl) in board.stackup.layers.iter().enumerate() {
        let is_cu = |x: &crate::layout::StackLayer| {
            matches!(x.kind, crate::layout::StackKind::Copper { .. })
        };
        let name = if is_cu(sl) {
            let ci = board.stackup.layers[..k]
                .iter()
                .filter(|x| is_cu(x))
                .count() as CopperIndex;
            copper_name(ci, c)
        } else {
            stack_layer_name(board, k)
        };
        let _ = writeln!(
            x,
            "          <StackupLayer layerOrGroupRef=\"{}\" thickness=\"{}\" tolPlus=\"0\" tolMinus=\"0\" sequence=\"{seq}\"/>",
            esc(&name),
            n(sl.thickness)
        );
        seq += 1;
    }
    x.push_str("        </StackupGroup>\n      </Stackup>\n");
}

/// Each component's part in the bill of materials: its part number, else its value. The file
/// allows one item per part, so a value on two packages, or none at all, takes the package's
/// name too.
fn part_names<'a>(
    board: &'a Board,
    bom_parts: &'a BTreeMap<String, String>,
) -> impl Fn(&crate::layout::Footprint) -> String + 'a {
    let own = move |f: &crate::layout::Footprint| {
        let known = bom_parts.get(&f.reference);
        known.cloned().unwrap_or_else(|| f.value.clone())
    };
    let mut packages: BTreeMap<String, std::collections::BTreeSet<&str>> = BTreeMap::new();
    for f in board.footprints.values() {
        packages.entry(own(f)).or_default().insert(&f.package.name);
    }
    move |f| {
        let part = own(f);
        match packages.get(&part).map_or(0, |p| p.len()) {
            _ if part.is_empty() => f.package.name.clone(),
            0 | 1 => part,
            _ => format!("{part} {}", f.package.name),
        }
    }
}

/// The copper layer a component stands on: its lands' own foil, which on a flex tail is not
/// the outer layer of the rigid board.
fn land_layer(board: &Board, f: &crate::layout::Footprint) -> String {
    let c = board.copper_count();
    let outer = if f.side == Side::Top { 0 } else { c - 1 };
    let own = f
        .pads(c)
        .iter()
        .find(|p| p.drill.is_none() && p.layers.len() == 1)
        .and_then(|p| p.layers.first().copied());
    copper_name(own.unwrap_or(outer), c)
}

fn write_layer(out: &mut String, layer: &str, sets: &BTreeMap<Option<String>, String>, ind: &str) {
    if sets.values().all(|s| s.is_empty()) {
        return;
    }
    let _ = writeln!(out, "{ind}<LayerFeature layerRef=\"{}\">", esc(layer));
    for (net, body) in sets {
        if body.is_empty() {
            continue;
        }
        match net {
            Some(nm) => {
                let _ = writeln!(out, "{ind}  <Set net=\"{}\">", esc(nm));
            }
            None => {
                let _ = writeln!(out, "{ind}  <Set>");
            }
        }
        out.push_str(body);
        let _ = writeln!(out, "{ind}  </Set>");
    }
    let _ = writeln!(out, "{ind}</LayerFeature>");
}

/// The name of non-copper stackup layer `k`: the mask, paste and legend layers by side (above
/// the first copper layer is the top), dielectrics as `DIELECTRIC_<k>`.
fn stack_layer_name(board: &Board, k: usize) -> String {
    use crate::layout::StackKind;
    let first_cu = board
        .stackup
        .layers
        .iter()
        .position(|l| matches!(l.kind, StackKind::Copper { .. }))
        .unwrap_or(0);
    let side = if k < first_cu { "TOP" } else { "BOTTOM" };
    match board.stackup.layers[k].kind {
        StackKind::SolderMask | StackKind::Coverlay => format!("MASK_{side}"),
        StackKind::Paste => format!("PASTE_{side}"),
        StackKind::Silkscreen => format!("SILK_{side}"),
        _ => format!("DIELECTRIC_{k}"),
    }
}
