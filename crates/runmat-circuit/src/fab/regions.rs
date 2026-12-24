//! The region list of a board with flex data (`<board>-regions.json`).
//!
//! A Gerber set has one job file with one stackup. This list says what that leaves out: each
//! region's own layers, top to bottom, with materials and finished thicknesses, the file each
//! layer's artwork is in, the drill files that enter the region with the layers they pass
//! there, the coverlay, the stiffeners with their adhesives, and the bends in folding order.
//! Lengths are millimetres. An ODB++ job carries the same list under `user/`.

use super::drill::{holes, Hole, Span};
use super::flex::{area_name, bend_step, coverlay, LayerTable};
use super::GerberLayer;
use crate::flex::construction::Area;
use crate::flex::{Duty, FlexModel};
use crate::geom::poly::PolySet;
use crate::geom::Coord;
use crate::layer_set::CopperIndex;
use crate::layout::{Board, Side};
use crate::stack::{StackKind, StackLayer};
use serde_json::{json, Value};

fn side_word(s: Side) -> &'static str {
    match s {
        Side::Top => "top",
        Side::Bottom => "bottom",
    }
}

fn kind_word(l: &StackLayer) -> &'static str {
    match &l.kind {
        StackKind::Copper { .. } => "copper",
        StackKind::Dielectric { role } => role.label(),
        StackKind::Coverlay => "coverlay",
        StackKind::SolderMask => "solder mask",
        StackKind::Silkscreen => "legend",
        StackKind::Paste => "paste",
    }
}

/// A length in millimetres, as short as it was written.
fn len(v: Coord) -> f64 {
    v as f64 / 1e6
}

fn point(p: crate::geom::Point) -> Value {
    json!([len(p.x), len(p.y)])
}

fn outline(set: &PolySet) -> Value {
    let ring = |r: &crate::geom::poly::Ring| r.iter().map(|p| point(*p)).collect::<Vec<_>>();
    set.polys
        .iter()
        .map(|p| p.rings().map(ring).collect::<Vec<_>>())
        .collect()
}

/// The holes of `area`, by drill file, with the local foils each file's holes pass.
fn drills(
    prefix: Option<&str>,
    area: &Area,
    names: &[String],
    all: &[(Span, Vec<Hole>)],
    n: CopperIndex,
) -> Vec<Value> {
    all.iter()
        .filter_map(|(span, holes)| {
            let count = holes
                .iter()
                .filter(|h| area.outline.contains(h.at) == Some(true))
                .count();
            if count == 0 {
                return None;
            }
            let passed: Vec<&String> = area
                .foils
                .iter()
                .filter(|f| (span.from..=span.to).contains(*f))
                .filter_map(|f| names.get(*f as usize))
                .collect();
            Some(json!({
                "file": prefix.map(|p| format!("{p}{}", span.file_name(n))),
                "plated": span.plated,
                "holes": count,
                "layers": passed,
                "throughRegion": passed.len() == area.foils.len(),
            }))
        })
        .collect()
}

/// The list. `files` are the Gerber files written, by name, with the layer each holds; drill
/// files are named when `drill` says they are written too.
pub fn region_list(
    board: &Board,
    flex: &FlexModel,
    files: &[(String, GerberLayer)],
    drill: bool,
) -> String {
    let prefix = drill.then(|| format!("../drill/{}-", board.name));
    let n = board.copper_count();
    let names = board.stackup.copper_names();
    let table = LayerTable::of(board, flex);
    let file = |layer: GerberLayer| {
        let found = files.iter().find(|(_, l)| *l == layer);
        found.map(|(f, _)| f.clone())
    };
    let all: Vec<(Span, Vec<Hole>)> = holes(board).into_iter().collect();
    let regions: Vec<Value> = flex
        .construction
        .areas
        .iter()
        .enumerate()
        .map(|(k, a)| {
            let layers: Vec<Value> = table.areas[k]
                .iter()
                .zip(&a.stackup.layers)
                .map(|(at, l)| {
                    let t = &table.layers[*at];
                    let art = match (&l.kind, t.foil, t.side) {
                        (StackKind::Copper { .. }, Some(i), _) => file(GerberLayer::Copper(i)),
                        (StackKind::SolderMask, _, Some(s)) => file(GerberLayer::Mask(s)),
                        (StackKind::Coverlay, _, Some(s)) => file(GerberLayer::Coverlay(s)),
                        _ => None,
                    };
                    let mut v = json!({
                        "name": t.name,
                        "kind": kind_word(l),
                        "material": l.material.name,
                        "thickness": len(l.thickness),
                        "tolerance": len(l.tolerance),
                        "file": art,
                    });
                    if l.is_copper() {
                        v["plating"] = len(l.foil.plating).into();
                        v["foil"] = l.foil.process.map(|p| p.word()).into();
                        v["grainDegrees"] = l.foil.grain.into();
                        v["temper"] = l.foil.temper.clone().into();
                    }
                    v
                })
                .collect();
            json!({
                "name": area_name(a),
                "stackup": a.stackup.name,
                "flexible": a.stackup.flexible,
                "thickness": len(a.stackup.thickness()),
                "topFaceBelowPrimary": len(a.depth),
                "lamination": a.stackup.lamination,
                "outlineFile": file(GerberLayer::Region(k as u16)),
                "outline": outline(&a.outline),
                "layers": layers,
                "drills": drills(prefix.as_deref(), a, &names, &all, n),
            })
        })
        .collect();
    let covers: Vec<Value> = [Side::Top, Side::Bottom]
        .into_iter()
        .filter(|s| !coverlay(flex, *s).is_empty())
        .map(|s| {
            json!({
                "side": side_word(s),
                "file": file(GerberLayer::Coverlay(s)),
                "windows": flex.cover.openings(s).len(),
            })
        })
        .collect();
    let stiffeners: Vec<Value> = (0u16..)
        .zip(&board.flex.stiffeners)
        .map(|(k, s)| {
            json!({
                "name": s.name,
                "side": side_word(s.side),
                "material": s.plate.as_ref().map(|p| p.material.name.clone()),
                "thickness": s.plate.as_ref().map(|p| len(p.thickness)),
                "file": s.plate.as_ref().and_then(|_| file(GerberLayer::Stiffener(k))),
                "adhesive": {
                    "material": s.attach.material.name,
                    "pressureSensitive": s.attach.pressure_sensitive,
                    "thickness": len(s.attach.thickness),
                    "file": file(GerberLayer::Adhesive(k)),
                },
                "finishedThickness": s.finished.map(|f| json!({
                    "nominal": len(f.thickness),
                    "tolerance": len(f.tolerance),
                })),
            })
        })
        .collect();
    let bends: Vec<Value> = board
        .flex
        .bends
        .iter()
        .enumerate()
        .map(|(k, b)| {
            json!({
                "name": b.name,
                "from": point(b.a),
                "to": point(b.b),
                "insideRadius": len(b.radius),
                "angleDegrees": b.angle,
                "insideFace": if b.angle >= 0.0 { "top" } else { "bottom" },
                "step": bend_step(flex, k),
                "duty": b.duty.as_ref().map(|d| match d {
                    Duty::Install => "install",
                    Duty::Repeated(_) => "repeated",
                }),
            })
        })
        .collect();
    let list = json!({
        "board": board.name,
        "units": "mm",
        "boardOutlineFile": file(GerberLayer::Profile),
        "bendLinesFile": file(GerberLayer::Bends),
        "regions": regions,
        "coverlays": covers,
        "stiffeners": stiffeners,
        "bends": bends,
    });
    let mut s = serde_json::to_string_pretty(&list).unwrap_or_default();
    s.push('\n');
    s
}
