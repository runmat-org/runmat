//! What the fabrication drawing of a flex board says about the flat blank: its features measured
//! from one datum, a stackup table for each construction, the thickness of each region, and the
//! thickness a connector grips at each stiffener.
//!
//! A dash in a table means the layout states no value.

use super::super::flex::{area_name, bend_step};
use super::super::plan::layer_rows;
use super::super::GerberLayer;
use super::sheet::{chain_line, datum, deg, edges, fan, len, notes, thick, Edge, SheetText};
use super::{table, Drawing, PEN, THIN};
use crate::flex::construction::{inside, polygon_set, Area};
use crate::flex::cover::{buildups, lands, Buildup};
use crate::flex::limits::{LimitUnit, FLEX_LIMITS};
use crate::flex::FlexModel;
use crate::geom::poly::PolySet;
use crate::geom::{mm, to_mm, Coord, Point, Rect};
use crate::layout::{Board, Side};
use crate::stack::{StackKind, StackLayer, Stackup};
use std::collections::BTreeSet;

pub(super) const NONE: &str = "-";

pub(super) fn side_word(s: Side) -> &'static str {
    match s {
        Side::Top => "top",
        Side::Bottom => "bottom",
    }
}

/// `value +/- tolerance`, the tolerance only when stated.
fn with_tolerance(value: Coord, tolerance: Coord) -> String {
    match tolerance {
        0 => thick(value),
        t => format!("{} +/-{}", thick(value), thick(t)),
    }
}

/// The least or most a thickness may be; a dash when no layer in it states a tolerance.
fn limit(v: Coord, nominal: Coord) -> String {
    match v == nominal {
        true => NONE.into(),
        false => thick(v),
    }
}

/// One feature of the flat blank.
struct Feature {
    name: String,
    /// The callout on the plan; none for one only the table lists.
    callout: Option<(Point, String)>,
    extent: Rect,
    /// Its edges are dimensioned on the plan.
    dimensioned: bool,
    layer: Option<GerberLayer>,
}

fn middle(set: &PolySet) -> Point {
    let c = set.bbox().center();
    match set.contains(c) {
        Some(true) => c,
        _ => inside(set),
    }
}

fn features(board: &Board, flex: &FlexModel) -> Vec<Feature> {
    let mut out = vec![Feature {
        name: "board".into(),
        callout: None,
        extent: board.outline.bbox(),
        dimensioned: false,
        layer: Some(GerberLayer::Profile),
    }];
    let regional = flex.construction.is_regional();
    let areas = &flex.construction.areas[..if regional {
        flex.construction.areas.len()
    } else {
        0
    }];
    for (k, a) in (0u16..).zip(areas) {
        let n = a.outline.polys.len();
        for (i, p) in a.outline.polys.iter().enumerate() {
            let set = PolySet {
                polys: vec![p.clone()],
            };
            let name = match n {
                1 => format!("region {}", area_name(a)),
                _ => format!("region {}, part {} of {n}", area_name(a), i + 1),
            };
            out.push(Feature {
                name,
                callout: Some((middle(&set), format!("region {}", area_name(a)))),
                extent: p.bbox(),
                dimensioned: true,
                layer: Some(GerberLayer::Region(k)),
            });
        }
    }
    for (k, b) in board.flex.bends.iter().enumerate() {
        let quarter = |a: Coord, b: Coord| a + (b - a) / 4;
        let at = Point::new(quarter(b.a.x, b.b.x), quarter(b.a.y, b.b.y));
        out.push(Feature {
            name: format!("bend {}, line", b.name),
            callout: Some((at, format!("bend {}", b.name))),
            extent: Rect::new(b.a, b.b),
            dimensioned: true,
            layer: Some(GerberLayer::Bends),
        });
        if let Some(Some(s)) = flex.folds.strips.get(k) {
            if !s.area.is_empty() {
                out.push(Feature {
                    name: format!("bend {}, curved strip", b.name),
                    callout: None,
                    extent: s.area.bbox(),
                    dimensioned: false,
                    layer: None,
                });
            }
        }
    }
    for side in [Side::Top, Side::Bottom] {
        let film = flex.cover.extent(side);
        for (i, p) in film.polys.iter().enumerate() {
            out.push(Feature {
                name: match film.polys.len() {
                    1 => format!("{} coverlay", side_word(side)),
                    n => format!("{} coverlay, part {} of {n}", side_word(side), i + 1),
                },
                callout: None,
                extent: p.bbox(),
                dimensioned: false,
                layer: Some(GerberLayer::Coverlay(side)),
            });
        }
    }
    for c in &board.flex.coverlays {
        for (i, w) in c.windows.iter().enumerate() {
            let set = polygon_set(&w.outline);
            if set.is_empty() {
                continue;
            }
            let name = format!("{} coverlay window {}", side_word(c.side), i + 1);
            out.push(Feature {
                callout: Some((set.bbox().max, format!("window {}", i + 1))),
                name,
                extent: set.bbox(),
                dimensioned: false,
                layer: Some(GerberLayer::Coverlay(c.side)),
            });
        }
    }
    for (k, s) in (0u16..).zip(&board.flex.stiffeners) {
        let what = if s.plate.is_some() {
            "stiffener"
        } else {
            "tape"
        };
        let bb = s.area().bbox();
        out.push(Feature {
            name: format!("{what} {}", s.name),
            callout: Some((bb.min, format!("{what} {}", s.name))),
            extent: bb,
            dimensioned: true,
            layer: Some(match s.plate {
                Some(_) => GerberLayer::Stiffener(k),
                None => GerberLayer::Adhesive(k),
            }),
        });
        if s.plate.is_some() && s.attach.outline.is_some() {
            out.push(Feature {
                name: format!("adhesive under {}", s.name),
                callout: None,
                extent: super::super::flex::adhesive(s).bbox(),
                dimensioned: false,
                layer: Some(GerberLayer::Adhesive(k)),
            });
        }
    }
    out
}

/// What the plan points at, and what it calls it.
pub(super) fn callouts(board: &Board, flex: &FlexModel) -> Vec<(Point, String)> {
    let all = features(board, flex).into_iter();
    all.filter_map(|f| f.callout).collect()
}

/// Draws the features on the plan, names them below it, and gives the distance of every
/// transition, bend line and stiffener edge from the datum above and to the right.
pub(super) fn plan(d: &mut Drawing, board: &Board, flex: &FlexModel) {
    let bb = board.outline.bbox();
    for a in &flex.construction.areas {
        edges(d, &a.outline, THIN);
    }
    for side in [Side::Top, Side::Bottom] {
        edges(d, flex.cover.extent(side), THIN);
    }
    for w in board.flex.coverlays.iter().flat_map(|c| &c.windows) {
        edges(d, &polygon_set(&w.outline), THIN);
    }
    for s in &board.flex.stiffeners {
        edges(d, &s.area(), THIN);
    }
    for b in &board.flex.bends {
        chain_line(d, b.a, b.b, PEN);
    }
    let features = features(board, flex);
    let (mut xs, mut ys) = (BTreeSet::new(), BTreeSet::new());
    for f in features.iter().filter(|f| f.dimensioned) {
        xs.extend([f.extent.min.x, f.extent.max.x]);
        ys.extend([f.extent.min.y, f.extent.max.y]);
    }
    let above = xs
        .into_iter()
        .map(|x| (Point::new(x, bb.max.y + mm(1.0)), len(x - bb.min.x)));
    fan(d, above.collect(), Edge::Above(bb.max.y + mm(3.0)));
    let right = ys
        .into_iter()
        .map(|y| (Point::new(bb.max.x + mm(1.0), y), len(y - bb.min.y)));
    fan(d, right.collect(), Edge::Right(bb.max.x + mm(4.0)));
    datum(d, bb);
    fan(d, callouts(board, flex), Edge::Below(bb.min.y - mm(9.0)));
}

/// Where the outlines of the flat blank are, from the datum.
pub(super) fn feature_table(d: &mut Drawing, board: &Board, flex: &FlexModel, at: Point) -> Coord {
    let zero = board.outline.bbox().min;
    let files = layer_rows(board);
    let rows: Vec<Vec<String>> = features(board, flex)
        .into_iter()
        .map(|f| {
            let file = files
                .iter()
                .find(|r| r.gerber.is_some() && r.gerber == f.layer)
                .and_then(|r| r.file.clone());
            vec![
                f.name,
                len(f.extent.min.x - zero.x),
                len(f.extent.max.x - zero.x),
                len(f.extent.min.y - zero.y),
                len(f.extent.max.y - zero.y),
                file.unwrap_or_else(|| NONE.into()),
            ]
        })
        .collect();
    table(
        d,
        at,
        "FLAT BLANK, FROM THE DATUM (mm)",
        &["Feature", "X from", "X to", "Y from", "Y to", "Outline in"],
        &rows,
        0,
    )
}

fn kind(l: &StackLayer) -> &'static str {
    match &l.kind {
        StackKind::Copper { .. } => "copper",
        StackKind::Dielectric { role } => role.label(),
        StackKind::Coverlay => "coverlay",
        StackKind::SolderMask => "solder mask",
        StackKind::Silkscreen => "legend",
        StackKind::Paste => "paste",
    }
}

/// The constructions of the board, each with the areas that use it.
fn stacks(flex: &FlexModel) -> Vec<(&Stackup, Vec<&Area>)> {
    let mut out: Vec<(&Stackup, Vec<&Area>)> = Vec::new();
    for a in &flex.construction.areas {
        match out.iter_mut().find(|(s, _)| **s == a.stackup) {
            Some((_, areas)) => areas.push(a),
            None => out.push((&a.stackup, vec![a])),
        }
    }
    out
}

/// A table for each construction, titled with the regions that have it.
pub(super) fn stackup_tables(d: &mut Drawing, flex: &FlexModel, at: Point) -> Coord {
    let mut y = at.y;
    let stated = |v: Coord| match v {
        0 => NONE.to_owned(),
        v => format!("{:.4}", to_mm(v)),
    };
    for (stack, areas) in stacks(flex) {
        let rows: Vec<Vec<String>> = stack
            .layers
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let mut row = vec![
                    (i + 1).to_string(),
                    l.name.clone(),
                    kind(l).to_owned(),
                    l.material.name.clone(),
                    format!("{:.4}", to_mm(l.thickness)),
                    stated(l.tolerance),
                ];
                row.extend(match &l.kind {
                    StackKind::Copper { weight_oz } => {
                        let process = l.foil.process.map(|p| p.word().replace('_', " "));
                        let foil: Vec<String> =
                            process.into_iter().chain(l.foil.temper.clone()).collect();
                        [
                            format!("{weight_oz} oz"),
                            match foil.is_empty() {
                                true => NONE.into(),
                                false => foil.join(", "),
                            },
                            l.foil.grain.map_or(NONE.into(), deg),
                            stated(l.foil.plating),
                        ]
                    }
                    _ => Default::default(),
                });
                row
            })
            .collect();
        let regions: Vec<&str> = areas
            .iter()
            .filter(|a| a.region.is_some())
            .map(|a| a.name.as_str())
            .collect();
        let rest = areas.iter().any(|a| a.region.is_none());
        let place = match (regions.len(), rest) {
            (0, _) if !flex.construction.is_regional() => "the whole board".to_owned(),
            (0, _) => "the board outside every region".to_owned(),
            (n, rest) => format!(
                "region{} {}{}",
                if n == 1 { "" } else { "s" },
                regions.join(", "),
                if rest {
                    " and the board outside every region"
                } else {
                    ""
                }
            ),
        };
        let what = if stack.flexible { "flexible" } else { "rigid" };
        y = table(
            d,
            Point::new(at.x, y),
            &format!("STACKUP {}, {what}, top to bottom: {place}", stack.name),
            &[
                "#",
                "Layer",
                "Type",
                "Material",
                "Thickness mm",
                "+/- mm",
                "Copper",
                "Foil",
                "Grain deg",
                "Plating mm",
            ],
            &rows,
            0,
        ) - mm(5.0);
    }
    y
}

/// The finished thickness of each region, with its coverlay and in a window.
pub(super) fn region_table(d: &mut Drawing, flex: &FlexModel, at: Point) -> Coord {
    let rows: Vec<Vec<String>> = flex
        .construction
        .areas
        .iter()
        .map(|a| {
            let full = flex.cover.section_with(a, true, true);
            let bare = flex.cover.section_with(a, false, false);
            vec![
                area_name(a).to_owned(),
                a.stackup.name.clone(),
                a.foils.len().to_string(),
                thick(full.thickness),
                limit(2 * full.thickness - full.max_thickness, full.thickness),
                limit(full.max_thickness, full.thickness),
                match bare == full {
                    true => NONE.into(),
                    false => thick(bare.thickness),
                },
                thick(full.top),
            ]
        })
        .collect();
    table(
        d,
        at,
        "FINISHED THICKNESS OF EACH REGION (mm)",
        &[
            "Region",
            "Stackup",
            "Copper layers",
            "Thickness",
            "Least",
            "Most",
            "Coverlay open",
            "Top face depth",
        ],
        &rows,
        0,
    )
}

/// Each stiffener or tape, and the thickness of the board where it is.
pub(super) fn stiffener_table(
    d: &mut Drawing,
    board: &Board,
    flex: &FlexModel,
    at: Point,
) -> Coord {
    let pads = lands(board);
    let rows: Vec<Vec<String>> = board
        .flex
        .stiffeners
        .iter()
        .map(|s| {
            let built = buildups(board, &flex.construction, &flex.cover, &pads, s);
            let each = |f: fn(&Buildup) -> String| {
                let mut v: Vec<String> = built.iter().map(f).collect();
                v.dedup();
                match v.is_empty() {
                    true => NONE.into(),
                    false => v.join(" / "),
                }
            };
            vec![
                s.name.clone(),
                side_word(s.side).into(),
                s.plate.as_ref().map_or(NONE.into(), |p| {
                    format!(
                        "{} {}",
                        p.material.name,
                        with_tolerance(p.thickness, p.tolerance)
                    )
                }),
                format!(
                    "{} {}",
                    s.attach.material.name,
                    with_tolerance(s.attach.thickness, s.attach.tolerance)
                ),
                match s.attach.pressure_sensitive {
                    true => "pressure sensitive".into(),
                    false => "bonded".into(),
                },
                each(|b| limit(b.min, b.nominal)),
                each(|b| thick(b.nominal)),
                each(|b| limit(b.max, b.nominal)),
                s.finished
                    .map_or(NONE.into(), |f| with_tolerance(f.thickness, f.tolerance)),
            ]
        })
        .collect();
    table(
        d,
        at,
        "STIFFENERS, ADHESIVE AND CONNECTOR GAUGE (mm)",
        &[
            "Name",
            "Side",
            "Plate",
            "Adhesive",
            "Bond",
            "Built up, least",
            "Nominal",
            "Most",
            "Gauge required",
        ],
        &rows,
        0,
    )
}

/// The bends in folding order, as far as the flat blank needs them.
pub(super) fn bend_table(d: &mut Drawing, board: &Board, flex: &FlexModel, at: Point) -> Coord {
    let mut order: Vec<usize> = (0..board.flex.bends.len()).collect();
    order.sort_by_key(|k| (bend_step(flex, *k).unwrap_or(usize::MAX), *k));
    let rows: Vec<Vec<String>> = order
        .into_iter()
        .map(|k| {
            let b = &board.flex.bends[k];
            let strip = flex.folds.strips[k].as_ref();
            vec![
                bend_step(flex, k).map_or(NONE.into(), |s| s.to_string()),
                b.name.clone(),
                deg(b.angle.abs()),
                if b.angle >= 0.0 { "top" } else { "bottom" }.into(),
                len(b.radius),
                strip.map_or(NONE.into(), |s| len(s.length.round() as Coord)),
                strip.map_or(NONE.into(), |s| thick(s.thickness)),
                match b.keepout {
                    0 => NONE.into(),
                    k => len(k),
                },
            ]
        })
        .collect();
    table(
        d,
        at,
        "BENDS (mm, deg)",
        &[
            "Step",
            "Bend",
            "Angle",
            "Folds toward",
            "Inside radius",
            "Developed length",
            "Thickness",
            "Keepout each side",
        ],
        &rows,
        0,
    )
}

/// The notes a flex board adds, the layout's own notes, and what RunMat assumes without them.
pub(super) fn flex_notes(
    d: &mut Drawing,
    board: &Board,
    flex: &FlexModel,
    general: Vec<String>,
    sheet: &SheetText,
    at: Point,
) -> Coord {
    let mut lines = general;
    let mut finishes: Vec<(&str, Vec<&str>)> = Vec::new();
    for (s, _) in stacks(flex) {
        if !s.finish.is_empty() {
            match finishes.iter_mut().find(|(f, _)| *f == s.finish) {
                Some((_, on)) => on.push(&s.name),
                None => finishes.push((&s.finish, vec![&s.name])),
            }
        }
        for (i, press) in s.lamination.iter().enumerate() {
            lines.push(format!(
                "Stackup {}, press {}: cure {}",
                s.name,
                i + 1,
                press.join(", ")
            ));
        }
    }
    for (finish, on) in finishes {
        lines.push(format!("Surface finish {finish} on {}", on.join(", ")));
    }
    for s in &board.flex.stiffeners {
        if let Some(f) = s.finished {
            lines.push(format!(
                "Connector gauge at {}: measure the finished thickness, {} mm, over the stiffener where contacts are open, or anywhere on it when none are",
                s.name,
                with_tolerance(f.thickness, f.tolerance)
            ));
        }
    }
    for c in &board.flex.coverlays {
        if let Some(by) = c.pad_windows {
            lines.push(format!(
                "Coverlay {} opens around each land, {} mm past its edge",
                c.name,
                len(by)
            ));
        }
        for (i, w) in c.windows.iter().enumerate() {
            if w.exposure > 0 || w.exposure_length > 0 {
                lines.push(format!(
                    "{} coverlay window {}: leave at least {} x {} mm of each land bare after registration and adhesive flow",
                    side_word(c.side),
                    i + 1,
                    len(w.exposure_length.max(w.exposure)),
                    len(w.exposure)
                ));
            }
        }
    }
    for def in &FLEX_LIMITS {
        // Zero turns a limit off.
        if let Some(v) = board.flex.limits.written(def.key).filter(|v| *v > 0.0) {
            let value = match def.unit {
                LimitUnit::Length => format!("{} mm", len(v.round() as Coord)),
                LimitUnit::Ratio => deg(v),
            };
            lines.push(format!(
                "Process limit, {value}: {}",
                def.summary.trim_end_matches('.').replace(". ", "; ")
            ));
        }
    }
    if !board.flex.bends.is_empty() {
        lines.push(format!(
            "Fold operations and installed dimensions are on {}-fold-drawing",
            board.name
        ));
    }
    lines.push(format!(
        "Each region's layers, artwork files and drill spans are listed in {}-regions.json, written with the Gerber files",
        board.name
    ));
    lines.push(
        "A dash means the layout states no value. Least and most count only the layer tolerances it states"
            .into(),
    );
    let mut y = notes(d, at, "NOTES", &lines);
    if !sheet.notes.is_empty() {
        y = notes(
            d,
            Point::new(at.x, y - mm(5.0)),
            "NOTES FROM THE LAYOUT",
            sheet.notes,
        );
    }
    let spans = !super::super::drill::holes(board).is_empty();
    let mut assumed = vec![format!(
        "Test coupons: one microsection coupon on each panel for each stackup ({}){}",
        stacks(flex)
            .iter()
            .map(|(s, _)| s.name.as_str())
            .collect::<Vec<_>>()
            .join(", "),
        if spans {
            ", with a hole of each plated drill span that passes through it"
        } else {
            ""
        }
    )];
    assumed.push(format!(
        "Acceptance: measured thicknesses within the tables above, every bend strip free of holes and lands, and continuity and isolation to netlist/{}.ipc on the flat board",
        board.name
    ));
    assumed.push("Performance class, foil and laminate certificates and the coupon design are not in the layout; agree them with the fabricator".into());
    notes(
        d,
        Point::new(at.x, y - mm(5.0)),
        "RUNMAT ASSUMPTIONS, UNLESS A NOTE FROM THE LAYOUT SAYS OTHERWISE",
        &assumed,
    )
}
