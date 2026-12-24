//! What an ODB++ job adds for a board with regions or flex statements.

use super::{n, odb_copper, Row};
use crate::fab::flex::{adhesive, area_name, bend_strip, coverlay, file_word, LayerTable};
use crate::flex::FlexModel;
use crate::geom::poly::{area2, PolySet};
use crate::geom::to_mm;
use crate::layout::{Board, Side};
use crate::stack::{DielectricRole, StackKind};
use std::collections::BTreeSet;
use std::fmt::Write as _;

fn entity(name: &str, used: &mut BTreeSet<String>) -> String {
    let word = file_word(name).to_ascii_lowercase();
    let mut out = word.clone();
    let mut k = 2;
    while !used.insert(out.clone()) {
        out = format!("{word}_{k}");
        k += 1;
    }
    out
}

/// Rewrites `rows` with every physical layer in its place, and returns the `zones` file.
pub(super) fn extend(board: &Board, flex: &FlexModel, rows: &mut Vec<Row>) -> String {
    let c = board.copper_count();
    let table = LayerTable::of(board, flex);
    let whole = crate::flex::construction::board_area(board);
    let mut used: BTreeSet<String> = rows.iter().map(|r| r.name.clone()).collect();
    let mut out: Vec<Row> = Vec::new();
    // The matrix row of each layer of the table.
    let mut at: Vec<Option<usize>> = vec![None; table.layers.len()];
    let mut base = std::mem::take(rows).into_iter().peekable();
    let copper_or_below = |r: &Row| r.kind == "SIGNAL" || r.name.starts_with("bottom_");
    while base.peek().is_some_and(|r| !copper_or_below(r)) {
        out.extend(base.next());
    }
    let plates = |side: Side, out: &mut Vec<Row>, used: &mut BTreeSet<String>| {
        for s in board.flex.stiffeners.iter().filter(|s| s.side == side) {
            let mut glue = Row::new(entity(&format!("adhesive_{}", s.name), used), "DOCUMENT");
            let kind = if s.attach.pressure_sensitive {
                glue.kind = "MASK";
                "PSA"
            } else {
                "AREA"
            };
            glue.fields.push(("ADD_TYPE", kind.into()));
            glue.shapes = adhesive(s);
            let plate = s.plate.as_ref().map(|p| {
                let mut r = Row::new(entity(&format!("stiffener_{}", s.name), used), "MASK");
                let m = &p.material;
                let kind = if m.conductivity > 0.0 {
                    "METAL_STIFFENER"
                } else if m.name == crate::stack::Material::polyimide().name {
                    "POLYIMIDE_STIFFENER"
                } else if m.name == crate::stack::Material::fr4().name {
                    "FR4_STIFFENER"
                } else {
                    "STIFFENER"
                };
                r.fields.push(("ADD_TYPE", kind.into()));
                r.shapes = s.area();
                r
            });
            let pair = [plate, Some(glue)].into_iter().flatten();
            match side {
                Side::Top => out.extend(pair),
                Side::Bottom => out.extend(pair.rev()),
            }
        }
    };
    plates(Side::Top, &mut out, &mut used);
    for (k, t) in table.layers.iter().enumerate() {
        let l = t.layer;
        let mut row = match (&l.kind, t.side) {
            (StackKind::Copper { .. }, _) => {
                let Some(mut r) = base.next_if(|r| r.kind == "SIGNAL") else {
                    continue;
                };
                debug_assert!(t.foil.is_none_or(|f| r.name == odb_copper(f, c)));
                if t.flexible {
                    r.fields.push(("ADD_TYPE", "SIGNAL_FLEX".into()));
                    r.fields.push(("FORM", "FLEX".into()));
                }
                r
            }
            // The mask, legend and paste rows are there already.
            (StackKind::SolderMask, Some(side)) => {
                let name = match side {
                    Side::Top => "top_mask",
                    Side::Bottom => "bottom_mask",
                };
                at[k] = out.iter().position(|r| r.name == name);
                continue;
            }
            (StackKind::Coverlay, Some(side)) => {
                let mut r = Row::new(entity(&t.name, &mut used), "SOLDER_MASK");
                r.fields.push(("ADD_TYPE", "COVERLAY".into()));
                r.shapes = whole.difference(&coverlay(flex, side));
                r
            }
            (StackKind::Dielectric { role }, _) => {
                let mut r = Row::new(entity(&t.name, &mut used), "DIELECTRIC");
                let kind = match role {
                    DielectricRole::Core => "CORE",
                    DielectricRole::Prepreg | DielectricRole::LowFlow => "PREPREG",
                    _ => "NONE",
                };
                r.fields.push(("DIELECTRIC_TYPE", kind.into()));
                r.fields
                    .push(("DIELECTRIC_NAME", l.material.name.replace('\n', " ")));
                let form = if t.flexible { "FLEX" } else { "RIGID" };
                r.fields.push(("FORM", form.into()));
                r
            }
            _ => continue,
        };
        if !l.is_copper() {
            row.attributes = vec![
                (".layer_dielectric", n(l.thickness)),
                (".dielectric_constant", l.material.dk.to_string()),
                (".loss_tangent", l.material.df.to_string()),
            ];
        }
        at[k] = Some(out.len());
        out.push(row);
    }
    plates(Side::Bottom, &mut out, &mut used);
    out.extend(base);
    for (k, t) in table.layers.iter().enumerate() {
        if t.layer.kind == StackKind::SolderMask && t.side == Some(Side::Bottom) {
            at[k] = out.iter().position(|r| r.name == "bottom_mask");
        }
    }
    let mut area = |name: &str, kind: &str, shapes: PolySet, out: &mut Vec<Row>| {
        if !shapes.is_empty() {
            let mut r = Row::new(entity(name, &mut used), "MASK");
            r.fields.push(("ADD_TYPE", kind.into()));
            r.shapes = shapes;
            out.push(r);
        }
    };
    area(
        "flex_area",
        "FLEX_AREA",
        flex.construction.flexible(),
        &mut out,
    );
    area(
        "rigid_area",
        "RIGID_AREA",
        flex.construction.rigid(),
        &mut out,
    );
    for (k, b) in board.flex.bends.iter().enumerate() {
        let name = format!("bend_{}", b.name);
        area(&name, "BEND_AREA", bend_strip(flex, k), &mut out);
    }
    // The component row is first, so a layer's unique ID is its row in the matrix.
    let id = |row: usize| row + 2;
    for (k, r) in out.iter_mut().enumerate() {
        r.fields.insert(0, ("ID", id(k).to_string()));
    }
    let mut z = String::from("UNITS=MM\n");
    let mut names = BTreeSet::new();
    for (k, a) in flex.construction.areas.iter().enumerate() {
        let name = entity(area_name(a), &mut names);
        let uid = out.len() + 100 + k;
        let _ = writeln!(z, "#\n# {}\n#\nZONE {name};UID={uid}", a.stackup.name);
        let own = |t: &&usize| at[**t].is_some();
        let ids: Vec<String> = table.areas[k]
            .iter()
            .filter(own)
            .filter_map(|t| Some(id(at[*t]?).to_string()))
            .collect();
        let _ = writeln!(z, "LYR {}", ids.join(" "));
        for v in board.flex.coverlays.iter().filter(|v| v.overlap > 0) {
            let film = table.areas[k].iter().find(|t| {
                let t = &table.layers[**t];
                t.layer.kind == StackKind::Coverlay && t.side == Some(v.side)
            });
            if let Some(row) = film.and_then(|t| at[*t]) {
                let _ = writeln!(z, "PRP enlarge_zone {} MM {}", to_mm(v.overlap), id(row));
            }
        }
        z.push_str(&surface(&a.outline));
    }
    *rows = out;
    z
}

/// One surface record with an island and its holes per polygon.
fn surface(set: &PolySet) -> String {
    let mut s = String::from("S P 0\n");
    for p in &set.polys {
        for (k, r) in p.rings().enumerate() {
            let island = k == 0;
            let mut r = r.clone();
            if island == (area2(&r) > 0) {
                r.reverse();
            }
            let kind = if island { 'I' } else { 'H' };
            let _ = writeln!(s, "OB {} {} {kind}", n(r[0].x), n(r[0].y));
            for q in r.iter().skip(1).chain(std::iter::once(&r[0])) {
                let _ = writeln!(s, "OS {} {}", n(q.x), n(q.y));
            }
            s.push_str("OE\n");
        }
    }
    s.push_str("SE\n");
    s
}
