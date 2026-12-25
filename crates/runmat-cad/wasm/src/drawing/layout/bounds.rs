//! What a sheet draws past its border: a view too large for its place (an exploded state spreads
//! further than the assembled one), or a table, note or callout placed by hand near an edge. A
//! printed or exported sheet cuts it off or runs it over the zones, so the layout says which item
//! it is, how far it reaches and at which side.

use super::solver::{text_box, BoxR};
use super::{Ctx, Prim, Shape, Xy};
use std::collections::BTreeMap;

/// How far (mm) an item may reach past the border unsaid: a line's own thickness.
const TOLERANCE: f64 = 0.5;

/// The box a drawn mark covers.
fn box_of(p: &Prim) -> Option<BoxR> {
    let around = |points: &mut dyn Iterator<Item = Xy>| {
        points
            .map(|p| BoxR::around(p, 0.0, 0.0))
            .reduce(|a, b| a.union(&b))
    };
    let pairs = |f: &[f64]| -> Vec<Xy> { f.chunks_exact(2).map(|c| [c[0], c[1]]).collect() };
    match &p.shape {
        Shape::Text { .. } => text_box(p),
        Shape::Rect { x, y, w, h } => Some(BoxR::new(*x, *y, x + w, y + h)),
        Shape::Circle { x, y, r } => Some(BoxR::around([*x, *y], 2.0 * r, 2.0 * r)),
        Shape::Polyline { points, .. } => around(&mut pairs(points).into_iter()),
        Shape::Polygon { rings } => around(&mut rings.iter().flat_map(|r| pairs(r))),
    }
}

/// Reports each view, table and annotation that reaches past the drawing's border.
pub fn check(ctx: &mut Ctx<'_>) {
    let mut items: BTreeMap<String, BoxR> = BTreeMap::new();
    for p in &ctx.out.primitives {
        let named = ["view:", "table:", "annotation:"]
            .iter()
            .any(|kind| p.id.starts_with(kind));
        if !named {
            continue;
        }
        if let Some(b) = box_of(p) {
            items
                .entry(p.id.clone())
                .and_modify(|x| *x = x.union(&b))
                .or_insert(b);
        }
    }
    let f = ctx.frame;
    for (id, b) in items {
        let (kind, name) = id.split_once(':').unwrap_or(("", &id));
        // An item the layout found no room for is already reported.
        if ctx.out.findings.iter().any(|x| {
            (x.item == name || x.item == id)
                && matches!(x.code, "view_no_room" | "table_no_room" | "note_no_room")
        }) {
            continue;
        }
        let Some((over, side)) = [
            (f.x0 - b.x0, "left"),
            (b.x1 - f.x1, "right"),
            (f.y0 - b.y0, "bottom"),
            (b.y1 - f.y1, "top"),
        ]
        .into_iter()
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .filter(|(over, _)| *over > TOLERANCE) else {
            continue;
        };
        let what = match kind {
            "view" => format!("The {} view", name.replace('_', " ")),
            "table" => format!("The {} table", name.replace('_', " ")),
            _ => format!("Annotation {name}"),
        };
        let remedy = match kind {
            "view" => "move it inside, give it a smaller scale, or use a larger sheet",
            // The position once meant "not placed", so older files carry it.
            "table" if ctx.table_at(name) == Some([0.0, 0.0]) => {
                "delete the table's `at`, which is [0, 0], to put it in its standard place, or \
                 move it inside"
            }
            _ => "move it inside",
        };
        let name = name.to_owned();
        ctx.finding(
            "off_sheet",
            &name,
            format!("{what} reaches {over:.0} mm past the sheet's border at the {side}; {remedy}"),
        );
    }
}
