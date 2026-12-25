//! Basic dimensions: a dimension marked `basic = true` draws its value in a box (ASME Y14.5,
//! ISO 1101's theoretically exact dimension), whichever way its figure was laid out.

use super::marks::{line, mark};
use super::solver::text_box;
use super::{Ctx, Shape};

/// The gap between a basic dimension's figure and its box, in mm on the sheet.
const PAD: f64 = 0.8;

/// Boxes the figure of every basic dimension on the sheet.
pub fn draw(ctx: &mut Ctx<'_>) {
    let basic: Vec<String> = ctx.doc()["annotations"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|a| a["kind"]["annotation"] == "dimension" && a["kind"]["basic"] == true)
        .filter_map(|a| a["id"].as_str().map(|id| format!("annotation:{id}")))
        .collect();
    if basic.is_empty() {
        return;
    }
    let boxes: Vec<_> = ctx
        .out
        .primitives
        .iter()
        .filter(|p| p.style == "dimtext" && basic.contains(&p.id))
        .filter(|p| matches!(&p.shape, Shape::Text { text, .. } if !text.trim().is_empty()))
        .filter_map(|p| Some((p.id.clone(), text_box(p)?)))
        .collect();
    for (id, b) in boxes {
        let (x0, y0, x1, y1) = (b.x0 - PAD, b.y0 - PAD, b.x1 + PAD, b.y1 + PAD);
        ctx.push(vec![mark(
            &id,
            "dimink",
            line(vec![x0, y0, x1, y0, x1, y1, x0, y1, x0, y0]),
        )]);
    }
}
