//! Stacked layout of LaTeX fractions and roots ([`MathLayout`]).
//!
//! Each run of text is laid out by the shared markup painter; fractions
//! stack their numerator over the denominator with a bar on the math axis,
//! and roots draw a radical sign with a bar over the radicand. The parts
//! compose into one [`Galley`], so every host that paints or measures a
//! markup galley (uilabel, plot text) gets the stacked form unchanged.

use super::{jobs, run_format, MarkupBase, SCRIPT_SCALE};
use crate::plots::text_markup::{MarkupRun, MarkupStyle, MarkupText, MathLayout, MathNode};
use egui::epaint::tessellator::Path;
use egui::epaint::text::{Galley, LayoutJob, Row, RowVisuals};
use egui::epaint::{Mesh, PathStroke};
use egui::{Align, Color32, Pos2, Rect, Stroke, Vec2};
use std::sync::Arc;

/// Size of fraction parts relative to the enclosing text (inline style).
const FRACTION_SCALE: f32 = 0.85;
/// Size of a root's index relative to the enclosing text.
const INDEX_SCALE: f32 = 0.6;
/// Smallest part size relative to the text object's font size.
const MIN_SCALE: f32 = 0.45;
/// Height of the math axis (fraction bars) above the baseline, in ems.
const AXIS_HEIGHT: f32 = 0.27;

#[derive(Default)]
struct MathBox {
    width: f32,
    /// Extent above and below the math axis.
    above: f32,
    below: f32,
    /// Galleys by their top-left corner, relative to (left edge, axis).
    galleys: Vec<(Vec2, Arc<Galley>)>,
    strokes: Vec<(Vec<Pos2>, f32, Color32)>,
}

impl MathBox {
    fn place(&mut self, part: MathBox, offset: Vec2) {
        self.above = self.above.max(part.above - offset.y);
        self.below = self.below.max(part.below + offset.y);
        self.width = self.width.max(part.width + offset.x);
        self.galleys.extend(
            part.galleys
                .into_iter()
                .map(|(at, galley)| (at + offset, galley)),
        );
        self.strokes
            .extend(part.strokes.into_iter().map(|(points, width, color)| {
                (
                    points.into_iter().map(|p| p + offset).collect(),
                    width,
                    color,
                )
            }));
    }

    fn append(&mut self, part: MathBox) {
        let offset = Vec2::new(self.width, 0.0);
        self.place(part, offset);
    }
}

/// The size the base font paints at under `style`'s script level.
fn styled_size(style: &MarkupStyle, base: &MarkupBase) -> f32 {
    base.size * SCRIPT_SCALE.powi(i32::from(style.script.unsigned_abs()))
}

fn scaled(base: &MarkupBase, scale: f32, floor: f32) -> MarkupBase {
    let mut scaled = base.clone();
    scaled.size = (base.size * scale).max(floor);
    scaled
}

/// A part set at script `level` inside text at `context` level is raised
/// (superscript) or lowered (subscript).
fn script_shift(level: i8, context: i8, base: &MarkupBase) -> f32 {
    match (level - context).signum() {
        1 => -0.4 * base.size,
        -1 => 0.25 * base.size,
        _ => 0.0,
    }
}

fn text_box(ctx: &egui::Context, runs: Vec<MarkupRun>, base: &MarkupBase, context: i8) -> MathBox {
    let level = runs
        .iter()
        .map(|run| run.style.script)
        .fold(None, |acc: Option<i8>, s| {
            Some(acc.map_or(s, |acc| if acc.abs() <= s.abs() { acc } else { s }))
        });
    let shift = level.map_or(0.0, |level| script_shift(level, context, base));
    let markup = MarkupText { runs, math: None };
    let (job, _) = jobs(ctx, &markup, base, Align::Min, f32::INFINITY);
    let galley = ctx.fonts(|fonts| fonts.layout_job(job));
    // The main text's baseline: the tallest font's glyphs.
    let baseline = galley
        .rows
        .first()
        .and_then(|row| {
            row.glyphs
                .iter()
                .max_by(|a, b| a.font_height.total_cmp(&b.font_height))
                .map(|glyph| glyph.pos.y)
        })
        .unwrap_or(galley.size().y * 0.8);
    let size = level.map_or(base.size, |level| {
        base.size * SCRIPT_SCALE.powi(i32::from(level.unsigned_abs()))
    });
    let axis = baseline - AXIS_HEIGHT * size + shift;
    MathBox {
        width: galley.size().x,
        above: 0.0,
        below: 0.0,
        galleys: vec![(Vec2::new(0.0, -axis), galley)],
        strokes: Vec::new(),
    }
    .normalized()
}

impl MathBox {
    /// Recompute the extents from the parts.
    fn normalized(mut self) -> Self {
        let mut above: f32 = 0.0;
        let mut below: f32 = 0.0;
        for (at, galley) in &self.galleys {
            above = above.max(-at.y);
            below = below.max(at.y + galley.size().y);
        }
        for (points, width, _) in &self.strokes {
            for point in points {
                above = above.max(-point.y + width / 2.0);
                below = below.max(point.y + width / 2.0);
            }
        }
        self.above = above;
        self.below = below;
        self
    }
}

fn row_box(ctx: &egui::Context, nodes: &[MathNode], base: &MarkupBase, context: i8) -> MathBox {
    let mut row = MathBox::default();
    let mut pending: Vec<MarkupRun> = Vec::new();
    for node in nodes {
        if let MathNode::Run(run) = node {
            pending.push(run.clone());
            continue;
        }
        if !pending.is_empty() {
            row.append(text_box(ctx, std::mem::take(&mut pending), base, context));
        }
        row.append(node_box(ctx, node, base, context));
    }
    if !pending.is_empty() {
        row.append(text_box(ctx, pending, base, context));
    }
    if row.galleys.is_empty() && row.strokes.is_empty() {
        // An empty part keeps the height of the text around it.
        let size = base.size;
        row.above = size * 0.5;
        row.below = size * 0.2;
        row.width = size * 0.3;
    }
    row
}

fn node_box(ctx: &egui::Context, node: &MathNode, base: &MarkupBase, context: i8) -> MathBox {
    let floor = base.size * MIN_SCALE;
    match node {
        MathNode::Run(run) => text_box(ctx, vec![run.clone()], base, context),
        MathNode::Fraction {
            numerator,
            denominator,
            style,
        } => {
            let size = styled_size(style, base);
            let color = run_format(ctx, style, base).0.color;
            let part_base = scaled(base, FRACTION_SCALE, floor);
            let top = row_box(ctx, numerator, &part_base, style.script);
            let bottom = row_box(ctx, denominator, &part_base, style.script);
            let thickness = (size * 0.06).max(1.0);
            let gap = size * 0.12;
            let pad = size * 0.12;
            let width = top.width.max(bottom.width) + 2.0 * pad;
            let shift = script_shift(style.script, context, base);
            let mut out = MathBox::default();
            let top_y = shift - thickness / 2.0 - gap - top.below;
            let bottom_y = shift + thickness / 2.0 + gap + bottom.above;
            let top_x = (width - top.width) / 2.0;
            let bottom_x = (width - bottom.width) / 2.0;
            out.place(top, Vec2::new(top_x, top_y));
            out.place(bottom, Vec2::new(bottom_x, bottom_y));
            out.strokes.push((
                vec![
                    Pos2::new(pad * 0.5, shift),
                    Pos2::new(width - pad * 0.5, shift),
                ],
                thickness,
                color,
            ));
            out.width = width;
            let width = out.width;
            let mut out = out.normalized();
            out.width = width;
            out
        }
        MathNode::Root {
            index,
            radicand,
            style,
        } => {
            let size = styled_size(style, base);
            let color = run_format(ctx, style, base).0.color;
            let inner = row_box(ctx, radicand, base, style.script);
            let thickness = (size * 0.06).max(1.0);
            let gap = size * 0.1;
            let shift = script_shift(style.script, context, base);
            let sign = size * 0.55;
            let top = shift - inner.above - gap - thickness / 2.0;
            let bottom = shift + inner.below;
            let height = bottom - top;
            let index_box = (!index.is_empty())
                .then(|| row_box(ctx, index, &scaled(base, INDEX_SCALE, floor), style.script));
            let lead = index_box
                .as_ref()
                .map_or(0.0, |index| (index.width - sign * 0.45).max(0.0));
            let notch = Pos2::new(lead + sign * 0.3, bottom - height * 0.42);
            let mut out = MathBox::default();
            if let Some(index_box) = index_box {
                let index_bottom = notch.y - thickness;
                let y = index_bottom - index_box.below;
                out.place(index_box, Vec2::new(0.0, y));
            }
            let radicand_x = lead + sign + size * 0.08;
            let inner_width = inner.width;
            out.place(inner, Vec2::new(radicand_x, shift));
            let right = radicand_x + inner_width + size * 0.08;
            out.strokes.push((
                vec![
                    Pos2::new(lead, notch.y + height * 0.06),
                    notch,
                    Pos2::new(lead + sign * 0.6, bottom),
                    Pos2::new(lead + sign, top),
                    Pos2::new(right, top),
                ],
                thickness,
                color,
            ));
            let mut out = out.normalized();
            out.width = right + size * 0.05;
            out
        }
    }
}

/// Lay out `math` as one galley, lines aligned by `halign`. The galley
/// follows egui's convention: its `rect` starts at x = 0 (left), is centered
/// on x = 0 (center), or ends at x = 0 (right).
pub(super) fn galley(
    ctx: &egui::Context,
    math: &MathLayout,
    base: &MarkupBase,
    halign: Align,
) -> Arc<Galley> {
    let lines: Vec<MathBox> = math
        .lines
        .iter()
        .map(|line| row_box(ctx, line, base, 0))
        .collect();
    let width = lines.iter().map(|line| line.width).fold(0.0, f32::max);
    let leading = base.size * 0.2;
    let shift_x = match halign {
        Align::Min => 0.0,
        Align::Center => -width / 2.0,
        Align::Max => -width,
    };
    let pixels_per_point = ctx.pixels_per_point();
    let snap = |value: f32| (value * pixels_per_point).round() / pixels_per_point;

    let mut text = String::new();
    let mut sections = Vec::new();
    let mut rows = Vec::new();
    let mut strokes = Mesh::default();
    let mut y = 0.0;
    for (index, line) in lines.iter().enumerate() {
        if index > 0 {
            y += leading;
        }
        let line_x = shift_x
            + match halign {
                Align::Min => 0.0,
                Align::Center => (width - line.width) / 2.0,
                Align::Max => width - line.width,
            };
        let origin = Vec2::new(line_x, y + line.above);
        for (at, part) in &line.galleys {
            let offset = Vec2::new(snap(origin.x + at.x), snap(origin.y + at.y));
            let section_offset = sections.len() as u32;
            let byte_offset = text.len();
            text.push_str(&part.job.text);
            sections.extend(part.job.sections.iter().map(|section| {
                let mut section = section.clone();
                section.byte_range =
                    section.byte_range.start + byte_offset..section.byte_range.end + byte_offset;
                section
            }));
            for row in &part.rows {
                let mut row = row.clone();
                row.section_index_at_start += section_offset;
                for glyph in &mut row.glyphs {
                    glyph.pos += offset;
                    glyph.section_index += section_offset;
                }
                row.rect = row.rect.translate(offset);
                row.visuals.mesh.translate(offset);
                row.visuals.mesh_bounds = row.visuals.mesh_bounds.translate(offset);
                // Rows join into one galley: no row ends a paragraph.
                row.ends_with_newline = false;
                rows.push(row);
            }
        }
        for (points, stroke_width, color) in &line.strokes {
            let mut path = Path::default();
            let points: Vec<Pos2> = points.iter().map(|point| *point + origin).collect();
            path.add_open_points(&points);
            path.stroke_open(
                1.0 / pixels_per_point,
                &PathStroke::from(Stroke::new(*stroke_width, *color)),
                &mut strokes,
            );
        }
        y += line.above + line.below;
    }
    if !strokes.is_empty() {
        let mesh_bounds = strokes.calc_bounds();
        rows.push(Row {
            section_index_at_start: sections.len().saturating_sub(1) as u32,
            glyphs: Vec::new(),
            rect: mesh_bounds,
            visuals: RowVisuals {
                glyph_index_start: strokes.indices.len(),
                glyph_vertex_range: 0..0,
                mesh_bounds,
                mesh: strokes,
            },
            ends_with_newline: false,
        });
    }
    let rect = Rect::from_min_size(Pos2::new(shift_x, 0.0), Vec2::new(width, y));
    let mesh_bounds = rows.iter().fold(Rect::NOTHING, |bounds, row| {
        bounds.union(row.visuals.mesh_bounds)
    });
    let num_vertices = rows.iter().map(|row| row.visuals.mesh.vertices.len()).sum();
    let num_indices = rows.iter().map(|row| row.visuals.mesh.indices.len()).sum();
    let job = LayoutJob {
        text,
        sections,
        halign,
        ..LayoutJob::default()
    };
    Arc::new(Galley {
        job: Arc::new(job),
        rows,
        elided: false,
        rect,
        mesh_bounds,
        num_vertices,
        num_indices,
        pixels_per_point,
    })
}
