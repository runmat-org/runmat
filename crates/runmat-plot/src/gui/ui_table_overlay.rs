//! Literal table cells painted by the shared native/browser product overlay.

use crate::plots::figure::{
    UiTableCellStyle, UiTableFontAngle, UiTableFontWeight, UiTableHorizontalClipping,
    UiTableTextAlignment,
};
use crate::plots::Figure;
use egui::{pos2, vec2, Align2, FontId, Painter, Rect, Stroke};
use std::{borrow::Cow, sync::Arc};
use unicode_segmentation::UnicodeSegmentation;

const CELL_HORIZONTAL_PAD: f32 = 6.0;

pub(super) fn paint(ui: &egui::Ui, available: Rect, figure: &Figure) {
    const ROW: f32 = 21.0;
    if available.width() <= 0.0 || available.height() <= 0.0 {
        return;
    }
    let visuals = ui.visuals();
    for table in figure.ui_tables() {
        let [left, bottom, width, height] = table.position().map(|value| value as f32);
        let full = Rect::from_min_size(
            pos2(
                available.left() + left,
                available.bottom() - bottom - height,
            ),
            vec2(width, height),
        );
        let bounds = full.intersect(available);
        if bounds.width() <= 0.0 || bounds.height() <= 0.0 {
            continue;
        }
        let painter = ui.painter().with_clip_rect(bounds);
        painter.rect_filled(full, 3.0, visuals.extreme_bg_color);
        let header = Rect::from_min_size(full.min, vec2(full.width(), ROW));
        painter.rect_filled(header, 3.0, visuals.faint_bg_color);
        let columns = table.columns();
        if !columns.is_empty() {
            let column_width = full.width() / columns.len() as f32;
            for (col, label) in columns.iter().enumerate() {
                let x = full.left() + col as f32 * column_width;
                let rect = Rect::from_min_size(pos2(x, full.top()), vec2(column_width, ROW));
                cell(&painter, rect, label, visuals.text_color());
                for (row, values) in table.rows().iter().enumerate() {
                    let y = full.top() + ROW * (row + 1) as f32;
                    if y + ROW > full.bottom() - ROW {
                        break;
                    }
                    let rect = Rect::from_min_size(pos2(x, y), vec2(column_width, ROW));
                    paint_styled_cell(
                        &painter,
                        rect,
                        &values[col],
                        table.cell_text_tail(row, col),
                        table.cell_style(row, col),
                        visuals.text_color(),
                    );
                }
            }
        }
        let separator_y = (full.bottom() - ROW).max(full.top());
        painter.line_segment(
            [
                pos2(full.left(), separator_y),
                pos2(full.right(), separator_y),
            ],
            Stroke::new(1.0, visuals.widgets.noninteractive.bg_stroke.color),
        );
        let available_rows = ((full.height() / ROW).floor().max(2.0) as usize) - 2;
        let shown = table.rows().len().min(available_rows);
        let footer = Rect::from_min_max(pos2(full.left(), separator_y), full.max);
        cell(
            &painter,
            footer,
            &format!(
                "Preview: up to {} of {} rows · {} of {} columns",
                shown,
                table.total_rows(),
                columns.len(),
                table.total_columns()
            ),
            visuals.text_color(),
        );
    }
}

fn cell(painter: &Painter, rect: Rect, text: &str, color: egui::Color32) {
    paint_styled_cell(
        painter,
        rect,
        text,
        None,
        UiTableCellStyle::default(),
        color,
    );
}

fn paint_styled_cell(
    painter: &Painter,
    rect: Rect,
    text: &str,
    tail: Option<&str>,
    style: UiTableCellStyle,
    default_text_color: egui::Color32,
) {
    let bounds = rect.intersect(painter.clip_rect());
    if bounds.width() <= 0.0 || bounds.height() <= 0.0 {
        return;
    }
    let painter = painter.with_clip_rect(bounds);
    if let Some(background) = style.background {
        painter.rect_filled(rect, 0.0, rgb(background));
    }
    let (x, anchor) = match style.alignment.unwrap_or(UiTableTextAlignment::Left) {
        UiTableTextAlignment::Left => (rect.left() + CELL_HORIZONTAL_PAD, Align2::LEFT_CENTER),
        UiTableTextAlignment::Center => (rect.center().x, Align2::CENTER_CENTER),
        UiTableTextAlignment::Right => (rect.right() - CELL_HORIZONTAL_PAD, Align2::RIGHT_CENTER),
    };
    let position = pos2(x, rect.center().y);
    let font = style.font_name.as_deref().map_or_else(
        || FontId::proportional(12.0),
        |name| {
            FontId::new(
                12.0,
                crate::overlay::resolve_font_family(painter.ctx(), name),
            )
        },
    );
    let color = style.foreground.map_or(default_text_color, rgb);
    let bold = style.font_weight == Some(UiTableFontWeight::Bold);
    let italic = style.font_angle == Some(UiTableFontAngle::Italic);
    if !bold && !italic && style.horizontal_clipping.is_none() {
        painter.text(position, anchor, text, font, color);
        return;
    }
    let offsets = crate::overlay::text_fill_offsets(bold);
    let layout = |text: String| {
        if italic {
            let mut job = egui::text::LayoutJob::simple(text, font.clone(), color, f32::INFINITY);
            job.sections[0].format.italics = true;
            painter.layout_job(job)
        } else {
            painter.layout_no_wrap(text, font.clone(), color)
        }
    };
    let expansion = offsets
        .iter()
        .copied()
        .fold(egui::Vec2::ZERO, |extent, offset| extent.max(offset));
    let galley = match style.horizontal_clipping {
        Some(side) => {
            let body = if side == UiTableHorizontalClipping::Left {
                tail.unwrap_or(text)
            } else {
                text
            };
            let fits = |galley: &egui::Galley| {
                text_bounds(galley, italic).width() + expansion.x
                    <= rect.width() - 2.0 * CELL_HORIZONTAL_PAD
            };
            let Some(galley) = clipped_galley(body, tail.is_some(), side, &layout, fits) else {
                return;
            };
            galley
        }
        None => layout(text.to_owned()),
    };
    let extent = text_bounds(&galley, italic);
    let origin = anchor.anchor_size(position, extent.size() + expansion).min - extent.min.to_vec2();
    for &offset in offsets {
        painter.galley(origin + offset, galley.clone(), color);
    }
}

/// Include actual italic overhang when both measuring and anchoring cells.
fn text_bounds(galley: &egui::Galley, italic: bool) -> Rect {
    if italic {
        galley.rect.union(galley.mesh_bounds)
    } else {
        galley.rect
    }
}

fn clipped_galley(
    text: &str,
    clipped_source_edge: bool,
    side: UiTableHorizontalClipping,
    layout: impl Fn(String) -> Arc<egui::Galley>,
    fits: impl Fn(&egui::Galley) -> bool,
) -> Option<Arc<egui::Galley>> {
    const ELLIPSIS: &str = "…";
    let entire = layout(text.to_owned());
    if !clipped_source_edge && fits(&entire) {
        return Some(entire);
    }
    let ellipsis = layout(ELLIPSIS.into());
    if !fits(&ellipsis) {
        return None;
    }
    let lines = text.split('\n');
    let final_line = lines.clone().count() - 1;
    let mut visible = String::new();
    for (index, line) in lines.enumerate() {
        if index > 0 {
            visible.push('\n');
        }
        let omitted = clipped_source_edge
            && match side {
                UiTableHorizontalClipping::Left => index == 0,
                UiTableHorizontalClipping::Right => index == final_line,
            };
        let fits_text = |value: &str| fits(&layout(value.to_owned()));
        let shown = if !omitted && (line.is_empty() || fits_text(line)) {
            Cow::Borrowed(line)
        } else {
            Cow::Owned(elided_line(line, side, fits_text))
        };
        visible.push_str(&shown);
    }
    Some(layout(visible))
}

fn elided_line(line: &str, side: UiTableHorizontalClipping, fits: impl Fn(&str) -> bool) -> String {
    let mut boundaries = line
        .grapheme_indices(true)
        .map(|(start, _)| start)
        .collect::<Vec<_>>();
    boundaries.push(line.len());
    let n = boundaries.len() - 1;
    // Remove at least one cluster. In a bounded source window this also
    // keeps a potentially incomplete end cluster on the omitted side.
    let candidate = |count| match side {
        UiTableHorizontalClipping::Left => format!("…{}", &line[boundaries[n - count]..]),
        UiTableHorizontalClipping::Right => format!("{}…", &line[..boundaries[count]]),
    };
    let mut low = 0;
    let mut high = n.saturating_sub(1);
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        if fits(&candidate(mid)) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    candidate(low)
}

fn rgb([r, g, b]: [f64; 3]) -> egui::Color32 {
    let byte = |component: f64| (component * 255.0).round() as u8;
    egui::Color32::from_rgb(byte(r), byte(g), byte(b))
}

#[cfg(test)]
#[test]
fn overlay_emits_a_real_fill_for_an_attached_cell_style() {
    use crate::plots::figure::{
        FigureKind, UiTablePresentation, UiTablePreviewText, UiTableStyleLayer, UiTableStyleTarget,
    };

    let mut figure = Figure::new_with_kind(FigureKind::Ui);
    let position = [20.0, 20.0, 115.0, 197.0];
    let oversized = format!("start-A {} tail-e\u{301}", "middle ".repeat(60));
    let installed: Arc<str> = "Fixture Mono".into();
    let unavailable: Arc<str> = "Not installed in this context".into();
    figure
        .insert_ui_table(
            UiTablePresentation::from_cell_previews(
                0,
                position,
                7,
                1,
                vec!["Amount".into()],
                [
                    "10",
                    "10",
                    &oversized,
                    &oversized,
                    "stays intact",
                    "iiiiii",
                    "iiiiii",
                ]
                .into_iter()
                .map(|text| vec![UiTablePreviewText::from_literal(text)])
                .collect(),
            )
            .unwrap(),
        )
        .unwrap();
    let selected_color = [1.0, 0.0, 1.0];
    figure
        .replace_ui_table_styles(
            0,
            vec![
                UiTableStyleLayer {
                    target: UiTableStyleTarget::Table,
                    style: UiTableCellStyle {
                        font_angle: Some(UiTableFontAngle::Italic),
                        horizontal_clipping: Some(UiTableHorizontalClipping::Left),
                        ..Default::default()
                    },
                },
                UiTableStyleLayer {
                    target: UiTableStyleTarget::Cell { row: 0, column: 0 },
                    style: UiTableCellStyle {
                        background: Some(selected_color),
                        font_weight: Some(UiTableFontWeight::Bold),
                        ..Default::default()
                    },
                },
                UiTableStyleLayer {
                    target: UiTableStyleTarget::Cell { row: 1, column: 0 },
                    style: UiTableCellStyle {
                        font_angle: Some(UiTableFontAngle::Normal),
                        ..Default::default()
                    },
                },
                UiTableStyleLayer {
                    target: UiTableStyleTarget::Row { row: 3 },
                    style: UiTableCellStyle {
                        horizontal_clipping: Some(UiTableHorizontalClipping::Right),
                        ..Default::default()
                    },
                },
                UiTableStyleLayer {
                    target: UiTableStyleTarget::Row { row: 5 },
                    style: UiTableCellStyle {
                        font_name: Some(installed.clone()),
                        ..Default::default()
                    },
                },
                UiTableStyleLayer {
                    target: UiTableStyleTarget::Row { row: 6 },
                    style: UiTableCellStyle {
                        font_name: Some(unavailable.clone()),
                        ..Default::default()
                    },
                },
            ],
        )
        .unwrap();
    let context = egui::Context::default();
    let mut fonts = egui::FontDefinitions::default();
    let mono = fonts.families[&egui::FontFamily::Monospace].clone();
    fonts
        .families
        .insert(egui::FontFamily::Name(installed.clone()), mono);
    context.set_fonts(fonts);
    let display_area = Rect::from_min_size(pos2(0.0, 0.0), vec2(500.0, 300.0));
    let result = context.run(
        egui::RawInput {
            screen_rect: Some(display_area),
            ..Default::default()
        },
        |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| paint(ui, display_area, &figure));
        },
    );
    assert!(result.shapes.iter().any(|clip| {
        matches!(&clip.shape, egui::Shape::Rect(rect) if rect.fill == rgb(selected_color))
    }));
    let glyphs = |text: &str| {
        result
            .shapes
            .iter()
            .filter_map(|clip| match &clip.shape {
                egui::Shape::Text(shape) if shape.galley.job.text == text => Some(shape),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    let headers = glyphs("Amount");
    assert_eq!(headers.len(), 1, "headers are unstyled");
    assert!(!headers[0].galley.job.sections[0].format.italics);
    let (bold, upright): (Vec<_>, Vec<_>) = glyphs("10")
        .into_iter()
        .partition(|shape| shape.galley.job.sections[0].format.italics);
    let offsets = crate::overlay::text_fill_offsets(true);
    assert_eq!(bold.len(), offsets.len());
    assert_eq!(upright.len(), 1);
    for (shape, &offset) in bold.iter().zip(offsets) {
        assert!(((shape.pos - bold[0].pos) - offset).length() < 0.001);
    }
    // Italic shifts the upper left vertex of each emitted glyph quad.
    let shear = |shape: &egui::epaint::TextShape| {
        let row = &shape.galley.rows[0].visuals;
        let glyphs = &row.mesh.vertices[row.glyph_vertex_range.clone()];
        glyphs[0].pos.x - glyphs[2].pos.x
    };
    assert!(shear(bold[0]) > 0.0);
    assert_eq!(shear(upright[0]), 0.0);
    let display_text = result
        .shapes
        .iter()
        .filter_map(|clip| match &clip.shape {
            egui::Shape::Text(shape) => Some(shape.galley.job.text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert!(display_text
        .iter()
        .any(|text| text.starts_with('…') && text.ends_with("tail-e\u{301}")));
    assert!(display_text
        .iter()
        .any(|text| text.starts_with("start-A") && text.ends_with('…')));
    assert!(display_text.contains(&"stays intact"));
    assert!(figure.ui_tables()[0].rows()[2][0].starts_with("start-A"));
    assert!(figure.ui_tables()[0]
        .cell_text_tail(2, 0)
        .unwrap()
        .ends_with("tail-e\u{301}"));
    let probes = glyphs("iiiiii");
    assert_eq!(probes.len(), 2);
    let named = egui::FontFamily::Name(installed.clone());
    let painted_name = |shape: &egui::epaint::TextShape| {
        shape.galley.job.sections[0].format.font_id.family.clone()
    };
    let named_shape = probes
        .iter()
        .find(|probe| painted_name(probe) == named)
        .unwrap();
    let fallback_shape = probes
        .iter()
        .find(|probe| painted_name(probe) == egui::FontFamily::Proportional)
        .unwrap();
    assert_ne!(named_shape.galley.size().x, fallback_shape.galley.size().x);
    assert_eq!(
        figure.ui_tables()[0].cell_style(6, 0).font_name,
        Some(unavailable)
    );
}
