//! Literal table cells painted by the shared native/browser product overlay.

use crate::plots::figure::{UiTableCellStyle, UiTableFontWeight, UiTableTextAlignment};
use crate::plots::Figure;
use egui::{pos2, vec2, Align2, FontId, Painter, Rect, Stroke};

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
    paint_styled_cell(painter, rect, text, UiTableCellStyle::default(), color);
}

fn paint_styled_cell(
    painter: &Painter,
    rect: Rect,
    text: &str,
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
        UiTableTextAlignment::Left => (rect.left() + 6.0, Align2::LEFT_CENTER),
        UiTableTextAlignment::Center => (rect.center().x, Align2::CENTER_CENTER),
        UiTableTextAlignment::Right => (rect.right() - 6.0, Align2::RIGHT_CENTER),
    };
    let position = pos2(x, rect.center().y);
    let font = FontId::proportional(12.0);
    let color = style.foreground.map_or(default_text_color, rgb);
    if style.font_weight != Some(UiTableFontWeight::Bold) {
        painter.text(position, anchor, text, font, color);
        return;
    }
    let offsets = crate::overlay::text_fill_offsets(true);
    let galley = painter.layout_no_wrap(text.to_owned(), font, color);
    let expansion = offsets
        .iter()
        .copied()
        .fold(egui::Vec2::ZERO, |extent, offset| extent.max(offset));
    let origin = anchor.anchor_size(position, galley.size() + expansion).min;
    for &offset in offsets {
        painter.galley(origin + offset, galley.clone(), color);
    }
}

fn rgb([r, g, b]: [f64; 3]) -> egui::Color32 {
    let byte = |component: f64| (component * 255.0).round() as u8;
    egui::Color32::from_rgb(byte(r), byte(g), byte(b))
}

#[cfg(test)]
#[test]
fn overlay_emits_a_real_fill_for_an_attached_cell_style() {
    use crate::plots::figure::{
        FigureKind, UiTablePresentation, UiTableStyleLayer, UiTableStyleTarget,
    };

    let mut figure = Figure::new_with_kind(FigureKind::Ui);
    let position = [20.0, 20.0, 200.0, 90.0];
    figure
        .insert_ui_table(
            UiTablePresentation::new(
                0,
                position,
                1,
                1,
                vec!["Amount".into()],
                vec![vec!["10".into()]],
            )
            .unwrap(),
        )
        .unwrap();
    let selected_color = [1.0, 0.0, 1.0];
    figure
        .replace_ui_table_styles(
            0,
            vec![UiTableStyleLayer {
                target: UiTableStyleTarget::Cell { row: 0, column: 0 },
                style: UiTableCellStyle {
                    background: Some(selected_color),
                    foreground: None,
                    alignment: None,
                    font_weight: Some(UiTableFontWeight::Bold),
                },
            }],
        )
        .unwrap();
    let context = egui::Context::default();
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
    let glyph_positions = |text: &str| {
        result
            .shapes
            .iter()
            .filter_map(|clip| match &clip.shape {
                egui::Shape::Text(shape) if shape.galley.job.text == text => Some(shape.pos),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(glyph_positions("Amount").len(), 1, "headers are unstyled");
    let bold = glyph_positions("10");
    let offsets = crate::overlay::text_fill_offsets(true);
    assert_eq!(bold.len(), offsets.len());
    for (&position, &offset) in bold.iter().zip(offsets) {
        assert!(((position - bold[0]) - offset).length() < 0.001);
    }
}
