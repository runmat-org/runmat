//! Literal table cells painted by the shared native/browser product overlay.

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
                    cell(&painter, rect, &values[col], visuals.text_color());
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
    let bounds = rect.intersect(painter.clip_rect());
    if bounds.width() <= 0.0 || bounds.height() <= 0.0 {
        return;
    }
    painter.with_clip_rect(bounds).text(
        pos2(rect.left() + 6.0, rect.center().y),
        Align2::LEFT_CENTER,
        text,
        FontId::proportional(12.0),
        color,
    );
}
