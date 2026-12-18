//! Literal table cells painted by the shared native/browser product overlay.

use super::ui_table_icon_textures::TableIconTextures;
use crate::plots::app_geometry::ContextTableLayout;
use crate::plots::app_grid::GridMeasure;
use crate::plots::figure::{
    UiTableCellStyle, UiTableFontAngle, UiTableFontWeight, UiTableHorizontalClipping, UiTableIcon,
    UiTableIconAlignment, UiTablePresentation, UiTableTextAlignment,
};
use crate::plots::text_markup::TextInterpreter;
use crate::plots::Figure;
use egui::{pos2, vec2, Align2, FontId, Painter, Rect, Stroke};
use std::{borrow::Cow, sync::Arc};
use unicode_segmentation::UnicodeSegmentation;

const CELL_HORIZONTAL_PAD: f32 = 6.0;
const CELL_ICON_SIZE: f32 = 13.0;
const CELL_ICON_GAP: f32 = 3.0;

pub(super) fn paint(
    ui: &egui::Ui,
    available: Rect,
    figure: &Figure,
    textures: &TableIconTextures,
    mut record_hit_region: impl FnMut(u32, Rect, Rect, ContextTableLayout),
) {
    if available.width() <= 0.0 || available.height() <= 0.0 {
        return;
    }
    for table in figure
        .ui_tables()
        .iter()
        .filter(|table| table.grid_placement().is_none())
    {
        let [left, bottom, width, height] = table.position().map(|value| value as f32);
        let full = Rect::from_min_size(
            pos2(
                available.left() + left,
                available.bottom() - bottom - height,
            ),
            vec2(width, height),
        );
        paint_one(ui, table, full, available, textures, &mut record_hit_region);
    }
}

pub(super) fn paint_one(
    ui: &egui::Ui,
    table: &UiTablePresentation,
    full: Rect,
    clip: Rect,
    textures: &TableIconTextures,
    record_hit_region: impl FnOnce(u32, Rect, Rect, ContextTableLayout),
) {
    let visuals = ui.visuals();
    let full_points = super::hit_rect(full);
    if !full_points.into_iter().all(f32::is_finite) {
        return;
    }
    let bounds = full.intersect(clip).intersect(ui.clip_rect());
    if bounds.width() <= 0.0 || bounds.height() <= 0.0 {
        return;
    }
    let columns = table.columns();
    let layout = scrolled_layout(ui, table, full_points, bounds);
    record_hit_region(table.id(), bounds, clip, layout);
    let painter = ui.painter().with_clip_rect(bounds);
    painter.rect_filled(full, 3.0, visuals.extreme_bg_color);
    let header = paint_rect(layout.header_rect());
    painter.rect_filled(header, 3.0, visuals.faint_bg_color);
    let shown = layout.shown_rows();
    let first = layout.first_row();
    for (col, label) in columns.iter().enumerate() {
        let rect = paint_rect(layout.cell_rect(0, col));
        cell(&painter, rect, label, visuals.text_color());
        for (band, values) in table.rows().iter().skip(first).take(shown).enumerate() {
            let row = first + band;
            let rect = paint_rect(layout.cell_rect(band + 1, col));
            let style = table.cell_style(row, col);
            let raster = match &style.icon {
                Some(UiTableIcon::Raster(image)) => textures.texture(ui.ctx(), image),
                _ => None,
            };
            paint_styled_cell(
                &painter,
                rect,
                &values[col],
                table.cell_text_tail(row, col),
                style,
                visuals.text_color(),
                raster,
            );
        }
    }
    let separator_y = layout.footer_top();
    painter.line_segment(
        [
            pos2(full.left(), separator_y),
            pos2(full.right(), separator_y),
        ],
        Stroke::new(1.0_f32, visuals.widgets.noninteractive.bg_stroke.color),
    );
    if layout.scrolls() {
        paint_scroll_bar(&painter, &layout, visuals);
    }
    let footer = Rect::from_min_max(pos2(full.left(), separator_y), full.max);
    cell(
        &painter,
        footer,
        &footer_text(table, first, shown),
        visuals.text_color(),
    );
}

/// The painted window of data rows. The wheel over the table moves the first
/// row; the position lives in egui memory for this table, like a list box's
/// scroll, and is clamped to the current data and height on every frame.
fn scrolled_layout(
    ui: &egui::Ui,
    table: &UiTablePresentation,
    full: [f32; 4],
    bounds: Rect,
) -> ContextTableLayout {
    let rows = table.rows().len();
    let columns = table.columns().len();
    let id = ui.id().with(("ui-table-first-row", table.id()));
    let stored = ui
        .memory(|memory| memory.data.get_temp::<usize>(id))
        .unwrap_or(0);
    let layout = ContextTableLayout::scrolled_preview(full, rows, columns, stored);
    let mut first = layout.first_row();
    if layout.scrolls() && ui.rect_contains_pointer(bounds) {
        let delta = ui.input(|input| input.raw_scroll_delta.y);
        if delta.abs() >= 1.0 {
            let step = (delta.abs() / ROW_SCROLL_POINTS).ceil().max(1.0) as usize;
            first = if delta > 0.0 {
                first.saturating_sub(step)
            } else {
                (first + step).min(layout.last_first_row())
            };
        }
    }
    if first != stored {
        ui.memory_mut(|memory| memory.data.insert_temp(id, first));
    }
    if first == layout.first_row() {
        layout
    } else {
        ContextTableLayout::scrolled_preview(full, rows, columns, first)
    }
}

/// Points of wheel travel per scrolled row (one table row height).
const ROW_SCROLL_POINTS: f32 = 21.0;

fn paint_scroll_bar(painter: &Painter, layout: &ContextTableLayout, visuals: &egui::Visuals) {
    let body_top = layout.header_rect()[3];
    let body_bottom = layout.footer_top();
    let right = layout.header_rect()[2];
    let track = body_bottom - body_top;
    if track <= 8.0 || layout.data_rows() == 0 {
        return;
    }
    let rows = layout.data_rows() as f32;
    let thumb = (track * layout.shown_rows() as f32 / rows)
        .max(12.0)
        .min(track);
    let span = layout.last_first_row().max(1) as f32;
    let top = body_top + (track - thumb) * (layout.first_row() as f32 / span).min(1.0);
    let rect = Rect::from_min_max(
        pos2(right - 6.0, top + 1.0),
        pos2(right - 2.0, top + thumb - 1.0),
    );
    // Half-strength text color: the thumb reads against both theme backgrounds
    // (the widget fill sat within a few levels of the dark background).
    painter.rect_filled(rect, 2.0, visuals.text_color().gamma_multiply(0.5));
}

/// Measure the same bounded cell presentation and table bands used in paint.
pub(in crate::overlay) fn measure(
    painter: &Painter,
    table: &UiTablePresentation,
    query: GridMeasure,
) -> Option<f64> {
    match query {
        GridMeasure::HeightAtWidth(_) => Some(f64::from(ContextTableLayout::preview_height(
            table.rows().len().min(UiTablePresentation::MAX_ROWS),
        ))),
        GridMeasure::NaturalWidth => {
            let color = egui::Color32::WHITE;
            let width = |text: &str, style: UiTableCellStyle| {
                let italic = style.font_angle == Some(UiTableFontAngle::Italic);
                let bold = style.font_weight == Some(UiTableFontWeight::Bold);
                let expansion = crate::overlay::text_fill_offsets(bold)
                    .iter()
                    .map(|offset| offset.x)
                    .fold(0.0, f32::max);
                let galley = layout_cell_text(
                    painter,
                    text.to_owned(),
                    cell_font(painter, &style),
                    color,
                    italic,
                );
                let icon_extent = match (&style.icon, style.icon_alignment) {
                    (None | Some(UiTableIcon::Hidden), _) => 0.0,
                    (_, Some(UiTableIconAlignment::Center)) => CELL_ICON_SIZE,
                    _ => CELL_ICON_SIZE + CELL_ICON_GAP,
                };
                text_bounds(&galley, italic).width()
                    + expansion
                    + icon_extent
                    + CELL_HORIZONTAL_PAD * 2.0
            };
            let mut widest_cell: f32 = 0.0;
            for (col, label) in table.columns().iter().enumerate() {
                widest_cell = widest_cell.max(width(label, UiTableCellStyle::default()));
                for (row, values) in table.rows().iter().enumerate() {
                    widest_cell = widest_cell.max(width(&values[col], table.cell_style(row, col)));
                }
            }
            let footer = footer_text(table, 0, table.rows().len());
            Some(f64::from(
                (widest_cell * table.columns().len() as f32)
                    .max(width(&footer, UiTableCellStyle::default())),
            ))
        }
    }
}

fn footer_text(table: &UiTablePresentation, first: usize, shown: usize) -> String {
    let rows = if shown == 0 {
        format!("0 of {} rows", table.total_rows())
    } else {
        format!(
            "Rows {}–{} of {}",
            first + 1,
            first + shown,
            table.total_rows()
        )
    };
    format!(
        "{rows} · {} of {} columns",
        table.columns().len(),
        table.total_columns()
    )
}

fn cell_font(painter: &Painter, style: &UiTableCellStyle) -> FontId {
    style.font_name.as_deref().map_or_else(
        || FontId::proportional(12.0),
        |name| {
            FontId::new(
                12.0,
                crate::overlay::resolve_font_family(painter.ctx(), name),
            )
        },
    )
}

fn layout_cell_text(
    painter: &Painter,
    text: String,
    font: FontId,
    color: egui::Color32,
    italic: bool,
) -> Arc<egui::Galley> {
    if italic {
        let mut job = egui::text::LayoutJob::simple(text, font, color, f32::INFINITY);
        job.sections[0].format.italics = true;
        painter.layout_job(job)
    } else {
        painter.layout_no_wrap(text, font, color)
    }
}

fn paint_rect([left, top, right, bottom]: [f32; 4]) -> Rect {
    Rect::from_min_max(pos2(left, top), pos2(right, bottom))
}

fn cell(painter: &Painter, rect: Rect, text: &str, color: egui::Color32) {
    paint_styled_cell(
        painter,
        rect,
        text,
        None,
        UiTableCellStyle::default(),
        color,
        None,
    );
}

fn paint_styled_cell(
    painter: &Painter,
    rect: Rect,
    text: &str,
    tail: Option<&str>,
    style: UiTableCellStyle,
    default_text_color: egui::Color32,
    raster: Option<egui::TextureId>,
) {
    let bounds = rect.intersect(painter.clip_rect());
    if bounds.width() <= 0.0 || bounds.height() <= 0.0 {
        return;
    }
    let painter = painter.with_clip_rect(bounds);
    if let Some(background) = style.background {
        painter.rect_filled(rect, 0.0, rgb(background));
    }
    let inner = rect.shrink2(vec2(CELL_HORIZONTAL_PAD, 0.0));
    let icon_size = CELL_ICON_SIZE.min(inner.width()).min(inner.height());
    let icon = style.icon.as_ref().filter(|kind| {
        icon_size > 0.0
            && !matches!(kind, UiTableIcon::Hidden)
            && (!matches!(kind, UiTableIcon::Raster(_)) || raster.is_some())
    });
    let icon_alignment = style.icon_alignment.unwrap_or(UiTableIconAlignment::Left);
    let mut body = inner;
    let has_side_icon = icon.is_some() && icon_alignment != UiTableIconAlignment::Center;
    if has_side_icon {
        let slot = (icon_size + CELL_ICON_GAP).min(inner.width());
        match icon_alignment {
            UiTableIconAlignment::Left | UiTableIconAlignment::LeftMargin => body.min.x += slot,
            UiTableIconAlignment::Right | UiTableIconAlignment::RightMargin => body.max.x -= slot,
            UiTableIconAlignment::Center => unreachable!("a center icon has no reservation"),
        }
    }
    let (x, anchor) = match style.alignment.unwrap_or(UiTableTextAlignment::Left) {
        UiTableTextAlignment::Left => (body.left(), Align2::LEFT_CENTER),
        UiTableTextAlignment::Center => (inner.center().x, Align2::CENTER_CENTER),
        UiTableTextAlignment::Right => (body.right(), Align2::RIGHT_CENTER),
    };
    let position = pos2(x, rect.center().y);
    let font = cell_font(&painter, &style);
    // A cell filled without a FontColor keeps the theme text only where
    // that text reads against the fill.
    let color = match (style.foreground, style.background) {
        (Some(foreground), _) => rgb(foreground),
        (None, Some(background)) => {
            let [r, g, b] = crate::overlay::readable_text_on(
                srgb_bytes(background),
                [
                    default_text_color.r(),
                    default_text_color.g(),
                    default_text_color.b(),
                ],
            );
            egui::Color32::from_rgb(r, g, b)
        }
        (None, None) => default_text_color,
    };
    let bold = style.font_weight == Some(UiTableFontWeight::Bold);
    let italic = style.font_angle == Some(UiTableFontAngle::Italic);
    // Style Interpreter: tex, latex and html cells use the markup layout
    // that uilabel uses, with the cell font as the base.
    let markup = style
        .interpreter
        .filter(|interpreter| *interpreter != TextInterpreter::None)
        .map(|interpreter| crate::overlay::text_markup::parsed(painter.ctx(), text, interpreter));
    if markup.is_none() && icon.is_none() && !bold && !italic && style.horizontal_clipping.is_none()
    {
        painter.text(position, anchor, text, font, color);
        return;
    }
    let mut bold_markup = None;
    let offsets = crate::overlay::text_fill_offsets(bold);
    let layout = |text| layout_cell_text(&painter, text, font.clone(), color, italic);
    let expansion = offsets
        .iter()
        .copied()
        .fold(egui::Vec2::ZERO, |extent, offset| extent.max(offset));
    let galley = if has_side_icon && body.width() <= 0.0 {
        None
    } else if let Some(markup) = &markup {
        let mut base = crate::overlay::text_markup::MarkupBase::new(font.size, color, bold);
        base.italic = italic;
        base.family = font.family.clone();
        let (galley, bold_galley) = crate::overlay::text_markup::layout(
            painter.ctx(),
            markup,
            &base,
            anchor.x(),
            f32::INFINITY,
        );
        bold_markup = bold_galley;
        Some(galley)
    } else {
        match style.horizontal_clipping {
            Some(side) => {
                let visible_source = if side == UiTableHorizontalClipping::Left {
                    tail.unwrap_or(text)
                } else {
                    text
                };
                let fits = |galley: &egui::Galley| {
                    text_bounds(galley, italic).width() + expansion.x <= body.width()
                };
                clipped_galley(visible_source, tail.is_some(), side, layout, fits)
            }
            None => Some(layout(text.to_owned())),
        }
    };
    let extent = galley.as_ref().map_or_else(
        || Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::ZERO),
        |galley| text_bounds(galley, italic),
    );
    let mut text_rect = anchor.anchor_size(position, extent.size() + expansion);
    // Keep the requested alignment unless the icon reservation would cover
    // text. A short centered label does not move for a margin mark.
    if has_side_icon && text_rect.width() <= body.width() {
        let left = text_rect
            .left()
            .max(body.left())
            .min(body.right() - text_rect.width());
        text_rect = text_rect.translate(vec2(left - text_rect.left(), 0.0));
    }
    if let Some(icon) = icon {
        let half = icon_size / 2.0;
        let visible = |x: f32| x.max(body.left()).min(body.right());
        let center_x = match icon_alignment {
            UiTableIconAlignment::Left => visible(text_rect.left()) - CELL_ICON_GAP - half,
            UiTableIconAlignment::Right => visible(text_rect.right()) + CELL_ICON_GAP + half,
            UiTableIconAlignment::LeftMargin => inner.left() + half,
            UiTableIconAlignment::RightMargin => inner.right() - half,
            UiTableIconAlignment::Center => rect.center().x,
        }
        .max(inner.left() + half)
        .min(inner.right() - half);
        let center = pos2(center_x, rect.center().y);
        match icon {
            UiTableIcon::Raster(image) => {
                if let Some(texture) = raster {
                    let [width, height] = image.size().map(|side| side as f32);
                    let size = vec2(width, height) * (icon_size / width.max(height));
                    painter.image(
                        texture,
                        Rect::from_center_size(center, size),
                        Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                        egui::Color32::WHITE,
                    );
                }
            }
            _ => crate::overlay::product_ui::paint_status_icon(
                &painter,
                Rect::from_center_size(center, egui::Vec2::splat(icon_size)),
                icon,
            ),
        }
    }
    let Some(galley) = galley else {
        return;
    };
    let painter = if has_side_icon {
        painter.with_clip_rect(body.intersect(bounds))
    } else {
        painter
    };
    let origin = text_rect.min - extent.min.to_vec2();
    if markup.is_some() {
        crate::overlay::text_markup::paint_galleys(&painter, origin, &galley, bold_markup.as_ref());
        return;
    }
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

fn srgb_bytes(color: [f64; 3]) -> [u8; 3] {
    color.map(|component| (component * 255.0).round() as u8)
}

fn rgb(color: [f64; 3]) -> egui::Color32 {
    let [r, g, b] = srgb_bytes(color);
    egui::Color32::from_rgb(r, g, b)
}

#[cfg(test)]
#[test]
fn overlay_emits_a_real_fill_for_an_attached_cell_style() {
    use crate::plots::figure::{
        FigureKind, UiTablePresentation, UiTablePreviewText, UiTableRasterIcon, UiTableStyleLayer,
        UiTableStyleTarget,
    };

    let mut figure = Figure::new_with_kind(FigureKind::Ui);
    let position = [20.0, 20.0, 115.0, 346.0];
    let oversized = format!("start-A {} tail-e\u{301}", "middle ".repeat(60));
    let installed: Arc<str> = "Fixture Mono".into();
    let unavailable: Arc<str> = "Not installed in this context".into();
    figure
        .insert_ui_table(
            UiTablePresentation::from_cell_previews(
                0,
                position,
                14,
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
                .chain(std::iter::repeat_n("anchor", 7))
                .map(|text| vec![UiTablePreviewText::from_literal(text)])
                .collect(),
            )
            .unwrap(),
        )
        .unwrap();
    let selected_color = [1.0, 0.0, 1.0];
    let mut layers = vec![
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
    ];
    let icon_alignments = [
        Some(UiTableIconAlignment::Left),
        Some(UiTableIconAlignment::Right),
        Some(UiTableIconAlignment::Center),
        Some(UiTableIconAlignment::LeftMargin),
        Some(UiTableIconAlignment::RightMargin),
        None,
        None,
    ];
    layers.extend(
        icon_alignments
            .into_iter()
            .enumerate()
            .map(|(index, alignment)| UiTableStyleLayer {
                target: UiTableStyleTarget::Row { row: 7 + index },
                style: UiTableCellStyle {
                    alignment: Some(UiTableTextAlignment::Center),
                    icon: Some(if index == 6 {
                        UiTableIcon::Hidden
                    } else {
                        UiTableIcon::Success
                    }),
                    icon_alignment: alignment,
                    ..Default::default()
                },
            }),
    );
    figure.replace_ui_table_styles(0, layers).unwrap();
    let context = egui::Context::default();
    let mut fonts = egui::FontDefinitions::default();
    let mono = fonts.families[&egui::FontFamily::Monospace].clone();
    fonts
        .families
        .insert(egui::FontFamily::Name(installed.clone()), mono);
    context.set_fonts(fonts);
    let display_area = Rect::from_min_size(pos2(0.0, 0.0), vec2(500.0, 450.0));
    let mut textures = TableIconTextures::default();
    let result = context.run(
        egui::RawInput {
            screen_rect: Some(display_area),
            ..Default::default()
        },
        |ctx| {
            textures.prepare(ctx, Some(&figure));
            egui::CentralPanel::default().show(ctx, |ui| {
                paint(ui, display_area, &figure, &textures, |_, _, _, _| {});
            });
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
    let rings = result
        .shapes
        .iter()
        .enumerate()
        .filter_map(|(index, clip)| match &clip.shape {
            egui::Shape::Circle(circle) if circle.stroke.width > 0.0 => {
                Some((index, circle.center))
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    let anchors = result
        .shapes
        .iter()
        .enumerate()
        .filter_map(|(index, clip)| match &clip.shape {
            egui::Shape::Text(shape) if shape.galley.job.text == "anchor" => Some((
                index,
                text_bounds(&shape.galley, true).translate(shape.pos.to_vec2()),
            )),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(rings.len(), 6, "the explicitly hidden icon emits no mark");
    assert_eq!(anchors.len(), 7);
    assert!(rings[0].1.x < anchors[0].1.left());
    assert!(rings[1].1.x > anchors[1].1.right());
    assert!((rings[2].1.x - anchors[2].1.center().x).abs() < 0.001);
    assert!(
        rings[2].0 < anchors[2].0,
        "center icon must paint behind the text"
    );
    assert!(rings[3].1.x < rings[0].1.x);
    assert!(rings[4].1.x > rings[1].1.x);
    assert!((anchors[3].1.center().x - rings[2].1.x).abs() < 0.001);
    assert!((anchors[4].1.center().x - rings[2].1.x).abs() < 0.001);
    assert_eq!(
        rings[5].1.x, rings[0].1.x,
        "unset placement defaults to beside the text"
    );
    assert!((anchors[6].1.center().x - rings[2].1.x).abs() < 0.001);

    let image = Arc::new(
        UiTableRasterIcon::from_rgba8(2, 1, Box::new([255, 0, 0, 255, 0, 0, 255, 255])).unwrap(),
    );
    figure
        .replace_ui_table_styles(
            0,
            vec![UiTableStyleLayer {
                target: UiTableStyleTarget::Row { row: 0 },
                style: UiTableCellStyle {
                    icon: Some(UiTableIcon::Raster(Arc::clone(&image))),
                    ..Default::default()
                },
            }],
        )
        .unwrap();
    let render_image = |ctx: &egui::Context, textures: &mut TableIconTextures| {
        ctx.run(
            egui::RawInput {
                screen_rect: Some(display_area),
                ..Default::default()
            },
            |ctx| {
                textures.prepare(ctx, Some(&figure));
                egui::CentralPanel::default().show(ctx, |ui| {
                    paint(ui, display_area, &figure, textures, |_, _, _, _| {});
                });
            },
        )
    };
    let result = render_image(&context, &mut textures);
    let id = textures.texture(&context, &image).unwrap();
    let upload = result
        .textures_delta
        .set
        .iter()
        .find_map(|(uploaded, delta)| (*uploaded == id).then_some(&delta.image))
        .unwrap();
    assert_eq!(upload.size(), [2, 1]);
    let egui::ImageData::Color(upload) = upload else {
        panic!("the overlay must upload RGBA pixels");
    };
    assert_eq!(
        upload.pixels.as_slice(),
        &[egui::Color32::RED, egui::Color32::BLUE]
    );
    let primitives = context.tessellate(result.shapes, result.pixels_per_point);
    assert!(primitives.iter().any(|primitive| {
        matches!(&primitive.primitive, egui::epaint::Primitive::Mesh(mesh)
            if mesh.texture_id == id && mesh.vertices.len() == 4)
    }));
    assert!(render_image(&context, &mut textures)
        .textures_delta
        .set
        .iter()
        .all(|(uploaded, _)| *uploaded != id));

    let new_context = egui::Context::default();
    assert_eq!(textures.texture(&new_context, &image), None);
    let next = render_image(&new_context, &mut textures);
    let new_id = textures.texture(&new_context, &image).unwrap();
    assert!(next
        .textures_delta
        .set
        .iter()
        .any(|(uploaded, _)| *uploaded == new_id));
    assert!(context
        .run(egui::RawInput::default(), |_| {})
        .textures_delta
        .free
        .contains(&id));
    let retired = new_context.run(egui::RawInput::default(), |ctx| {
        textures.prepare(ctx, None);
    });
    assert!(retired.textures_delta.free.contains(&new_id));
    assert_eq!(textures.texture(&new_context, &image), None);

    let _ = render_image(&new_context, &mut textures);
    let last_id = textures.texture(&new_context, &image).unwrap();
    drop(textures);
    assert!(new_context
        .run(egui::RawInput::default(), |_| {})
        .textures_delta
        .free
        .contains(&last_id));

    // The very same literal cell painter runs in a GridLayout. Fit uses
    // real cell metrics, the explicit sibling track stays fixed, and
    // narrowing the clip does not give the Table a different cell.
    use crate::plots::app_control::{AppControlFrame, AppControlKind};
    use crate::plots::app_grid::{GridCell, GridSpec, GridTrack};
    use crate::plots::figure::UiTableGridPlacement;
    use runmat_value::GraphicsGridChild;
    let mut grid = AppControlFrame::defaults(0, AppControlKind::GridLayout);
    grid.grid = Some(GridSpec {
        rows: vec![GridTrack::Fit],
        columns: vec![GridTrack::Fit, GridTrack::Fixed(45.0)],
        padding: [0.0; 4],
        row_spacing: 0.0,
        column_spacing: 0.0,
        scrollable: false,
    });
    let mut sibling = AppControlFrame::defaults(1, AppControlKind::Label);
    sibling.parent_slot = Some(0);
    sibling.grid_cell = Some(GridCell {
        row: [1, 1],
        column: [2, 2],
    });
    let mut table = UiTablePresentation::new(
        0,
        [1.0, 1.0, 1.0, 1.0],
        1,
        1,
        vec!["Name".into()],
        vec![vec!["Actual grid cell".into()]],
    )
    .unwrap();
    table.place_in_grid(UiTableGridPlacement {
        parent_slot: 0,
        cell: GridCell {
            row: [1, 1],
            column: [1, 1],
        },
    });
    let render_grid = |width: f32, order: [GraphicsGridChild; 2]| {
        let viewport = Rect::from_min_size(pos2(0.0, 0.0), vec2(width, 180.0));
        let mut grid = grid.clone();
        grid.grid_child_order = order.to_vec();
        let mut measured = None;
        let mut hit = None;
        let output = context.run(
            egui::RawInput {
                screen_rect: Some(viewport),
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    let id = ui.id();
                    let geometry = crate::overlay::app_control::paint_tree_with_editors(
                        ui,
                        viewport,
                        id,
                        &[grid.clone(), sibling.clone()],
                        std::slice::from_ref(&table),
                        &[],
                        &crate::styling::PlotThemeConfig::default(),
                        &|_| None,
                        None,
                        true,
                        |_| {},
                        |_, _, _, _, _, _| false,
                        |ui, table, bounds, clip, _, enabled, _| {
                            assert!(enabled);
                            paint_one(
                                ui,
                                table,
                                bounds,
                                clip,
                                &TableIconTextures::default(),
                                |id, clipped, _, layout| {
                                    assert_eq!(id, 0);
                                    assert_eq!(layout.shown_rows(), 1);
                                    hit = Some(clipped);
                                },
                            );
                        },
                    );
                    measured = Some((geometry.table_position(0).unwrap(), geometry.get(1)));
                });
            },
        );
        assert!(output.shapes.iter().any(|clipped| {
            matches!(&clipped.shape, egui::Shape::Text(text) if text.galley.job.text == "Actual grid cell")
        }));
        (measured.unwrap(), hit.unwrap())
    };
    let order = [
        GraphicsGridChild::UiTable(0),
        GraphicsGridChild::AppControl(1),
    ];
    let (normal, normal_hit) = render_grid(500.0, order);
    assert_eq!(
        normal.0[3],
        f64::from(ContextTableLayout::preview_height(1))
    );
    assert_eq!(normal.1.unwrap().position[2], 45.0);
    assert!(normal.0[2] > 100.0);
    let (narrow, narrow_hit) = render_grid(135.0, [order[1], order[0]]);
    assert_eq!(narrow.0, normal.0);
    assert!(narrow_hit.width() < normal_hit.width());
}

#[cfg(test)]
#[test]
fn table_wheel_scrolls_through_every_row_and_maps_hits_to_data_rows() {
    const ROWS: usize = 40;
    let table = UiTablePresentation::new(
        0,
        [0.0, 0.0, 300.0, 200.0],
        ROWS,
        1,
        vec!["Cycle".into()],
        (1..=ROWS).map(|row| vec![format!("row {row}")]).collect(),
    )
    .unwrap();
    let context = egui::Context::default();
    let full = Rect::from_min_size(pos2(10.0, 10.0), vec2(300.0, 200.0));
    let frame = |events: Vec<egui::Event>| {
        let mut layout = None;
        let output = context.run(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(400.0, 300.0))),
                events,
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    paint_one(
                        ui,
                        &table,
                        full,
                        full,
                        &TableIconTextures::default(),
                        |_, _, _, painted| layout = Some(painted),
                    );
                });
            },
        );
        let texts: Vec<String> = output
            .shapes
            .iter()
            .filter_map(|clipped| match &clipped.shape {
                egui::Shape::Text(text) => Some(text.galley.job.text.clone()),
                _ => None,
            })
            .collect();
        (layout.unwrap(), texts)
    };
    let inside = pos2(100.0, 100.0);
    let (first, texts) = frame(vec![egui::Event::PointerMoved(inside)]);
    assert_eq!(first.first_row(), 0);
    let shown = first.shown_rows();
    assert!(first.scrolls() && shown > 0 && shown < ROWS);
    assert!(texts.iter().any(|text| text == "row 1"));
    assert!(!texts
        .iter()
        .any(|text| text == &format!("row {}", shown + 1)));
    assert!(texts
        .iter()
        .any(|text| text.starts_with(&format!("Rows 1–{shown} of {ROWS}"))));
    let wheel = |dy| egui::Event::MouseWheel {
        unit: egui::MouseWheelUnit::Point,
        delta: vec2(0.0, dy),
        modifiers: egui::Modifiers::NONE,
    };
    // Scrolling down three rows shows rows 4.. and maps the first painted
    // band to data row 4 (0-based 3) for hits and cell events.
    let (down, texts) = frame(vec![wheel(-63.0)]);
    assert_eq!(down.first_row(), 3);
    assert!(texts.iter().any(|text| text == "row 4"));
    assert!(!texts.iter().any(|text| text == "row 3"));
    let [left, top, _, _] = down.cell_rect(1, 0);
    let hit = down.interaction_at([left + 5.0, top + 5.0]);
    assert_eq!((hit.display_row, hit.row), (Some(1), Some(4)));
    // Scrolling far down stops with the last row painted in the last band.
    let (bottom, texts) = frame(vec![wheel(-10_000.0)]);
    assert_eq!(bottom.first_row(), ROWS - shown);
    assert!(texts.iter().any(|text| text == &format!("row {ROWS}")));
    // Back to the top.
    let (top_again, _) = frame(vec![wheel(10_000.0)]);
    assert_eq!(top_again.first_row(), 0);
    // The pointer outside the table leaves the position alone.
    let (outside, _) = frame(vec![
        egui::Event::PointerMoved(pos2(390.0, 290.0)),
        wheel(-63.0),
    ]);
    assert_eq!(outside.first_row(), 0);
}
