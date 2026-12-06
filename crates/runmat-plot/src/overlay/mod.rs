//! Egui overlay rendering helpers.
//!
//! This module is intentionally lightweight: it does **not** depend on winit.
//! It exists so wasm/WebGPU surfaces can render axes/ticks/labels via egui-wgpu.

#[path = "../gui/plot_overlay.rs"]
pub mod plot_overlay;
#[path = "../gui/app_control.rs"]
pub mod app_control;
/// The one native app editor, shared by the CLI windows and the selected
/// surface renderer.
#[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_plot_surface))]
#[path = "../gui/app_editor.rs"]
pub mod app_editor;
pub(crate) mod ordered_axes;
pub(crate) mod ui_font;
#[path = "../gui/text_markup.rs"]
pub(crate) mod text_markup;

#[path = "../gui/legend_placement.rs"]
pub(crate) mod legend_placement;

#[path = "../gui/cad_overlay.rs"]
pub(crate) mod cad_overlay;

#[path = "../gui/view_overlay_paint.rs"]
pub(crate) mod view_overlay_paint;

#[path = "../gui/product_ui.rs"]
pub(crate) mod product_ui;

/// Glyph fills for the shared RunMat overlay text. Keep this cluster of
/// offsets together so glyph placement and styled bounds agree.
pub(crate) fn text_fill_offsets(bold: bool) -> &'static [egui::Vec2] {
    const NORMAL: [egui::Vec2; 1] = [egui::Vec2::ZERO];
    const BOLD: [egui::Vec2; 4] = [
        egui::Vec2::ZERO,
        egui::vec2(0.6, 0.0),
        egui::vec2(0.0, 0.6),
        egui::vec2(0.6, 0.6),
    ];
    if bold {
        &BOLD
    } else {
        &NORMAL
    }
}

/// Glyph fills for medium-weight control text, such as button and tab
/// labels, which the Desktop sets in a medium font weight.
pub(crate) fn medium_text_fill_offsets() -> &'static [egui::Vec2] {
    const MEDIUM: [egui::Vec2; 2] = [egui::Vec2::ZERO, egui::vec2(0.4, 0.0)];
    &MEDIUM
}

/// Resolve against the selected overlay's existing font registry. A name is
/// never a font path, and an unknown name does not create an egui family.
pub(crate) fn resolve_font_family(context: &egui::Context, request: &str) -> egui::FontFamily {
    use egui::FontFamily;

    if request.eq_ignore_ascii_case("monospace") {
        return FontFamily::Monospace;
    }
    if request.eq_ignore_ascii_case("proportional") {
        return FontFamily::Proportional;
    }
    let families = context.fonts(|fonts| fonts.families());
    families
        .iter()
        .find(|family| matches!(family, FontFamily::Name(name) if name.as_ref() == request))
        .or_else(|| {
            families.iter().find(
                |family| matches!(family, FontFamily::Name(name) if name.eq_ignore_ascii_case(request)),
            )
        })
        .cloned()
        .unwrap_or(FontFamily::Proportional)
}

// egui 0.27 painted native rect strokes centered on their bounds. The
// existing browser overlay used inside strokes. Preserve each presentation.
#[cfg(not(runmat_plot_surface))]
pub(crate) const OUTLINE_STROKE_KIND: egui::StrokeKind = egui::StrokeKind::Middle;
// Selected surfaces (browser and Desktop Figure pane) share one outline.
#[cfg(runmat_plot_surface)]
pub(crate) const OUTLINE_STROKE_KIND: egui::StrokeKind = egui::StrokeKind::Inside;

/// The text color for a fill that was set without a text color (a styled
/// table cell, a label on a recolored Figure). `preferred`, the theme's
/// text color, stays when it meets the WCAG 2 contrast ratio for body text
/// (4.5:1) against `fill`; otherwise the light or dark Figure theme's text
/// color, whichever contrasts more, replaces it.
pub(crate) fn readable_text_on(fill: [u8; 3], preferred: [u8; 3]) -> [u8; 3] {
    use crate::styling::{FigureThemeMode, PlotThemeConfig};
    static THEME_TEXT: std::sync::OnceLock<[[u8; 3]; 2]> = std::sync::OnceLock::new();
    const BODY_TEXT_CONTRAST: f32 = 4.5;
    if contrast_ratio(fill, preferred) >= BODY_TEXT_CONTRAST {
        return preferred;
    }
    let [light, dark] = *THEME_TEXT.get_or_init(|| {
        let theme = PlotThemeConfig::default();
        [
            theme.for_figure(FigureThemeMode::Light).text_srgb(),
            theme.for_figure(FigureThemeMode::Dark).text_srgb(),
        ]
    });
    if contrast_ratio(fill, light) >= contrast_ratio(fill, dark) {
        light
    } else {
        dark
    }
}

/// WCAG 2 contrast ratio of two display sRGB colors (1 to 21).
pub(crate) fn contrast_ratio(a: [u8; 3], b: [u8; 3]) -> f32 {
    fn luminance(color: [u8; 3]) -> f32 {
        let [r, g, b] = color.map(|channel| {
            let value = f32::from(channel) / 255.0;
            if value <= 0.040_45 {
                value / 12.92
            } else {
                ((value + 0.055) / 1.055).powf(2.4)
            }
        });
        0.2126 * r + 0.7152 * g + 0.0722 * b
    }
    let (first, second) = (luminance(a), luminance(b));
    (first.max(second) + 0.05) / (first.min(second) + 0.05)
}

#[cfg(test)]
mod readable_text_tests {
    use super::{contrast_ratio, readable_text_on};

    #[test]
    fn a_fill_without_a_text_color_gets_readable_text() {
        let near_white = [230, 230, 230];
        let near_black = [30, 30, 30];
        // Light green cell in the dark theme: the dark theme's light text
        // fails 4.5:1 and dark theme-text replaces it.
        let green = [204, 255, 204];
        let text = readable_text_on(green, near_white);
        assert!(contrast_ratio(green, text) >= 4.5, "{text:?}");
        // A dark fill keeps the dark theme's light text.
        assert_eq!(readable_text_on([0, 0, 102], near_white), near_white);
        // A light Figure Color under the dark theme: text turns dark.
        let figure = [230, 242, 255];
        assert!(contrast_ratio(figure, readable_text_on(figure, near_white)) >= 4.5);
        // The light theme's dark text on a light fill is unchanged.
        assert_eq!(readable_text_on(figure, near_black), near_black);
    }
}
