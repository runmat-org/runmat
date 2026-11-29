//! Egui overlay rendering helpers.
//!
//! This module is intentionally lightweight: it does **not** depend on winit.
//! It exists so wasm/WebGPU surfaces can render axes/ticks/labels via egui-wgpu.

#[path = "../gui/plot_overlay.rs"]
pub mod plot_overlay;
#[path = "../gui/app_control.rs"]
pub mod app_control;
pub(crate) mod ordered_axes;
pub(crate) mod ui_font;
#[path = "../gui/text_markup.rs"]
pub(crate) mod text_markup;

#[path = "../gui/legend_placement.rs"]
pub(crate) mod legend_placement;

#[path = "../gui/cad_overlay.rs"]
pub(crate) mod cad_overlay;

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
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const OUTLINE_STROKE_KIND: egui::StrokeKind = egui::StrokeKind::Middle;
#[cfg(target_arch = "wasm32")]
pub(crate) const OUTLINE_STROKE_KIND: egui::StrokeKind = egui::StrokeKind::Inside;
