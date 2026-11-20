//! Egui overlay rendering helpers.
//!
//! This module is intentionally lightweight: it does **not** depend on winit.
//! It exists so wasm/WebGPU surfaces can render axes/ticks/labels via egui-wgpu.

#[path = "../gui/plot_overlay.rs"]
pub mod plot_overlay;
#[path = "../gui/app_control.rs"]
pub mod app_control;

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

// egui 0.27 painted native rect strokes centered on their bounds. The
// existing browser overlay used inside strokes. Preserve each presentation.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const OUTLINE_STROKE_KIND: egui::StrokeKind = egui::StrokeKind::Middle;
#[cfg(target_arch = "wasm32")]
pub(crate) const OUTLINE_STROKE_KIND: egui::StrokeKind = egui::StrokeKind::Inside;
