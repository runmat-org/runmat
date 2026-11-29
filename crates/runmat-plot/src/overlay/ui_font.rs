//! The UI font for app controls, and the one constructor for overlay egui
//! contexts.
//!
//! App controls paint with the RunMat Desktop's UI font, Inter, on every
//! host. The regular, medium and semibold faces ship inside this crate (SIL Open Font
//! License 1.1, `assets/fonts/Inter-OFL.txt`). Plot text keeps egui's
//! proportional font. A control whose FontName is set paints with that
//! family instead, through [`super::resolve_font_family`]; `'Inter'` and
//! `'Inter Medium'` are valid FontName values.

use std::sync::Arc;

use egui::{FontData, FontDefinitions, FontFamily, FontId};

/// Family name of the regular UI face, as FontName may request it.
pub(crate) const UI_FONT: &str = "Inter";
/// Family name of the medium UI face, used for button and tab labels.
pub(crate) const UI_FONT_MEDIUM: &str = "Inter Medium";
/// Family name of the semibold UI face, used for bold control text.
pub(crate) const UI_FONT_BOLD: &str = "Inter SemiBold";

use crate::ui_font_data::{INTER_MEDIUM, INTER_REGULAR, INTER_SEMIBOLD, TEX_SYMBOLS};

/// Font data name of the TeX symbol fallback face (never a FontName value).
const TEX_SYMBOL_FACE: &str = "TeX Symbols Subset";

/// A new egui context for a plot overlay on any host: the UI font faces
/// installed and the overlay's dark theme applied.
pub(crate) fn overlay_context() -> egui::Context {
    let context = egui::Context::default();
    let mut fonts = FontDefinitions::default();
    add_ui_fonts(&mut fonts);
    context.set_fonts(fonts);
    crate::styling::ModernDarkTheme::default().apply_to_egui(&context);
    context
}

/// Add the UI faces to `fonts` as named families. Each family falls back to
/// egui's proportional fonts for glyphs Inter does not have, and last to the
/// TeX symbol face.
pub(crate) fn add_ui_fonts(fonts: &mut FontDefinitions) {
    fonts.font_data.insert(
        TEX_SYMBOL_FACE.to_owned(),
        Arc::new(FontData::from_static(TEX_SYMBOLS)),
    );
    let mut fallback = fonts.families[&FontFamily::Proportional].clone();
    fallback.push(TEX_SYMBOL_FACE.to_owned());
    for (name, bytes) in [
        (UI_FONT, INTER_REGULAR),
        (UI_FONT_MEDIUM, INTER_MEDIUM),
        (UI_FONT_BOLD, INTER_SEMIBOLD),
    ] {
        fonts
            .font_data
            .insert(name.to_owned(), Arc::new(FontData::from_static(bytes)));
        let mut family = vec![name.to_owned()];
        family.extend(fallback.iter().cloned());
        fonts.families.insert(FontFamily::Name(name.into()), family);
    }
    // Plot text keeps egui's proportional face and falls back to the UI face,
    // then the TeX symbol face, for glyphs it lacks (arrows and math symbols
    // in TeX markup).
    if let Some(proportional) = fonts.families.get_mut(&FontFamily::Proportional) {
        proportional.push(UI_FONT.to_owned());
        proportional.push(TEX_SYMBOL_FACE.to_owned());
    }
}

/// The font a control paints with when its FontName is not set: the UI face
/// (medium for button and tab labels). A context without the UI faces, such
/// as a bare test context, paints with egui's proportional font.
pub(crate) fn control_font(context: &egui::Context, size: f32, medium: bool) -> FontId {
    face(context, size, if medium { UI_FONT_MEDIUM } else { UI_FONT })
}

/// The semibold UI face for bold control text (FontWeight `'bold'`), or
/// egui's proportional font in a context without the UI faces.
pub(crate) fn control_bold_font(context: &egui::Context, size: f32) -> FontId {
    face(context, size, UI_FONT_BOLD)
}

fn face(context: &egui::Context, size: f32, name: &str) -> FontId {
    let installed = context.fonts(|fonts| {
        fonts
            .families()
            .iter()
            .any(|family| matches!(family, FontFamily::Name(n) if n.as_ref() == name))
    });
    if installed {
        FontId::new(size, FontFamily::Name(name.into()))
    } else {
        FontId::proportional(size)
    }
}

/// Whether `font` is a UI face, which carries its own weight: its text needs
/// no extra fills for a medium weight.
pub(crate) fn is_ui_face(font: &FontId) -> bool {
    matches!(&font.family, FontFamily::Name(name)
        if [UI_FONT, UI_FONT_MEDIUM, UI_FONT_BOLD].contains(&name.as_ref()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_contexts_carry_the_ui_faces_and_font_name_still_resolves() {
        let context = overlay_context();
        let _ = context.run(egui::RawInput::default(), |ctx| {
            let regular = control_font(ctx, 14.0, false);
            let medium = control_font(ctx, 14.0, true);
            assert_eq!(regular.family, FontFamily::Name(UI_FONT.into()));
            assert_eq!(medium.family, FontFamily::Name(UI_FONT_MEDIUM.into()));
            assert!(is_ui_face(&medium));
            assert_eq!(
                control_bold_font(ctx, 14.0).family,
                FontFamily::Name(UI_FONT_BOLD.into())
            );
            // FontName overrides keep resolving through the registry.
            assert_eq!(
                super::super::resolve_font_family(ctx, "inter"),
                FontFamily::Name(UI_FONT.into())
            );
            assert_eq!(
                super::super::resolve_font_family(ctx, "monospace"),
                FontFamily::Monospace
            );
            // Inter is wider than egui's default proportional face at the
            // same size, so the faces are really in use.
            let inter = ctx.fonts(|f| {
                f.layout_no_wrap("Show grid".into(), regular, egui::Color32::WHITE)
                    .size()
                    .x
            });
            let plain = ctx.fonts(|f| {
                f.layout_no_wrap(
                    "Show grid".into(),
                    FontId::proportional(14.0),
                    egui::Color32::WHITE,
                )
                .size()
                .x
            });
            assert!((inter - plain).abs() > 0.5, "inter {inter} plain {plain}");
        });
        let bare = egui::Context::default();
        let _ = bare.run(egui::RawInput::default(), |ctx| {
            assert_eq!(
                control_font(ctx, 14.0, true).family,
                FontFamily::Proportional
            );
        });
    }
}
