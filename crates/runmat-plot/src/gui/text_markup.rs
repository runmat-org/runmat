//! Lays out and paints [`MarkupText`] runs: TeX-interpreted plot text and
//! `uilabel` text share this one painter, on native and browser hosts.
//!
//! Scripts paint at 70% of the enclosing size per level and align to the
//! top (superscript) or bottom (subscript) of the line. Bold runs get the
//! shared overlay glyph fills ([`super::text_fill_offsets`]), so a bold
//! run matches bold plain text.

use crate::plots::text_markup::{
    MarkupAngle, MarkupStyle, MarkupText, MarkupWeight, TextInterpreter,
};
use egui::text::{LayoutJob, TextFormat};
use egui::{Align, Align2, Color32, FontFamily, FontId, Pos2, Rect, Stroke, Vec2};
use std::sync::Arc;

/// Size of a script relative to its enclosing text.
const SCRIPT_SCALE: f32 = 0.7;

/// The text object's own font and color, which runs inherit.
#[derive(Clone, Debug)]
pub(crate) struct MarkupBase {
    pub size: f32,
    pub color: Color32,
    pub bold: bool,
    pub italic: bool,
    pub family: FontFamily,
    /// Scale applied to `\fontsize{}` points (the host's text scale).
    pub point_scale: f32,
    /// A bold face for bold runs in the base family. Without one, bold
    /// runs get glyph fills.
    pub bold_family: Option<FontFamily>,
}

impl MarkupBase {
    pub(crate) fn new(size: f32, color: Color32, bold: bool) -> Self {
        Self {
            size,
            color,
            bold,
            italic: false,
            family: FontFamily::Proportional,
            point_scale: 1.0,
            bold_family: None,
        }
    }
}

fn run_format(ctx: &egui::Context, style: &MarkupStyle, base: &MarkupBase) -> (TextFormat, bool) {
    let size = style
        .font_size
        .map_or(base.size, |points| points * base.point_scale)
        * SCRIPT_SCALE.powi(i32::from(style.script.unsigned_abs()));
    let bold = match style.weight {
        MarkupWeight::Inherit => base.bold,
        MarkupWeight::Bold => true,
        MarkupWeight::Normal => false,
    };
    let (family, bold) = match (style.font_name.as_deref(), &base.bold_family) {
        (Some(name), _) => (super::resolve_font_family(ctx, name), bold),
        (None, Some(bold_family)) if bold => (bold_family.clone(), false),
        (None, _) => (base.family.clone(), bold),
    };
    let color = style.color.map_or(base.color, |[r, g, b]| {
        Color32::from_rgba_unmultiplied(
            (r.clamp(0.0, 1.0) * 255.0).round() as u8,
            (g.clamp(0.0, 1.0) * 255.0).round() as u8,
            (b.clamp(0.0, 1.0) * 255.0).round() as u8,
            base.color.a(),
        )
    });
    let italics = match style.angle {
        MarkupAngle::Inherit => base.italic,
        MarkupAngle::Italic => true,
        MarkupAngle::Normal => false,
    };
    let mut format = TextFormat {
        font_id: FontId::new(size.max(1.0), family),
        color,
        italics,
        valign: match style.script.signum() {
            1 => Align::TOP,
            -1 => Align::BOTTOM,
            _ => Align::Center,
        },
        ..TextFormat::default()
    };
    if style.underline || style.link.is_some() {
        format.underline = Stroke::new(1.0, color);
    }
    (format, bold)
}

/// Lay out `markup` with `base`, aligning lines by `halign`. The second
/// galley holds only the bold runs (others transparent), painted at the
/// extra glyph-fill offsets; `None` when no run is bold.
pub(crate) fn layout(
    ctx: &egui::Context,
    markup: &MarkupText,
    base: &MarkupBase,
    halign: Align,
    wrap_width: f32,
) -> (Arc<egui::Galley>, Option<Arc<egui::Galley>>) {
    let (job, bold_job) = jobs(ctx, markup, base, halign, wrap_width);
    let galley = ctx.fonts(|fonts| fonts.layout_job(job));
    let bold = bold_job.map(|job| ctx.fonts(|fonts| fonts.layout_job(job)));
    (galley, bold)
}

/// The layout jobs [`layout`] lays out: all runs, and the bold runs alone
/// when a run needs glyph fills.
pub(crate) fn jobs(
    ctx: &egui::Context,
    markup: &MarkupText,
    base: &MarkupBase,
    halign: Align,
    wrap_width: f32,
) -> (LayoutJob, Option<LayoutJob>) {
    let mut job = LayoutJob {
        halign,
        ..LayoutJob::default()
    };
    job.wrap.max_width = wrap_width;
    let mut bold_job = job.clone();
    let mut any_bold = false;
    for run in &markup.runs {
        let (format, bold) = run_format(ctx, &run.style, base);
        any_bold |= bold;
        let mut fill = format.clone();
        if !bold {
            fill.color = Color32::TRANSPARENT;
            fill.underline = Stroke::NONE;
        }
        job.append(&run.text, 0.0, format);
        bold_job.append(&run.text, 0.0, fill);
    }
    (job, any_bold.then_some(bold_job))
}

/// Paint laid-out markup with its top-left corner at `min`.
pub(crate) fn paint_galleys(
    painter: &egui::Painter,
    min: Pos2,
    galley: &Arc<egui::Galley>,
    bold: Option<&Arc<egui::Galley>>,
) {
    painter.galley(min, galley.clone(), Color32::TRANSPARENT);
    if let Some(bold) = bold {
        for &offset in &super::text_fill_offsets(true)[1..] {
            painter.galley(min + offset, bold.clone(), Color32::TRANSPARENT);
        }
    }
}

/// Paint `markup` anchored at `pos` by `align`, as `Painter::text` places a
/// string. Returns the painted rectangle.
pub(crate) fn paint(
    painter: &egui::Painter,
    pos: Pos2,
    align: Align2,
    markup: &MarkupText,
    base: &MarkupBase,
) -> Rect {
    let (galley, bold) = layout(painter.ctx(), markup, base, align.x(), f32::INFINITY);
    let rect = align.anchor_size(pos, galley.size());
    // A centered or right-aligned layout places its rows left of the galley
    // origin (`galley.rect.min.x < 0`); paint from the origin so the text
    // lands in `rect` instead of shifting left by its own width again.
    paint_galleys(
        painter,
        rect.min - galley.rect.min.to_vec2(),
        &galley,
        bold.as_ref(),
    );
    rect
}

/// Parse `text` under `interpreter` and paint it; see [`paint`]. Plot text
/// parses through the host's frame cache, so each distinct string parses
/// once while it stays on screen.
pub(crate) fn paint_text(
    painter: &egui::Painter,
    pos: Pos2,
    align: Align2,
    text: &str,
    interpreter: TextInterpreter,
    base: &MarkupBase,
) -> Rect {
    let markup = parsed(painter.ctx(), text, interpreter);
    paint(painter, pos, align, &markup, base)
}

/// The size `text` paints at under `interpreter` with `base`.
pub(crate) fn measure_text(
    ctx: &egui::Context,
    text: &str,
    interpreter: TextInterpreter,
    base: &MarkupBase,
) -> Vec2 {
    let markup = parsed(ctx, text, interpreter);
    layout(ctx, &markup, base, Align::Min, f32::INFINITY)
        .0
        .size()
}

#[derive(Default)]
struct ParseMarkup;

impl egui::util::cache::ComputerMut<(&str, TextInterpreter), Arc<MarkupText>> for ParseMarkup {
    fn compute(&mut self, (text, interpreter): (&str, TextInterpreter)) -> Arc<MarkupText> {
        Arc::new(MarkupText::parse(text, interpreter))
    }
}

type MarkupCache = egui::util::cache::FrameCache<Arc<MarkupText>, ParseMarkup>;

/// The parsed markup of `text`, from the context's frame cache.
pub(crate) fn parsed(
    ctx: &egui::Context,
    text: &str,
    interpreter: TextInterpreter,
) -> Arc<MarkupText> {
    if interpreter == TextInterpreter::None {
        return Arc::new(MarkupText::plain(text));
    }
    ctx.memory_mut(|memory| {
        memory
            .caches
            .cache::<MarkupCache>()
            .get((text, interpreter))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plots::text_markup::{tex_symbol, TEX_SYMBOL_NAMES};

    fn context() -> egui::Context {
        let ctx = crate::overlay::ui_font::overlay_context();
        let _ = ctx.run(egui::RawInput::default(), |_| {});
        ctx
    }

    #[test]
    fn scripts_paint_smaller_and_shifted() {
        let ctx = context();
        let base = MarkupBase::new(20.0, Color32::BLACK, false);
        let markup = MarkupText::parse("x^2_i", TextInterpreter::Tex);
        let (galley, bold) = layout(&ctx, &markup, &base, Align::Min, f32::INFINITY);
        assert!(bold.is_none());
        let sections = &galley.job.sections;
        assert_eq!(sections.len(), 3);
        assert_eq!(sections[0].format.font_id.size, 20.0);
        assert_eq!(sections[1].format.font_id.size, 14.0);
        assert_eq!(sections[1].format.valign, Align::TOP);
        assert_eq!(sections[2].format.valign, Align::BOTTOM);
        // 'none' keeps the characters.
        let plain = parsed(&ctx, "x^2_i", TextInterpreter::None);
        assert_eq!(plain.plain_text(), "x^2_i");
    }

    #[test]
    fn bold_runs_get_their_own_fill_galley() {
        let ctx = context();
        let base = MarkupBase::new(14.0, Color32::BLACK, false);
        let markup = MarkupText::parse("a{\\bf b}", TextInterpreter::Tex);
        let (_, bold) = layout(&ctx, &markup, &base, Align::Min, f32::INFINITY);
        let bold = bold.expect("a bold run");
        assert_eq!(bold.job.sections[0].format.color, Color32::TRANSPARENT);
        assert_eq!(bold.job.sections[1].format.color, Color32::BLACK);
    }

    /// Lists TeX symbols the bundled fonts cannot paint, for plot text
    /// (proportional) and control text (the UI face).
    #[test]
    fn tex_symbol_glyph_coverage() {
        let ctx = context();
        let plot = FontId::proportional(14.0);
        let control = crate::overlay::ui_font::control_font(&ctx, 14.0, false);
        let missing: Vec<String> = TEX_SYMBOL_NAMES
            .iter()
            .filter(|name| {
                let symbol = tex_symbol(name).expect("symbol").to_string();
                [&plot, &control]
                    .iter()
                    .any(|font| !ctx.fonts(|fonts| fonts.has_glyphs(font, &symbol)))
            })
            .map(|name| format!("\\{name}"))
            .collect();
        eprintln!("TeX symbols without a glyph: {missing:?}");
        // The TeX symbol face covers the whole table.
        assert!(missing.is_empty(), "{missing:?}");
    }
}
