//! Where each letter of a line goes.

use super::font::PlaneFont;
use runmat_types::plane::{Text, TextAnchor as Anchor};

/// The layout and every export give a character this share of the text height; a line whose letters
/// run wider condenses to it.
pub const CHARACTER_WIDTH: f64 = 0.6;

/// One line of text in a drawing, in millimeters with y up.
#[derive(Clone, Debug, PartialEq)]
pub struct Line<'a> {
    pub text: &'a str,
    /// Text height (the font's em).
    pub size: f64,
    pub anchor: Anchor,
    /// Degrees, counter-clockwise about the anchor.
    pub rotation: f64,
    /// Seen through the board: letters reflect across the vertical through the anchor, then turn.
    pub mirrored: bool,
}

impl<'a> From<&'a Text> for Line<'a> {
    fn from(t: &'a Text) -> Self {
        Self {
            text: &t.text,
            size: t.size,
            anchor: t.anchor,
            rotation: t.rotation,
            mirrored: t.mirrored,
        }
    }
}

/// Text draws in letters while its capitals stand at least this many device pixels tall; text that
/// is first to go needs a little more.
pub fn legible(size: f64, scale: f64, lod: u8) -> bool {
    const CAPITALS: f64 = 0.72;
    size * scale * CAPITALS >= if lod == 0 { 3.5 } else { 3.0 }
}

/// The corners of the bar that stands for a line too small to read, relative to its anchor: as wide
/// as the layout's characters, where the letters' ink would be.
pub fn bar(line: &Line) -> [[f64; 2]; 4] {
    let run = line.text.encode_utf16().count() as f64 * line.size * CHARACTER_WIDTH;
    let left = match line.anchor {
        Anchor::Start => 0.0,
        Anchor::Middle => -run / 2.0,
        Anchor::End => -run,
    };
    let (sin, cos) = line.rotation.to_radians().sin_cos();
    let flip = if line.mirrored { -1.0 } else { 1.0 };
    let (low, high) = (line.size * 0.1, line.size * 0.55);
    [
        [left, low],
        [left + run, low],
        [left + run, high],
        [left, high],
    ]
    .map(|[u, v]| [cos * flip * u - sin * v, sin * flip * u + cos * v])
}

/// A letter's slot in the font and the map from its outline (ems) to the drawing, relative to the
/// line's anchor: `x = axes[0]·u + axes[2]·v + at[0]`, `y = axes[1]·u + axes[3]·v + at[1]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placed {
    pub slot: u16,
    pub axes: [f64; 4],
    pub at: [f64; 2],
}

/// The letters of `line`, spaces left out. `None` when the font lacks one of its letters: the host
/// draws such a line whole, with the system's fonts.
pub fn place(font: &mut PlaneFont, line: &Line) -> Option<Vec<Placed>> {
    let mut pens = Vec::new();
    let mut run = 0.0_f64;
    let mut before = None;
    for c in line.text.chars() {
        let slot = font.slot(c)?;
        if let Some(before) = before {
            run += f64::from(font.kern(before, slot));
        }
        pens.push((slot, run));
        run += f64::from(font.glyph(slot).advance);
        before = Some(slot);
    }
    // Characters count as UTF-16 units, as the layouts and exports count them.
    let limit = line.text.encode_utf16().count() as f64 * CHARACTER_WIDTH;
    let squeeze = if run > limit { limit / run } else { 1.0 };
    let shift = match line.anchor {
        Anchor::Start => 0.0,
        Anchor::Middle => run / 2.0,
        Anchor::End => run,
    };
    let (sin, cos) = line.rotation.to_radians().sin_cos();
    let flip = if line.mirrored { -1.0 } else { 1.0 };
    let across = [
        cos * flip * squeeze * line.size,
        sin * flip * squeeze * line.size,
    ];
    let up = [-sin * line.size, cos * line.size];
    let letters = pens
        .into_iter()
        .filter(|(slot, _)| font.glyph(*slot).curve_count > 0);
    Some(
        letters
            .map(|(slot, pen)| Placed {
                slot,
                axes: [across[0], across[1], up[0], up[1]],
                at: across.map(|v| v * (pen - shift)),
            })
            .collect(),
    )
}
