//! How each style of item is drawn: its fill, its line, and their colors.

use runmat_types::plane::Item;
use std::collections::HashMap;

/// Red, green, blue and opacity, 0 to 1.
pub type Color = [f32; 4];

/// `#rrggbb` or `#rrggbbaa`; mid gray for anything else.
pub fn hex(text: &str) -> Color {
    let part = |i: usize| {
        let digits = text.get(i * 2 + 1..i * 2 + 3)?;
        Some(f32::from(u8::from_str_radix(digits, 16).ok()?) / 255.0)
    };
    match [part(0), part(1), part(2)] {
        [Some(r), Some(g), Some(b)] => [r, g, b, part(3).unwrap_or(1.0)],
        _ => [0.5, 0.5, 0.5, 1.0],
    }
}

pub fn fade(color: Color, by: f32) -> Color {
    [color[0], color[1], color[2], color[3] * by]
}

pub const SELECTED: &str = "#fa731f";
pub const HOVER: &str = "#6ec7ff";
pub const STAGED: &str = "#8c6bf5";
pub const PREVIEW: &str = "#e89814";
pub const FINDING_ERROR: &str = "#ff3b30";
pub const FINDING_WARNING: &str = "#ffb020";
const FINDING_GAP: &str = "#22c3ee";

/// The board's field is dark in both themes, so copper colors read.
pub const BOARD_BACKGROUND: &str = "#0c0e12";
pub const BOARD_GRID: &str = "#ffffff17";
const INK: &str = "#e6e6e6";
const MUTED: &str = "#9aa0aa";
const SILK_TOP: &str = "#f0f0f0";
const SILK_BOTTOM: &str = "#e0a0ff";
const COPPER_INNER: [&str; 6] = [
    "#d6a62a", "#3fbf5f", "#c25bc9", "#e0862b", "#3fc4bc", "#9aa62b",
];

/// An item's fill and line. A width is in millimeters.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Paint {
    pub fill: Option<Color>,
    pub line: Option<Color>,
    pub width: f64,
    /// Drawn and left out in turn, in millimeters: two of each.
    pub dash: Option<[f32; 4]>,
}

/// A layer's color: copper by its place in the stack, whatever the draw order.
pub fn layer_color(name: &str, colors: &HashMap<String, String>) -> Color {
    if let Some(set) = colors.get(name) {
        return hex(set);
    }
    let copper = name.to_ascii_lowercase().ends_with(".cu");
    hex(match name {
        _ if !copper => "#9aa4b2",
        _ if name.starts_with("F.") => "#e0302a",
        _ if name.starts_with("B.") => "#2f6fe8",
        _ => {
            let digits: String = name.chars().filter(char::is_ascii_digit).collect();
            let nth: usize = digits.parse().unwrap_or(1);
            COPPER_INNER[nth.saturating_sub(1) % COPPER_INNER.len()]
        }
    })
}

/// How `item` is drawn on a board, in its layer's own color when `colors` sets one.
pub fn paint(item: &Item, colors: &HashMap<String, String>) -> Paint {
    let mut p = board_paint(item, colors);
    if let Some(set) = colors.get(&item.layer).map(|c| hex(c)) {
        // A see-through fill stays see-through.
        let see_through = p.line.is_some() || item.style == "fill";
        p.fill = p
            .fill
            .map(|_| fade(set, if see_through { 0.122 } else { 1.0 }));
        p.line = p.line.map(|_| set);
    }
    p
}

fn board_paint(item: &Item, colors: &HashMap<String, String>) -> Paint {
    let fill = |color: &str| Paint {
        fill: Some(hex(color)),
        ..Paint::default()
    };
    let line = |color: &str, width: f64| Paint {
        line: Some(hex(color)),
        width: item.width.unwrap_or(width),
        ..Paint::default()
    };
    let fixed = |color: &str, width: f64| Paint {
        line: Some(hex(color)),
        width,
        ..Paint::default()
    };
    let dashed = |p: Paint, [on, off]: [f32; 2]| Paint {
        dash: Some([on, off, on, off]),
        ..p
    };
    let filled = |p: Paint, color: &str| Paint {
        fill: Some(hex(color)),
        ..p
    };
    let bottom = item.layer.starts_with('B');
    let side = |top, under| if bottom { under } else { top };
    let layer = layer_color(&item.layer, colors);
    match item.style.as_str() {
        "outline" => fixed("#d6c84a", 0.25),
        "room" => dashed(filled(fixed("#b06ad8", 0.15), "#b06ad80f"), [1.0, 0.6]),
        "pad" => Paint {
            fill: Some(layer),
            ..Paint::default()
        },
        "padth" => fill("#c9a227"),
        "drill" => fill(BOARD_BACKGROUND),
        "via" => filled(fixed("#777777", 0.04), "#b9b9b9"),
        "track" | "planetrack" => Paint {
            line: Some(layer),
            width: item.width.unwrap_or(0.25),
            ..Paint::default()
        },
        // A light tint, hatched, so tracks and pads read over a pour.
        "fill" => Paint {
            fill: Some(fade(layer, 0.122)),
            ..Paint::default()
        },
        "zone" => Paint {
            line: Some(layer),
            width: 0.08,
            dash: Some([0.8, 0.5, 0.8, 0.5]),
            ..Paint::default()
        },
        "courtyard" => fixed(side("#e0d34a", "#c96bd8"), 0.05),
        "silk" => line(side(SILK_TOP, SILK_BOTTOM), 0.12),
        "silktext" => fill(side(SILK_TOP, SILK_BOTTOM)),
        "fab" => line(MUTED, 0.1),
        "mask" => fill(side("#3aa05e99", "#2f8f9a99")),
        "paste" => fill(side("#b8b8c8cc", "#8f8fb8cc")),
        "keepout" => dashed(filled(fixed("#d24b4b", 0.12), "#d24b4b12"), [0.6, 0.4]),
        "drc" => fixed(FINDING_ERROR, 0.12),
        "drc-warning" => fixed(FINDING_WARNING, 0.12),
        "drcgap" => fixed(FINDING_GAP, 0.05),
        "drcgaptext" => fill(FINDING_GAP),
        "flexregion" => filled(fixed("#d98a1f", 0.12), "#d98a1f1a"),
        "rigidregion" => filled(fixed("#5f8f5f", 0.12), "#5f8f5f14"),
        "bendstrip" => filled(fixed("#2f8fd8", 0.04), "#2f8fd82e"),
        "bendclear" => dashed(fixed("#2f8fd8", 0.05), [0.4, 0.3]),
        "bendarrow" => fixed("#2f8fd8", 0.12),
        "bendup" => Paint {
            dash: Some([8.0, 1.5, 1.0, 1.5]),
            ..fixed(INK, 0.18)
        },
        "benddown" => dashed(fixed(INK, 0.18), [3.0, 1.5]),
        "coverwindow" => dashed(fixed("#d98a1f", 0.08), [0.3, 0.2]),
        "stiffener" => filled(fixed("#8a7fc0", 0.1), "#8a7fc024"),
        "tape" => dashed(filled(fixed("#8a7fc0", 0.08), "#8a7fc012"), [0.6, 0.3]),
        "ratsnest" => fixed("#d0d0d0", 0.05),
        "dimline" => fixed("#2f8fd8", 0.08),
        "dimension" => fill("#2f8fd8"),
        "preview" => dashed(fixed(SELECTED, 0.15), [0.6, 0.4]),
        "enclosure" => filled(fixed("#d6c84a", 0.2), "#d6c84a1f"),
        "muted" => fill(MUTED),
        _ => fill(INK),
    }
}
