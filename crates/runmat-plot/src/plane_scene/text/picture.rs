//! Lines the font has no letters for. The host draws such a line with the system's fonts, level and
//! at the height it has on the view, and the plane places that picture like any other text.

use super::layout::{Line, CHARACTER_WIDTH};
use runmat_types::plane::TextAnchor;

/// A line of text the host is asked for.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Wanted {
    pub text: String,
    /// The em's height in device pixels.
    pub size: f32,
}

/// A line as the host drew it.
#[derive(Clone, Debug)]
pub struct Picture {
    /// The em's height in pixels, as asked for.
    pub size: f32,
    pub width: u32,
    pub height: u32,
    /// Where the line starts on its baseline: pixels from the picture's left and top.
    pub origin: [f32; 2],
    /// How far the line runs, in pixels.
    pub run: f32,
    /// How much of each pixel the letters cover, row by row from the top.
    pub ink: Vec<u8>,
}

/// A picture's place: device pixels, y down, for a step right and a step up in the picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placed {
    pub axes: [f32; 4],
    pub at: [f32; 2],
}

/// The size a line is asked for at `scale` device pixels per millimeter. Past 400 pixels a larger
/// picture gains nothing the eye can see.
pub fn wanted_size(line: &Line, scale: f64) -> f32 {
    (((line.size * scale) * 8.0).round() / 8.0).clamp(1.0, 400.0) as f32
}

/// Places a picture with the line's anchor at `at` device pixels.
pub fn place(picture: &Picture, line: &Line, at: [f32; 2], scale: f64) -> Placed {
    let em = (line.size * scale) as f32;
    let grown = em / picture.size;
    // At the size it was asked for, a pixel of the picture is a pixel of the view.
    let grown = if (grown - 1.0).abs() < 0.02 {
        1.0
    } else {
        grown
    };
    let limit = line.text.encode_utf16().count() as f32 * CHARACTER_WIDTH as f32 * em;
    let run = picture.run * grown;
    let squeeze = if run > limit { limit / run } else { 1.0 };
    let shift = match line.anchor {
        TextAnchor::Start => 0.0,
        TextAnchor::Middle => run * squeeze / 2.0,
        TextAnchor::End => run * squeeze,
    };
    let (sin, cos) = line.rotation.to_radians().sin_cos();
    let (sin, cos) = (sin as f32, cos as f32);
    let flip = if line.mirrored { -1.0 } else { 1.0 };
    let along = [cos * flip, -sin * flip];
    let mut at = [at[0] - along[0] * shift, at[1] - along[1] * shift];
    if sin.abs() < 1e-3 || cos.abs() < 1e-3 {
        at = at.map(f32::round);
    }
    Placed {
        axes: [
            along[0] * grown * squeeze,
            along[1] * grown * squeeze,
            -sin * grown,
            -cos * grown,
        ],
        at,
    }
}
