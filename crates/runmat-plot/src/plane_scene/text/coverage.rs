//! How much of a pixel a letter covers: the shader's sum, on the CPU.

use super::font::Curve;

/// The farthest a drawn chord may stray from its curve, in device pixels.
pub const FLATNESS: f32 = 0.02;
/// The most chords one curve is cut into.
pub const MAX_CHORDS: f32 = 16.0;

/// The share of the unit square at the origin that lies inside `outline` (device pixels, y up,
/// nonzero winding). Each chord adds the area to its right, signed by whether it runs up or down.
pub fn pixel_coverage(outline: impl IntoIterator<Item = Curve>) -> f32 {
    let mut sum = 0.0;
    for [a, b, c] in outline {
        let low = a[1].min(b[1]).min(c[1]);
        let high = a[1].max(b[1]).max(c[1]);
        if high <= 0.0 || low >= 1.0 || a[0].min(b[0]).min(c[0]) >= 1.0 {
            continue;
        }
        let bend = [a[0] - 2.0 * b[0] + c[0], a[1] - 2.0 * b[1] + c[1]];
        let stray = bend[0].hypot(bend[1]) / 4.0;
        let chords = (stray / FLATNESS).sqrt().ceil().clamp(1.0, MAX_CHORDS);
        let mut from = a;
        for k in 1..=chords as u32 {
            let t = k as f32 / chords;
            let s = 1.0 - t;
            let to = [0, 1].map(|i| s * s * a[i] + 2.0 * s * t * b[i] + t * t * c[i]);
            sum += chord(from, to);
            from = to;
        }
    }
    sum.abs().min(1.0)
}

/// The signed area right of the chord inside the unit square.
fn chord(a: [f32; 2], b: [f32; 2]) -> f32 {
    let [low, high] = [a[1].clamp(0.0, 1.0), b[1].clamp(0.0, 1.0)];
    let rise = high - low;
    if rise == 0.0 {
        return 0.0;
    }
    let slope = (b[0] - a[0]) / (b[1] - a[1]);
    let [x0, x1] = [a[0] + (low - a[1]) * slope, a[0] + (high - a[1]) * slope];
    let across = x1 - x0;
    let mean = if across.abs() < 1e-3 {
        (1.0 - (x0 + x1) / 2.0).clamp(0.0, 1.0)
    } else {
        (area_to(x1) - area_to(x0)) / across
    };
    rise * mean
}

/// The integral of `1 - x`, held between 0 and 1, up to `x`.
fn area_to(x: f32) -> f32 {
    if x < 0.0 {
        x
    } else if x < 1.0 {
        x - x * x / 2.0
    } else {
        0.5
    }
}
