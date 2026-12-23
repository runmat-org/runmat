//! Separable image resampling shared by `imresize` and
//! `augmentedImageDatastore`.
//!
//! Each output sample `x` (1-based) maps to the input coordinate
//! `u = x/scale + (1 - 1/scale)/2`. Its value is a weighted sum of the
//! input samples within the kernel's support around `u`. When shrinking
//! with antialiasing, the kernel is stretched by `1/scale` and scaled by
//! `scale`, so it also acts as a low-pass filter. Indices outside the image
//! are mirrored (`1..n, n..1`), and each output's weights are normalized to
//! sum to one.
//!
//! Kernels: nearest (box of width 1), bilinear (triangle of width 2) and
//! bicubic (Keys' cubic convolution with a = -0.5, width 4).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Method {
    Nearest,
    Bilinear,
    Bicubic,
}

impl Method {
    pub(crate) fn parse(text: &str) -> Option<Self> {
        match text.to_ascii_lowercase().as_str() {
            "nearest" => Some(Self::Nearest),
            "bilinear" => Some(Self::Bilinear),
            "bicubic" => Some(Self::Bicubic),
            _ => None,
        }
    }

    fn width(self) -> f64 {
        match self {
            Self::Nearest => 1.0,
            Self::Bilinear => 2.0,
            Self::Bicubic => 4.0,
        }
    }

    fn kernel(self, x: f64) -> f64 {
        let a = x.abs();
        match self {
            // Half-open box so that a sample exactly between two inputs
            // takes one of them, not both.
            Self::Nearest => {
                if (-0.5..0.5).contains(&x) {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Bilinear => (1.0 - a).max(0.0),
            Self::Bicubic => {
                if a <= 1.0 {
                    1.5 * a * a * a - 2.5 * a * a + 1.0
                } else if a <= 2.0 {
                    -0.5 * a * a * a + 2.5 * a * a - 4.0 * a + 2.0
                } else {
                    0.0
                }
            }
        }
    }
}

/// Weights and 0-based source indices of each output sample along one axis.
pub(crate) fn contributions(
    input: usize,
    output: usize,
    scale: f64,
    method: Method,
    antialias: bool,
) -> Vec<Vec<(usize, f64)>> {
    let shrink = antialias && scale < 1.0;
    let kernel_width = if shrink {
        method.width() / scale
    } else {
        method.width()
    };
    let n = input as i64;
    let period = 2 * n;
    (1..=output)
        .map(|x| {
            let u = x as f64 / scale + 0.5 * (1.0 - 1.0 / scale);
            let left = (u - kernel_width / 2.0).floor() as i64;
            let taps = kernel_width.ceil() as i64 + 2;
            let mut weights: Vec<(usize, f64)> = Vec::with_capacity(taps as usize);
            for p in 0..taps {
                let j = left + p;
                let distance = u - j as f64;
                let weight = if shrink {
                    scale * method.kernel(scale * distance)
                } else {
                    method.kernel(distance)
                };
                if weight == 0.0 {
                    continue;
                }
                // Mirror out-of-range indices: 1..n, n..1, repeated.
                let k = (j - 1).rem_euclid(period);
                let index = if k < n { k } else { period - 1 - k } as usize;
                match weights.iter_mut().find(|(source, _)| *source == index) {
                    Some((_, total)) => *total += weight,
                    None => weights.push((index, weight)),
                }
            }
            let total: f64 = weights.iter().map(|(_, w)| w).sum();
            if total != 0.0 {
                for (_, weight) in weights.iter_mut() {
                    *weight /= total;
                }
            }
            weights
        })
        .collect()
}

/// One resampling request: an `h`-by-`w`-by-`c` column-major image to
/// `oh`-by-`ow`, with the scale factor of each axis.
pub(crate) struct Resize {
    pub(crate) input: [usize; 3],
    pub(crate) output: [usize; 2],
    pub(crate) scale: [f64; 2],
    pub(crate) method: Method,
    pub(crate) antialias: bool,
}

impl Resize {
    /// The resampled image. The axis with the smaller scale factor is
    /// resampled first, which keeps the intermediate image small when
    /// shrinking.
    pub(crate) fn apply(&self, values: &[f64]) -> Vec<f64> {
        let [h, w, c] = self.input;
        let [oh, ow] = self.output;
        let rows = contributions(h, oh, self.scale[0], self.method, self.antialias);
        let cols = contributions(w, ow, self.scale[1], self.method, self.antialias);
        if self.scale[1] < self.scale[0] {
            let narrow = resample_cols(values, h, w, c, &cols);
            resample_rows(&narrow, h, ow, c, &rows)
        } else {
            let short = resample_rows(values, h, w, c, &rows);
            resample_cols(&short, oh, w, c, &cols)
        }
    }
}

fn resample_rows(
    values: &[f64],
    h: usize,
    w: usize,
    c: usize,
    rows: &[Vec<(usize, f64)>],
) -> Vec<f64> {
    let oh = rows.len();
    let mut out = vec![0.0; oh * w * c];
    for k in 0..c {
        for j in 0..w {
            let column = &values[j * h + k * h * w..][..h];
            for (i, taps) in rows.iter().enumerate() {
                out[i + j * oh + k * oh * w] =
                    taps.iter().map(|(src, weight)| column[*src] * weight).sum();
            }
        }
    }
    out
}

fn resample_cols(
    values: &[f64],
    h: usize,
    w: usize,
    c: usize,
    cols: &[Vec<(usize, f64)>],
) -> Vec<f64> {
    let ow = cols.len();
    let mut out = vec![0.0; h * ow * c];
    for k in 0..c {
        for (j, taps) in cols.iter().enumerate() {
            for i in 0..h {
                out[i + j * h + k * h * ow] = taps
                    .iter()
                    .map(|(src, weight)| values[i + src * h + k * h * w] * weight)
                    .sum();
            }
        }
    }
    out
}

#[cfg(test)]
mod tests;
