//! Draws a frame on the processor, for a machine with no usable graphics card (`cpu_reference`).
//!
//! It paints the same draws from the same shapes. Edges are added up as signed areas per pixel, then
//! summed along each row, so every pixel gets the share of it that is covered.

use super::batch::{Batches, Capsule, Run};
use super::frame::{Draw, Frame, Place, Plane, Shapes, Source};
use super::text::coverage::{FLATNESS, MAX_CHORDS};
use super::text::picture::{Picture, Placed};

/// Pixels to a block: a block no edge touches is filled or skipped whole.
const BLOCK: usize = 16;

/// Edges of the shapes of one draw.
struct Sheet {
    width: usize,
    height: usize,
    areas: Vec<f32>,
    /// The most any one line covers each pixel.
    lines: Vec<f32>,
    touched: Vec<bool>,
    rows: std::ops::Range<usize>,
}

/// Paints frames into red, green, blue and opacity bytes.
#[derive(Default)]
pub struct CpuPainter {
    sheet: Option<Sheet>,
    pixels: Vec<u8>,
}

impl CpuPainter {
    pub fn paint(&mut self, plane: &Plane, frame: &Frame, size: [u32; 2]) -> &[u8] {
        let [w, h] = size.map(|v| v as usize);
        let back = frame.background.map(|v| (v * 255.0).round() as u8);
        self.pixels.clear();
        self.pixels.extend((0..w * h).flat_map(|_| back));
        let fits = |s: &Sheet| (s.width, s.height) == (w, h);
        let mut sheet = self.sheet.take().filter(fits).unwrap_or(Sheet::new(w, h));
        for draw in &frame.draws {
            if let Some((text, placed)) = &draw.picture {
                if let Some(picture) = plane.pictures.get(text) {
                    ink(&mut self.pixels, [w, h], picture, placed, draw.color);
                }
                continue;
            }
            let shapes = match draw.source {
                Source::Raised => &plane.raised,
                _ => &plane.drawing,
            };
            sheet.shapes(plane, shapes, frame, draw);
            sheet.pour(&mut self.pixels, draw, frame.hatch);
        }
        self.sheet = Some(sheet);
        &self.pixels
    }
}

fn on_view(place: &Place, at: [f32; 2]) -> [f32; 2] {
    [
        place.at[0] + at[0] * place.scale,
        place.at[1] - at[1] * place.up * place.scale,
    ]
}

/// Colors the pixels under a line the host drew.
fn ink(pixels: &mut [u8], [w, h]: [usize; 2], picture: &Picture, placed: &Placed, color: [f32; 4]) {
    let [a, b, c, d] = placed.axes;
    let turn = a * d - b * c;
    if turn == 0.0 {
        return;
    }
    let [left, low, right, high] = super::gpu::bounds(picture);
    let corners = [[left, low], [right, low], [left, high], [right, high]]
        .map(|[u, v]| [placed.at[0] + a * u + c * v, placed.at[1] + b * u + d * v]);
    let span = |k: usize, end: usize| {
        let low = corners.iter().map(|p| p[k]).fold(f32::MAX, f32::min);
        let high = corners.iter().map(|p| p[k]).fold(f32::MIN, f32::max);
        low.floor().max(0.0) as usize..(high.ceil().max(0.0) as usize).min(end)
    };
    let at = |x: i64, y: i64| {
        let inside = x >= 0 && y >= 0 && x < picture.width.into() && y < picture.height.into();
        let place = (y * i64::from(picture.width) + x) as usize;
        if inside {
            f32::from(picture.ink[place]) / 255.0
        } else {
            0.0
        }
    };
    for y in span(1, h) {
        for x in span(0, w) {
            let p = [x as f32 + 0.5 - placed.at[0], y as f32 + 0.5 - placed.at[1]];
            let u = (d * p[0] - c * p[1]) / turn + picture.origin[0] - 0.5;
            let v = picture.origin[1] - (a * p[1] - b * p[0]) / turn - 0.5;
            let (i, j) = (u.floor(), v.floor());
            let (s, t) = (u - i, v - j);
            let row = |j: i64| at(i as i64, j) * (1.0 - s) + at(i as i64 + 1, j) * s;
            let share = (row(j as i64) * (1.0 - t) + row(j as i64 + 1) * t) * color[3];
            for k in 0..3 {
                let pixel = &mut pixels[(y * w + x) * 4 + k];
                let under = f32::from(*pixel);
                *pixel = (under + (color[k] * 255.0 - under) * share + 0.5) as u8;
            }
        }
    }
}

impl Sheet {
    fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            areas: vec![0.0; (width + 2) * height],
            lines: vec![0.0; width * height],
            touched: vec![false; (width / BLOCK + 1) * height],
            rows: height..0,
        }
    }

    fn shapes(&mut self, plane: &Plane, shapes: &Batches, frame: &Frame, draw: &Draw) {
        // Runs of neighboring tiles are joined, so each shape names its own tile.
        for Run { range, .. } in &draw.runs {
            let range = range.start as usize..range.end as usize;
            match draw.shapes {
                Shapes::Fill | Shapes::Hatch => {
                    for corners in shapes.corners[range].chunks_exact(3) {
                        let place = &frame.places[corners[0].tile as usize];
                        self.ring(&[0, 1, 2].map(|i| on_view(place, corners[i].at)));
                    }
                }
                Shapes::Line | Shapes::Rim => {
                    let from = match draw.source {
                        Source::Screen => &frame.screen,
                        _ => &shapes.capsules,
                    };
                    for capsule in &from[range] {
                        self.capsule(capsule, &frame.places[capsule.tile as usize], draw);
                    }
                }
                Shapes::Picture => {}
                Shapes::Letters => {
                    for letter in &shapes.letters[range] {
                        let place = &frame.places[letter.tile as usize];
                        let first = letter.curves[0] as usize;
                        let count = letter.curves[1] as usize;
                        let curves = &plane.font.curves()[first..first + count];
                        self.letter(letter, curves, place);
                    }
                }
            }
        }
    }

    fn letter(&mut self, letter: &super::batch::Letter, curves: &[[[f32; 2]; 3]], place: &Place) {
        let [a, b, c, d] = letter.axes.map(|v| v * place.scale);
        let mut at = on_view(place, letter.at);
        if b.abs() < 1e-3 * a.abs() {
            at[1] = at[1].round();
        } else if a.abs() < 1e-3 * b.abs() {
            at[0] = at[0].round();
        }
        let map = |p: [f32; 2]| [at[0] + a * p[0] + c * p[1], at[1] - b * p[0] - d * p[1]];
        // Turned or mirrored, the outline still runs one way.
        let flip = a * d - b * c < 0.0;
        for curve in curves {
            let [p, q, r] = curve.map(map);
            let bend = (p[0] - 2.0 * q[0] + r[0]).hypot(p[1] - 2.0 * q[1] + r[1]) / 4.0;
            let chords = (bend / FLATNESS).sqrt().ceil().clamp(1.0, MAX_CHORDS);
            let mut from = p;
            for k in 1..=chords as u32 {
                let t = k as f32 / chords;
                let s = 1.0 - t;
                let to = [0, 1].map(|i| s * s * p[i] + 2.0 * s * t * q[i] + t * t * r[i]);
                if flip {
                    self.edge(to, from);
                } else {
                    self.edge(from, to);
                }
                from = to;
            }
        }
    }

    fn capsule(&mut self, shape: &Capsule, place: &Place, draw: &Draw) {
        let [a, b] = [shape.a, shape.b].map(|p| on_view(place, p));
        let radius = shape.radius * place.scale;
        if draw.shapes == Shapes::Rim {
            self.line(a, a, radius, draw.half);
            return;
        }
        let half = draw.half + radius;
        let way = [b[0] - a[0], b[1] - a[1]];
        let long = way[0].hypot(way[1]);
        let Some(dash) = draw.dash.filter(|_| long > 0.0) else {
            self.line(a, b, 0.0, half);
            return;
        };
        let period: f32 = dash.iter().sum();
        let start = shape.start * place.scale;
        let mut at = (start / period).floor() * period - start;
        while period > 0.0 && at < long {
            for (from, to) in [
                (at, at + dash[0]),
                (at + dash[0] + dash[1], at + dash[0] + dash[1] + dash[2]),
            ] {
                let (from, to) = (from.max(0.0), to.min(long));
                if from < to {
                    let p = |t: f32| [a[0] + way[0] / long * t, a[1] + way[1] / long * t];
                    self.line(p(from), p(to), 0.0, half);
                }
            }
            at += period;
        }
    }

    /// A line with round ends, or the rim of a circle of radius `rim`. Each pixel keeps the most any
    /// line covers it, so lines that cross or meet draw as one shape.
    fn line(&mut self, a: [f32; 2], b: [f32; 2], rim: f32, half: f32) {
        let reach = half + rim + 0.5;
        let way = [b[0] - a[0], b[1] - a[1]];
        let long = way[0] * way[0] + way[1] * way[1];
        let (top, end) = (a[1].min(b[1]) - reach, a[1].max(b[1]) + reach);
        if end <= 0.0 || top >= self.height as f32 {
            return;
        }
        let rows = top.max(0.0) as usize..(end.ceil() as usize).min(self.height);
        for row in rows.clone() {
            let y = row as f32 + 0.5 - a[1];
            // The stretch of the line within reach of this row.
            let (mut t0, mut t1) = (0.0_f32, 1.0_f32);
            if way[1].abs() > 1e-6 {
                let (p, q) = ((y - reach) / way[1], (y + reach) / way[1]);
                (t0, t1) = (t0.max(p.min(q)), t1.min(p.max(q)));
            }
            if t0 > t1 {
                continue;
            }
            let (p, q) = (a[0] + way[0] * t0, a[0] + way[0] * t1);
            let left = (p.min(q) - reach).max(0.0) as usize;
            let right = ((p.max(q) + reach).ceil().max(0.0) as usize).min(self.width);
            if left >= right {
                continue;
            }
            let blocks = row * (self.width / BLOCK + 1);
            for block in left / BLOCK..=(right - 1) / BLOCK {
                self.touched[blocks + block] = true;
            }
            for x in left..right {
                let p = [x as f32 + 0.5 - a[0], y];
                let t = if long > 0.0 {
                    ((p[0] * way[0] + p[1] * way[1]) / long).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let off = [p[0] - way[0] * t, p[1] - way[1] * t];
                let from = (off[0] * off[0] + off[1] * off[1]).sqrt();
                let share = (half + 0.5 - (from - rim).abs()).clamp(0.0, 1.0);
                let held = &mut self.lines[row * self.width + x];
                *held = held.max(share);
            }
        }
        self.rows.start = self.rows.start.min(rows.start);
        self.rows.end = self.rows.end.max(rows.end);
    }

    /// A convex ring, whichever way it runs.
    fn ring(&mut self, ring: &[[f32; 2]; 3]) {
        let [a, b, c] = ring;
        let turn = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        let order = if turn > 0.0 { [a, b, c] } else { [a, c, b] };
        for k in 0..3 {
            self.edge(*order[k], *order[(k + 1) % 3]);
        }
    }

    /// Adds the area to the right of an edge: more where it climbs the view, less where it falls.
    fn edge(&mut self, a: [f32; 2], b: [f32; 2]) {
        let (sign, top, end) = if a[1] < b[1] {
            (-1.0, a, b)
        } else {
            (1.0, b, a)
        };
        let (y0, y1) = (top[1].max(0.0), end[1].min(self.height as f32));
        if y0 >= y1 {
            return;
        }
        let slope = (end[0] - top[0]) / (end[1] - top[1]);
        let wide = self.width as f32;
        let mut y = y0;
        let mut x = top[0] + (y0 - top[1]) * slope;
        let rows = y0 as usize..(y1.ceil() as usize).min(self.height);
        self.rows.start = self.rows.start.min(rows.start);
        self.rows.end = self.rows.end.max(rows.end);
        for row in rows {
            let next = ((row + 1) as f32).min(y1);
            let rise = (next - y) * sign;
            let x_next = x + (next - y) * slope;
            let (left, right) = if x < x_next { (x, x_next) } else { (x_next, x) };
            (x, y) = (x_next, next);
            let line = row * (self.width + 2);
            // The stretch left of the picture covers the whole row; the one right of it covers nothing.
            let mut rise = rise;
            if right > left {
                let per = rise / (right - left);
                let before = per * (right.min(0.0) - left).max(0.0);
                if before != 0.0 {
                    self.areas[line] += before;
                    self.touched[row * (self.width / BLOCK + 1)] = true;
                }
                rise = per * (right.min(wide) - left.max(0.0)).max(0.0);
                if rise == 0.0 {
                    continue;
                }
            }
            let (left, right) = (left.clamp(0.0, wide), right.clamp(0.0, wide));
            let first = left as usize;
            let last = right as usize;
            let blocks = row * (self.width / BLOCK + 1);
            for block in first / BLOCK..=((last + 1) / BLOCK).min(self.width / BLOCK) {
                self.touched[blocks + block] = true;
            }
            if first == last {
                let inside = 1.0 - ((left + right) / 2.0 - first as f32);
                self.areas[line + first] += rise * inside;
                self.areas[line + first + 1] += rise * (1.0 - inside);
                continue;
            }
            // The share of the edge left of each pixel boundary, summed and differenced.
            let per = rise / (right - left);
            let mut before = 0.0;
            let mut carried = 0.0;
            for pixel in first..=last {
                let from = left.max(pixel as f32);
                let to = right.min((pixel + 1) as f32);
                let part = per * (to - from).max(0.0);
                let inside = 1.0 - ((from + to) / 2.0 - pixel as f32);
                let covered = before + part * inside;
                self.areas[line + pixel] += covered - carried;
                carried = covered;
                before += part;
            }
            self.areas[line + last + 1] += before - carried;
        }
    }

    /// Colors what the edges enclose and clears them.
    fn pour(&mut self, pixels: &mut [u8], draw: &Draw, hatch: [f32; 2]) {
        let [r, g, b, alpha] = draw.color;
        let color = [r, g, b].map(|v| v * 255.0);
        let hatched = draw.shapes == Shapes::Hatch;
        let blocks = self.width / BLOCK + 1;
        for row in self.rows.clone() {
            let line = row * (self.width + 2);
            let mut sum = 0.0_f32;
            for block in 0..blocks {
                let touched = std::mem::take(&mut self.touched[row * blocks + block]);
                let from = block * BLOCK;
                let to = (from + BLOCK).min(self.width);
                if !touched && sum < 1e-3 {
                    continue;
                }
                for x in from..to {
                    if touched {
                        sum += std::mem::take(&mut self.areas[line + x]);
                    }
                    let mut share = sum;
                    if touched {
                        share = share.max(std::mem::take(&mut self.lines[row * self.width + x]));
                    }
                    share = share.clamp(0.0, 1.0) * alpha;
                    if hatched {
                        let step = x as i64 - hatch[0] as i64 + row as i64 - hatch[1] as i64 + 1;
                        share *= [0.914, 0.25, 0.0, 0.0, 0.0, 0.25][step.rem_euclid(6) as usize];
                    }
                    if share < 1e-3 {
                        continue;
                    }
                    let at = (row * self.width + x) * 4;
                    for k in 0..3 {
                        let under = f32::from(pixels[at + k]);
                        pixels[at + k] = (under + (color[k] - under) * share + 0.5) as u8;
                    }
                }
            }
            self.areas[line + self.width] = 0.0;
            self.areas[line + self.width + 1] = 0.0;
        }
        self.rows = self.height..0;
    }
}
