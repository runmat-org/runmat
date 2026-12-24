//! Adds up how much of each pixel one draw covers, then colors the pixels once.
//!
//! Edges are added up as signed areas per pixel, then summed along each row, so every pixel gets the
//! share of it that is covered.

use super::outline::Outlines;
use crate::plane_scene::batch::{Capsule, Letter, Run};
use crate::plane_scene::buffers::Buffers;
use crate::plane_scene::frame::{Draw, Frame, Place, Shapes, Source};
use crate::plane_scene::plane::Plane;
use crate::plane_scene::text::coverage::{FLATNESS, MAX_CHORDS};
use crate::plane_scene::text::picture::{Picture, Placed};

/// Pixels to a block: a block no shape touches is filled or skipped whole.
const BLOCK: usize = 16;

/// A picture's pixels, where in it the sheet's corner goes, and how many pixels it is across.
pub(super) type Out<'a> = (&'a mut [u32], [usize; 2], usize);

/// How much of each pixel the shapes of one draw cover. All zero between draws.
#[derive(Default)]
pub(super) struct Sheet {
    width: usize,
    height: usize,
    areas: Vec<f32>,
    /// The most any one line covers each pixel.
    lines: Vec<f32>,
    touched: Vec<bool>,
    rows: std::ops::Range<usize>,
}

// `f32::min` and `f32::max` are library calls in the browser build, too slow for every pixel.
fn least(a: f32, b: f32) -> f32 {
    if a < b {
        a
    } else {
        b
    }
}

fn most(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else {
        b
    }
}

/// A color as one opaque pixel's bytes.
pub(super) fn packed(color: [f32; 4]) -> u32 {
    let [r, g, b, _] = color.map(|v| (v * 255.0).round() as u8);
    u32::from_ne_bytes([r, g, b, 255])
}

/// `over` on `under`, covering a share of it from 0 to 1.
pub(super) fn mix(under: u32, over: u32, share: f32) -> u32 {
    blend(under, over, (share * 256.0 + 0.5) as u32)
}

/// The same with the share in 256ths. Two channels are worked out in one multiplication.
pub(super) fn blend(under: u32, over: u32, share: u32) -> u32 {
    const PAIR: u32 = 0x00ff_00ff;
    const HALF: u32 = 0x0080_0080;
    let rest = 256 - share;
    let one = (under & PAIR) * rest + (over & PAIR) * share + HALF;
    let two = ((under >> 8) & PAIR) * rest + ((over >> 8) & PAIR) * share + HALF;
    ((one >> 8) & PAIR) | (two & !PAIR)
}

fn on_view(place: &Place, at: [f32; 2]) -> [f32; 2] {
    [
        place.at[0] + at[0] * place.scale,
        place.at[1] - at[1] * place.up * place.scale,
    ]
}

/// Colors the pixels under a line the host drew.
pub(super) fn ink(
    (pixels, corner, wide): Out,
    [w, h]: [usize; 2],
    picture: &Picture,
    placed: &Placed,
    color: [f32; 4],
) {
    let [a, b, c, d] = placed.axes;
    let turn = a * d - b * c;
    if turn == 0.0 {
        return;
    }
    let [left, low, right, high] = super::super::gpu::bounds(picture);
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
    let paint = packed(color);
    for y in span(1, h) {
        for x in span(0, w) {
            let p = [x as f32 + 0.5 - placed.at[0], y as f32 + 0.5 - placed.at[1]];
            let u = (d * p[0] - c * p[1]) / turn + picture.origin[0] - 0.5;
            let v = picture.origin[1] - (a * p[1] - b * p[0]) / turn - 0.5;
            let (i, j) = (u.floor(), v.floor());
            let (s, t) = (u - i, v - j);
            let row = |j: i64| at(i as i64, j) * (1.0 - s) + at(i as i64 + 1, j) * s;
            let share = (row(j as i64) * (1.0 - t) + row(j as i64 + 1) * t) * color[3];
            let pixel = &mut pixels[(corner[1] + y) * wide + corner[0] + x];
            *pixel = mix(*pixel, paint, share);
        }
    }
}

impl Sheet {
    /// Takes a new size. The sheet is all zero between draws, so only its length changes.
    pub fn fit(&mut self, [width, height]: [usize; 2]) {
        (self.width, self.height) = (width, height);
        let grow = |v: &mut Vec<f32>, size: usize| v.resize(v.len().max(size), 0.0);
        grow(&mut self.areas, (width + 2) * height);
        grow(&mut self.lines, width * height);
        let blocks = (width / BLOCK + 1) * height;
        self.touched.resize(self.touched.len().max(blocks), false);
        self.rows = height..0;
    }

    pub fn shapes(
        &mut self,
        plane: &Plane,
        (shapes, outlines): (&Buffers, &Outlines),
        frame: &Frame,
        draw: &Draw,
    ) {
        // Runs of neighboring tiles are joined, so each shape names its own tile.
        for Run { range, .. } in &draw.runs {
            match draw.shapes {
                Shapes::Fill | Shapes::Hatch => {
                    for edge in outlines.of(range) {
                        let place = &frame.places[edge.tile as usize];
                        let [a, b] = [edge.a, edge.b].map(|p| on_view(place, p));
                        self.edge(a, b, edge.times);
                    }
                }
                Shapes::Line | Shapes::Rim => {
                    let from = match draw.source {
                        Source::Screen => &frame.screen,
                        _ => &shapes.capsules.all,
                    };
                    for capsule in &from[range.start as usize..range.end as usize] {
                        self.capsule(capsule, &frame.places[capsule.tile as usize], draw);
                    }
                }
                Shapes::Picture => {}
                Shapes::Letters => {
                    for letter in &shapes.letters.all[range.start as usize..range.end as usize] {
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

    fn letter(&mut self, letter: &Letter, curves: &[[[f32; 2]; 3]], place: &Place) {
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
                    self.edge(to, from, 1.0);
                } else {
                    self.edge(from, to, 1.0);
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
                let (from, to) = (most(from, 0.0), least(to, long));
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
        let (top, end) = (least(a[1], b[1]) - reach, most(a[1], b[1]) + reach);
        let (left, right) = (least(a[0], b[0]) - reach, most(a[0], b[0]) + reach);
        let (wide, high) = (self.width as f32, self.height as f32);
        if end <= 0.0 || top >= high || right <= 0.0 || left >= wide {
            return;
        }
        let rows = most(top, 0.0) as usize..(end.ceil() as usize).min(self.height);
        // Every pixel whose middle is within this of the line is covered whole.
        let whole = if rim > 0.0 { 0.0 } else { half - 0.5 };
        for row in rows.clone() {
            let y = row as f32 + 0.5 - a[1];
            let Some([from, to]) = across(way, long, y, reach) else {
                continue;
            };
            let first = most(a[0] + from - 0.5, 0.0) as usize;
            let last = (most(a[0] + to + 0.5, 0.0) as usize).min(self.width);
            if first >= last {
                continue;
            }
            let inner = Some(whole).filter(|w| *w > 0.0);
            let inner = inner.and_then(|whole| across(way, long, y, whole));
            let (mut from, mut to) = (last, last);
            if let Some([p, q]) = inner {
                from = (most((a[0] + p - 0.5).ceil(), 0.0) as usize).clamp(first, last);
                to = (most((a[0] + q + 0.5).floor(), 0.0) as usize).clamp(from, last);
            }
            let blocks = row * (self.width / BLOCK + 1);
            self.touched[blocks + first / BLOCK..=blocks + (last - 1) / BLOCK].fill(true);
            let held = &mut self.lines[row * self.width..][..self.width];
            held[from..to].fill(1.0);
            for x in (first..from).chain(to..last) {
                let p = [x as f32 + 0.5 - a[0], y];
                let t = if long > 0.0 {
                    ((p[0] * way[0] + p[1] * way[1]) / long).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let off = [p[0] - way[0] * t, p[1] - way[1] * t];
                let from = (off[0] * off[0] + off[1] * off[1]).sqrt();
                let share = (half + 0.5 - (from - rim).abs()).clamp(0.0, 1.0);
                held[x] = most(held[x], share);
            }
        }
        self.rows.start = self.rows.start.min(rows.start);
        self.rows.end = self.rows.end.max(rows.end);
    }

    /// Adds the area to the right of an edge: more where it climbs the view, less where it falls.
    fn edge(&mut self, a: [f32; 2], b: [f32; 2], times: f32) {
        let (sign, top, end) = if a[1] < b[1] {
            (-times, a, b)
        } else {
            (times, b, a)
        };
        let (y0, y1) = (most(top[1], 0.0), least(end[1], self.height as f32));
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
            let next = least((row + 1) as f32, y1);
            let rise = (next - y) * sign;
            let x_next = x + (next - y) * slope;
            let (left, right) = if x < x_next { (x, x_next) } else { (x_next, x) };
            (x, y) = (x_next, next);
            let line = row * (self.width + 2);
            // The stretch left of the picture covers the whole row; the one right of it covers nothing.
            let mut rise = rise;
            if right > left {
                let per = rise / (right - left);
                let before = per * most(least(right, 0.0) - left, 0.0);
                if before != 0.0 {
                    self.areas[line] += before;
                    self.touched[row * (self.width / BLOCK + 1)] = true;
                }
                rise = per * most(least(right, wide) - most(left, 0.0), 0.0);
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
                let from = most(left, pixel as f32);
                let to = least(right, (pixel + 1) as f32);
                let part = per * most(to - from, 0.0);
                let inside = 1.0 - ((from + to) / 2.0 - pixel as f32);
                let covered = before + part * inside;
                self.areas[line + pixel] += covered - carried;
                carried = covered;
                before += part;
            }
            self.areas[line + last + 1] += before - carried;
        }
    }

    /// Colors what the shapes cover and clears them.
    pub fn pour(&mut self, (pixels, at, wide): Out, draw: &Draw, hatch: [f32; 2]) {
        let color = packed(draw.color);
        let alpha = draw.color[3];
        let hatched = draw.shapes == Shapes::Hatch;
        let lines = matches!(draw.shapes, Shapes::Line | Shapes::Rim);
        let blocks = self.width / BLOCK + 1;
        for row in self.rows.clone() {
            let out = &mut pixels[(at[1] + row) * wide + at[0]..][..self.width];
            let touched = &mut self.touched[row * blocks..][..blocks];
            if lines {
                let held = &mut self.lines[row * self.width..][..self.width];
                for (block, touched) in touched.iter_mut().enumerate() {
                    if !std::mem::take(touched) {
                        continue;
                    }
                    let span = block * BLOCK..((block + 1) * BLOCK).min(self.width);
                    for (pixel, share) in out[span.clone()].iter_mut().zip(&mut held[span]) {
                        if *share > 0.0 {
                            *pixel = mix(*pixel, color, *share * alpha);
                            *share = 0.0;
                        }
                    }
                }
                continue;
            }
            let areas = &mut self.areas[row * (self.width + 2)..][..self.width + 2];
            let mut sum = 0.0_f32;
            for (block, touched) in touched.iter_mut().enumerate() {
                let touched = std::mem::take(touched);
                let from = block * BLOCK;
                let to = (from + BLOCK).min(self.width);
                if !touched && sum < 1e-3 {
                    continue;
                }
                for x in from..to {
                    if touched {
                        sum += std::mem::take(&mut areas[x]);
                    }
                    if sum < 1e-3 {
                        continue;
                    }
                    let mut share = least(sum, 1.0) * alpha;
                    if hatched {
                        let step = x as i64 - hatch[0] as i64 + row as i64 - hatch[1] as i64 + 1;
                        share *= [0.914, 0.25, 0.0, 0.0, 0.0, 0.25][step.rem_euclid(6) as usize];
                    }
                    out[x] = mix(out[x], color, share);
                }
            }
            areas[self.width] = 0.0;
            areas[self.width + 1] = 0.0;
        }
        self.rows = self.height..0;
    }
}

/// Where a row at height `y` from a line's start lies within `reach` of the line, across from that
/// start: the line runs `way`, `long` is its length squared.
fn across(way: [f32; 2], long: f32, y: f32, reach: f32) -> Option<[f32; 2]> {
    let mut span: Option<[f32; 2]> = None;
    let mut take = |from: f32, to: f32| {
        span = Some(match span {
            Some([p, q]) => [least(p, from), most(q, to)],
            None => [from, to],
        });
    };
    for end in [[0.0, 0.0], way] {
        let up = y - end[1];
        let left = reach * reach - up * up;
        if left >= 0.0 {
            let half = left.sqrt();
            take(end[0] - half, end[0] + half);
        }
    }
    if way[1] != 0.0 {
        // The two sides, where they pass this row.
        let by = reach / long.sqrt();
        for side in [[-way[1] * by, way[0] * by], [way[1] * by, -way[0] * by]] {
            let t = (y - side[1]) / way[1];
            if (0.0..=1.0).contains(&t) {
                let x = side[0] + way[0] * t;
                take(x, x);
            }
        }
    }
    span
}
