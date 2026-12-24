//! What one frame draws, in order. [`List`] turns batches, findings and marks into draws for a view.

use super::batch::{Batch, Capsule, Run, Tiles, SCREEN};
use super::plane::Raised;
use super::style::{self, fade, hex, Color};
use super::text::layout::{legible, Line};
use super::text::picture::{self, Picture, Wanted};
use runmat_types::plane::{Item, Shape};
use std::collections::HashMap;

/// Where the drawing is on the view. Lengths on the view are in points; the host's pixel ratio
/// turns them into device pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    /// The drawing's point at the view's top left corner, in millimeters.
    pub x: f64,
    pub y: f64,
    /// Points per millimeter.
    pub zoom: f64,
    /// Device pixels, across and down.
    pub size: [u32; 2],
    /// Device pixels per point.
    pub ratio: f64,
}

/// Where a view sits on its page, in points from the page's top left, and the window's size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placed {
    pub top: f64,
    pub width: f64,
    pub height: f64,
    pub window: [f64; 2],
}

/// How far a view zooms, as the least and most points per millimeter, for a drawing that fits at
/// `fit`.
pub fn zoom_limits(fit: f64) -> [f64; 2] {
    [fit / 10.0, fit * 2000.0]
}

impl View {
    /// The view that shows in the box `to` what this one showed in `from`, at the same zoom. What
    /// opens or closes above or below it leaves every point of the drawing at its place on the page.
    /// A pane beside it keeps the point at the middle in the middle; a resized window, or a box
    /// elsewhere on the page, does so both ways.
    pub fn kept_on_page(&self, from: &Placed, to: &Placed) -> Self {
        let apart = to.top >= from.top + from.height || from.top >= to.top + to.height;
        let down = if from.window != to.window || apart {
            (to.height - from.height) / 2.0
        } else {
            from.top - to.top
        };
        Self {
            x: self.x - (to.width - from.width) / (2.0 * self.zoom),
            y: self.y + down / self.zoom,
            ..*self
        }
    }

    /// Device pixels per millimeter.
    pub fn scale(&self) -> f64 {
        self.zoom * self.ratio
    }

    /// The place of the drawing's zero in device pixels, y down. Held to 1/1024 of a pixel, so a view
    /// moved by whole pixels and back draws the same.
    pub(super) fn zero(&self) -> [f64; 2] {
        [-self.x * self.scale(), self.y * self.scale()].map(|v| (v * 1024.0).round() / 1024.0)
    }

    /// The part of the view between left, top, right and bottom, in device pixels.
    pub(super) fn part(&self, [x0, y0, x1, y1]: [u32; 4]) -> Self {
        Self {
            x: self.x + f64::from(x0) / self.scale(),
            y: self.y - f64::from(y0) / self.scale(),
            size: [x1 - x0, y1 - y0],
            ..*self
        }
    }

    /// Left, bottom, right and top of what shows, in millimeters.
    fn window(&self) -> [f64; 4] {
        let [w, h] = self.size.map(|v| f64::from(v) / self.scale());
        [self.x, self.y - h, self.x + w, self.y]
    }
}

/// Which buffers a draw reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Drawing,
    Raised,
    Screen,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shapes {
    Fill,
    Hatch,
    Line,
    Rim,
    Letters,
    /// A line the host drew.
    Picture,
}

/// One draw: a stretch of shapes in one color, each pixel painted once however the shapes overlap.
#[derive(Clone, Debug)]
pub struct Draw {
    pub source: Source,
    pub shapes: Shapes,
    pub runs: Vec<Run>,
    pub color: Color,
    /// Half the line's width in device pixels.
    pub half: f32,
    /// Device pixels drawn and left out in turn.
    pub dash: Option<[f32; 4]>,
    pub picture: Option<(String, picture::Placed)>,
}

/// One tile's place on the view.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Place {
    /// Its origin in device pixels, y down.
    pub at: [f32; 2],
    /// Device pixels per unit.
    pub scale: f32,
    /// 1 for y up, -1 for shapes already in device pixels.
    pub up: f32,
}

pub struct Frame {
    pub background: Color,
    pub draws: Vec<Draw>,
    /// By tile.
    pub places: Vec<Place>,
    /// Shapes given in device pixels.
    pub screen: Vec<Capsule>,
    /// Where the hatch counts from, in device pixels.
    pub hatch: [f32; 2],
}

/// A view's draws as they are gathered.
pub(super) struct List<'a> {
    pub view: &'a View,
    window: [f64; 4],
    tiles: &'a Tiles,
    zero: [f64; 2],
    colors: &'a HashMap<String, String>,
    pictures: &'a HashMap<String, Picture>,
    pub wanted: Vec<Wanted>,
    pub draws: Vec<Draw>,
    pub screen: Vec<Capsule>,
}

impl<'a> List<'a> {
    pub fn new(
        view: &'a View,
        tiles: &'a Tiles,
        colors: &'a HashMap<String, String>,
        pictures: &'a HashMap<String, Picture>,
    ) -> Self {
        Self {
            view,
            window: view.window(),
            tiles,
            zero: view.zero(),
            colors,
            pictures,
            wanted: Vec::new(),
            draws: Vec::new(),
            screen: Vec::new(),
        }
    }

    fn push(
        &mut self,
        source: Source,
        shapes: Shapes,
        runs: &[Run],
        color: Color,
        line: (f64, Option<[f32; 4]>),
    ) {
        // A line reaches half its width past the box it is filed by.
        let [x0, y0, x1, y1] = self.window;
        let window = [x0 - line.0, y0 - line.0, x1 + line.0, y1 + line.0];
        let mut seen: Vec<Run> = Vec::new();
        for run in runs {
            if source == Source::Drawing && !self.tiles.seen(run.tile, window) {
                continue;
            }
            match seen.last_mut() {
                Some(last) if last.range.end == run.range.start => last.range.end = run.range.end,
                _ => seen.push(run.clone()),
            }
        }
        if seen.is_empty() || color[3] <= 0.0 {
            return;
        }
        let scale = self.view.scale();
        self.draws.push(Draw {
            source,
            shapes,
            runs: seen,
            color,
            half: (line.0 * scale / 2.0) as f32,
            dash: line.1.map(|d| d.map(|v| v * scale as f32)),
            picture: None,
        });
    }

    /// A line's width in millimeters, never under a point on the view.
    fn width(&self, own: f64) -> f64 {
        own.max(1.0 / self.view.zoom)
    }

    pub fn batch(&mut self, batch: &Batch, strength: f32) {
        use Shapes::{Fill, Hatch, Line, Rim};
        let from = Source::Drawing;
        let paint = style::paint(&batch.like, self.colors);
        if matches!(batch.like.shape, Shape::Text(_)) {
            let color = paint.fill.unwrap_or([0.5; 4]);
            self.text(from, batch, fade(color, strength), false);
            return;
        }
        if let Some(fill) = paint.fill {
            self.push(from, Fill, &batch.fills, fade(fill, strength), (0.0, None));
        }
        if batch.like.style == "fill" {
            let hatch = fade(style::layer_color(&batch.like.layer, self.colors), 0.549);
            self.push(
                from,
                Hatch,
                &batch.fills,
                fade(hatch, strength),
                (0.0, None),
            );
        }
        if let Some(line) = paint.line {
            let how = (self.width(paint.width), paint.dash);
            self.push(from, Line, &batch.lines, fade(line, strength), how);
            self.push(from, Rim, &batch.rims, fade(line, strength), how);
        }
    }

    fn text(&mut self, source: Source, batch: &Batch, color: Color, accented: bool) {
        let Shape::Text(t) = &batch.like.shape else {
            return;
        };
        if accented || legible(t.size, self.view.scale(), t.lod) {
            self.push(source, Shapes::Letters, &batch.letters, color, (0.0, None));
            for item in &batch.hosted {
                self.hosted(source, item, color);
            }
        } else {
            self.push(
                source,
                Shapes::Fill,
                &batch.bars,
                fade(color, 0.55),
                (0.0, None),
            );
        }
    }

    /// A line the host draws: its picture if there is one, and a new one if the size has changed.
    fn hosted(&mut self, source: Source, item: &Item, color: Color) {
        let Shape::Text(text) = &item.shape else {
            return;
        };
        let line = Line::from(text);
        let at = self.on_screen([text.x, text.y]);
        // No line reaches further than its characters' width from its anchor.
        let reach = (text.text.chars().count() as f64 * text.size * self.view.scale()) as f32;
        let past = |k: usize| at[k] < -reach || at[k] > self.view.size[k] as f32 + reach;
        if past(0) || past(1) {
            return;
        }
        let size = picture::wanted_size(&line, self.view.scale());
        let held = self.pictures.get(&text.text);
        let known = |w: &Wanted| w.text == text.text;
        if held.is_none_or(|p| p.size != size) && !self.wanted.iter().any(known) {
            self.wanted.push(Wanted {
                text: text.text.clone(),
                size,
            });
        }
        let Some(held) = held else {
            return;
        };
        let placed = picture::place(held, &line, at, self.view.scale());
        self.draws.push(Draw {
            source,
            shapes: Shapes::Picture,
            runs: Vec::new(),
            color,
            half: 0.0,
            dash: None,
            picture: Some((text.text.clone(), placed)),
        });
    }

    pub fn raised(&mut self, batch: &Batch, how: &Raised, strength: Option<f32>) {
        use Shapes::{Fill, Hatch, Line, Rim};
        let from = Source::Raised;
        let paint = style::paint(&batch.like, self.colors);
        let strength = match how.accent {
            Some(_) => how.strength,
            None => strength.unwrap_or(0.0),
        };
        let point = 1.0 / self.view.zoom;
        if matches!(batch.like.shape, Shape::Text(_)) {
            let color = how.accent.or(paint.fill).unwrap_or([0.5; 4]);
            self.text(from, batch, fade(color, strength), how.accent.is_some());
            return;
        }
        // A pour takes a tint and a hatch, so the pads, tracks and parts over it still read.
        if batch.like.style == "fill" {
            let color = how
                .accent
                .unwrap_or_else(|| style::layer_color(&batch.like.layer, self.colors));
            self.push(
                from,
                Fill,
                &batch.fills,
                fade(color, 0.161 * strength),
                (0.0, None),
            );
            self.push(
                from,
                Hatch,
                &batch.fills,
                fade(color, 0.549 * strength),
                (0.0, None),
            );
            if how.accent.is_some() {
                self.push(
                    from,
                    Line,
                    &batch.lines,
                    fade(color, strength),
                    (1.5 * point, None),
                );
            }
            return;
        }
        if let Some(fill) = paint.fill {
            let color = how.accent.filter(|_| paint.line.is_none()).unwrap_or(fill);
            self.push(from, Fill, &batch.fills, fade(color, strength), (0.0, None));
        }
        if let Some(line) = how.accent.or(paint.line) {
            let accented = how.accent.is_some();
            let more = if accented { 2.0 * point } else { 0.0 };
            let line_how = (
                self.width(paint.width) + more,
                paint.dash.filter(|_| !accented),
            );
            self.push(from, Line, &batch.lines, fade(line, strength), line_how);
            self.push(from, Rim, &batch.rims, fade(line, strength), line_how);
        }
    }

    pub fn on_screen(&self, p: [f64; 2]) -> [f32; 2] {
        let scale = self.view.scale();
        [
            (self.zero[0] + p[0] * scale) as f32,
            (self.zero[1] - p[1] * scale) as f32,
        ]
    }

    fn shape(
        &mut self,
        shapes: Shapes,
        capsules: Vec<Capsule>,
        half: f32,
        color: Color,
        dash: Option<[f32; 4]>,
    ) {
        if capsules.is_empty() {
            return;
        }
        let first = self.screen.len() as u32;
        self.screen.extend(capsules);
        self.draws.push(Draw {
            source: Source::Screen,
            shapes,
            runs: vec![Run {
                tile: SCREEN,
                range: first..self.screen.len() as u32,
            }],
            color,
            half,
            dash,
            picture: None,
        });
    }

    /// A path through device pixels; `half` and `dash` are in points.
    pub fn path(&mut self, points: &[[f32; 2]], half: f32, color: Color, dash: Option<[f32; 4]>) {
        let ratio = self.view.ratio as f32;
        let mut start = 0.0;
        let mut out = Vec::new();
        for pair in points.windows(2) {
            out.push(capsule(pair[0], pair[1], start));
            start += (pair[1][0] - pair[0][0]).hypot(pair[1][1] - pair[0][1]);
        }
        let dash = dash.map(|d| d.map(|v| v * ratio));
        self.shape(Shapes::Line, out, half * ratio, color, dash);
    }

    /// Faint lines every step, a coarser step when they would crowd closer than 8 points.
    pub fn grid(&mut self, spacing: f64) {
        let mut step = spacing;
        for k in 0..12 {
            if step * self.view.zoom >= 8.0 {
                break;
            }
            step *= if k % 2 == 0 { 5.0 } else { 2.0 };
        }
        let [x0, y0, x1, y1] = self.window;
        let mut lines = Vec::new();
        let marks = |from: f64, to: f64| {
            ((from / step).ceil() as i64..=(to / step).floor() as i64).map(move |k| k as f64 * step)
        };
        for x in marks(x0, x1) {
            lines.push(capsule(
                self.on_screen([x, y0]),
                self.on_screen([x, y1]),
                0.0,
            ));
        }
        for y in marks(y0, y1) {
            lines.push(capsule(
                self.on_screen([x0, y]),
                self.on_screen([x1, y]),
                0.0,
            ));
        }
        let half = self.view.ratio as f32 / 2.0;
        self.shape(Shapes::Line, lines, half, hex(style::BOARD_GRID), None);
    }

    /// A ring with a cross through it, over a dark halo so it reads on copper.
    pub fn finding(&mut self, at: [f64; 2], r: f64, color: Color, picked: bool, strength: f32) {
        let ratio = self.view.ratio as f32;
        let at = self.on_screen(at);
        let least = if picked { 10.0 } else { 6.0 } * ratio;
        let r = ((r * self.view.scale()) as f32).max(least);
        let arm = r * 1.45;
        let past = |k: usize| at[k] < -arm * 2.0 || at[k] > self.view.size[k] as f32 + arm * 2.0;
        if past(0) || past(1) {
            return;
        }
        // Sides enough that the ring is within a tenth of a pixel of round.
        let sides = (std::f32::consts::PI / (1.0 - 0.1 / r).acos()).ceil();
        let widths = if picked { [5.0, 2.25] } else { [3.5, 1.5] };
        for (width, color) in widths.into_iter().zip([[0.0, 0.0, 0.0, 0.65], color]) {
            // One draw, so the ring and the cross don't darken where they meet.
            let turn = |k: usize| {
                let (sin, cos) = (k as f32 / sides * std::f32::consts::TAU).sin_cos();
                [at[0] + r * cos, at[1] + r * sin]
            };
            let mut glyph: Vec<_> = (0..sides as usize)
                .map(|k| capsule(turn(k), turn(k + 1), 0.0))
                .collect();
            glyph.push(capsule([at[0] - arm, at[1]], [at[0] + arm, at[1]], 0.0));
            glyph.push(capsule([at[0], at[1] - arm], [at[0], at[1] + arm], 0.0));
            let half = width * ratio / 2.0;
            let color = fade(color, strength);
            self.shape(Shapes::Line, glyph, half, color, None);
        }
    }
}

fn capsule(a: [f32; 2], b: [f32; 2], start: f32) -> Capsule {
    Capsule {
        a,
        b,
        start,
        radius: 0.0,
        tile: SCREEN,
    }
}
