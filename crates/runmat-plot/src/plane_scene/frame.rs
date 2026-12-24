//! What one frame draws, in order: every batch in view with its color and strength, then what is
//! highlighted, staged, hovered or selected, then findings and the running command's marks.

use super::batch::{batches, is_finding, Batch, Batches, Capsule, Run, Tiles, SCREEN};
use super::pick::PickIndex;
use super::style::{self, fade, hex, Color};
use super::text::font::PlaneFont;
use super::text::layout::{legible, Line};
use super::text::picture::{self, Picture, Wanted};
use runmat_types::plane::{Item, SceneEdit, ScenePart, Shape};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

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

impl View {
    /// Device pixels per millimeter.
    pub fn scale(&self) -> f64 {
        self.zoom * self.ratio
    }

    /// The place of the drawing's zero in device pixels, y down. Held to 1/1024 of a pixel, so a view
    /// moved by whole pixels and back draws the same.
    fn zero(&self) -> [f64; 2] {
        [-self.x * self.scale(), self.y * self.scale()].map(|v| (v * 1024.0).round() / 1024.0)
    }

    /// Left, bottom, right and top of what shows, in millimeters.
    fn window(&self) -> [f64; 4] {
        let [w, h] = self.size.map(|v| f64::from(v) / self.scale());
        [self.x, self.y - h, self.x + w, self.y]
    }
}

/// What the host shows about the drawing, apart from its items.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct State {
    pub active_layer: Option<String>,
    pub layer_display: LayerDisplay,
    pub layer_view: LayerView,
    pub focus: Vec<String>,
    pub nets: Vec<String>,
    pub staged: Vec<String>,
    pub ghost: Vec<Item>,
    pub hovered: Option<String>,
    pub selected: Vec<String>,
    pub all_findings: bool,
    /// The grid's spacing in millimeters while it shows.
    pub grid: Option<f64>,
    /// The running command's path so far, and whether its points are marked.
    pub drawing: Vec<[f64; 2]>,
    pub rubber: Vec<[f64; 2]>,
}

/// How the layers under the active one draw.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LayerDisplay {
    All,
    Active,
    #[default]
    Dim,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct LayerView {
    pub hidden: Vec<String>,
    /// Every layer but the active one draws faint.
    pub single: bool,
    pub colors: HashMap<String, String>,
    pub opacity: HashMap<String, f32>,
}

/// Drawn whatever the active layer.
fn always_shown(layer: &str) -> bool {
    matches!(
        layer,
        "DRC"
            | "Rooms"
            | "Edge.Cuts"
            | "Ratsnest"
            | "Drills"
            | "Dimensions"
            | "Preview"
            | "F.SilkS"
            | "Flex"
    )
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
    /// Lines the host should draw before this frame shows.
    pub wanted: Vec<Wanted>,
}

/// A drawing, what the host shows about it, and the shapes made from both.
pub struct Plane {
    pub font: PlaneFont,
    items: Vec<Arc<Item>>,
    layers: Vec<String>,
    tiles: Tiles,
    pub drawing: Batches,
    /// Highlighted, staged, hovered and selected items, drawn again over the rest.
    pub raised: Batches,
    raised_as: Vec<Raised>,
    findings: Vec<Arc<Item>>,
    index: Option<PickIndex>,
    state: State,
    /// The lines the host drew, by their text.
    pub pictures: HashMap<String, Picture>,
}

/// How a stretch of the raised batches is drawn.
struct Raised {
    batches: usize,
    accent: Option<Color>,
    strength: f32,
}

impl Plane {
    /// An empty drawing whose letters come from `font`.
    pub fn new(font: PlaneFont) -> Self {
        Self {
            font,
            items: Vec::new(),
            layers: Vec::new(),
            tiles: Tiles::default(),
            drawing: Batches::default(),
            raised: Batches::default(),
            raised_as: Vec::new(),
            findings: Vec::new(),
            index: None,
            state: State::default(),
            pictures: HashMap::new(),
        }
    }

    pub fn edit(&mut self, edit: SceneEdit) {
        let mut items = Vec::new();
        for part in edit.parts {
            match part {
                ScenePart::Keep(first, count) => {
                    let end = (first + count).min(self.items.len());
                    items.extend(self.items[first.min(end)..end].iter().cloned());
                }
                ScenePart::New(new) => items.extend(new.into_iter().map(Arc::new)),
            }
        }
        self.items = items;
        self.layers = edit.layers;
        self.tiles = Tiles::new(edit.bounds);
        self.index = None;
        let (findings, rest): (Vec<_>, Vec<_>) =
            self.items.iter().cloned().partition(|i| is_finding(i));
        self.findings = findings;
        self.drawing = batches(rest.into_iter(), &self.tiles, &mut self.font, false);
        self.raise();
    }

    /// Whether any line needs the host's fonts.
    pub fn has_hosted_lines(&self) -> bool {
        let all = [&self.drawing.list, &self.raised.list];
        all.into_iter().flatten().any(|b| !b.hosted.is_empty())
    }

    pub fn show(&mut self, state: State) {
        self.state = state;
        self.raise();
    }

    /// The items at a point, best pick first, as places in the drawing's list.
    pub fn at(&mut self, x: f64, y: f64, slop: f64) -> Vec<u32> {
        let items = &self.items;
        let index = self
            .index
            .get_or_insert_with(|| PickIndex::new(items.clone()));
        index.at(x, y, slop)
    }

    /// Gathers the items drawn again on top, in the order they go over each other.
    fn raise(&mut self) {
        let state = &self.state;
        let mut stack: Vec<(Vec<Arc<Item>>, Option<Color>, f32)> = Vec::new();
        let of = |test: &dyn Fn(&Item) -> bool| -> Vec<Arc<Item>> {
            self.items.iter().filter(|i| test(i)).cloned().collect()
        };
        if !state.focus.is_empty() {
            let focus: HashSet<&str> = state.focus.iter().map(String::as_str).collect();
            stack.push((of(&|i| focus.contains(i.id.as_str())), None, 1.0));
        } else if !state.nets.is_empty() {
            let nets: HashSet<&str> = state.nets.iter().map(String::as_str).collect();
            let mut on = of(&|i| i.net.as_deref().is_some_and(|n| nets.contains(n)));
            // The net's pours first, so its own pads and tracks stay on top of them.
            on.sort_by_key(|i| i.style != "fill");
            stack.push((on, None, 1.0));
        }
        if !state.staged.is_empty() {
            let staged: HashSet<&str> = state.staged.iter().map(String::as_str).collect();
            let accent = Some(hex(style::STAGED));
            stack.push((of(&|i| staged.contains(i.id.as_str())), accent, 1.0));
        }
        let ghost = state.ghost.iter().cloned().map(Arc::new).collect();
        stack.push((ghost, Some(hex(style::PREVIEW)), 0.6));
        if let Some(id) = state.hovered.as_deref().filter(|id| !id.is_empty()) {
            stack.push((of(&|i| i.id == id), Some(hex(style::HOVER)), 1.0));
        }
        if !state.selected.is_empty() {
            let mut picked: HashSet<&str> = state.selected.iter().map(String::as_str).collect();
            // A finding with a gap keeps the gap's own color, which the accent would cover.
            for item in self.items.iter().filter(|i| i.kind == "drc-gap") {
                picked.remove(item.id.as_str());
            }
            let accent = Some(hex(style::SELECTED));
            stack.push((of(&|i| picked.contains(i.id.as_str())), accent, 1.0));
        }
        let mut all = Batches::default();
        self.raised_as.clear();
        for (mut items, accent, strength) in stack {
            items.retain(|i| i.kind != "sheet" && !is_finding(i) && self.shown(i));
            if items.is_empty() {
                continue;
            }
            let made = batches(items.into_iter(), &self.tiles, &mut self.font, true);
            self.raised_as.push(Raised {
                batches: made.list.len(),
                accent,
                strength,
            });
            all.join(made);
        }
        self.raised = all;
    }

    /// Whether any of the item's layers shows.
    fn shown(&self, item: &Item) -> bool {
        let hidden = &self.state.layer_view.hidden;
        if item.layers.is_empty() {
            !hidden.contains(&item.layer)
        } else {
            item.layers.iter().any(|l| !hidden.contains(l))
        }
    }

    /// How strongly an item draws beside the active layer; `None` when it doesn't.
    fn strength(&self, item: &Item) -> Option<f32> {
        if !self.shown(item) {
            return None;
        }
        let view = &self.state.layer_view;
        let layer = item.layer.as_str();
        let own = view.opacity.get(layer).map_or(1.0, |v| v.clamp(0.0, 1.0));
        let off = self.state.active_layer.as_ref().is_some_and(|active| {
            let on = if item.layers.is_empty() {
                &item.layer == active
            } else {
                item.layers.contains(active)
            };
            !on
        });
        if view.single && off && !matches!(layer, "DRC" | "Edge.Cuts" | "Preview") {
            return Some(0.12 * own);
        }
        if off && !always_shown(layer) {
            return match self.state.layer_display {
                LayerDisplay::Active => None,
                LayerDisplay::Dim => Some(0.3 * own),
                LayerDisplay::All => Some(0.6 * own),
            };
        }
        Some(own)
    }

    /// What everything else falls back to while something is focused or a net is highlighted.
    fn behind(&self, item: &Item) -> f32 {
        if !self.state.focus.is_empty() {
            0.18
        } else if !self.state.nets.is_empty() && item.net.is_some() {
            0.2
        } else {
            1.0
        }
    }

    pub fn frame(&self, view: &View) -> Frame {
        let zero = view.zero();
        let scale = view.scale();
        let place = |tile: u32| {
            let at = self.tiles.origin(tile);
            Place {
                at: [
                    (zero[0] + at[0] * scale) as f32,
                    (zero[1] - at[1] * scale) as f32,
                ],
                scale: scale as f32,
                up: 1.0,
            }
        };
        let mut places: Vec<Place> = (0..SCREEN).map(place).collect();
        places.push(Place {
            at: [0.0; 2],
            scale: 1.0,
            up: -1.0,
        });
        let mut list = List {
            view,
            window: view.window(),
            tiles: &self.tiles,
            zero,
            colors: &self.state.layer_view.colors,
            pictures: &self.pictures,
            wanted: Vec::new(),
            draws: Vec::new(),
            screen: Vec::new(),
        };
        self.under(&mut list);
        let mut rest = self.raised.list.iter();
        for how in &self.raised_as {
            for batch in rest.by_ref().take(how.batches) {
                list.raised(batch, how, self.strength(&batch.like));
            }
        }
        self.marks(&mut list);
        Frame {
            background: hex(style::BOARD_BACKGROUND),
            draws: list.draws,
            screen: list.screen,
            places,
            hatch: zero.map(|v| v.round() as f32),
            wanted: list.wanted,
        }
    }

    /// Pours, then every other layer with the active one last, then text.
    fn under(&self, list: &mut List) {
        if let Some(spacing) = self.state.grid.filter(|s| *s > 0.0) {
            list.grid(spacing);
        }
        let active = self.state.active_layer.as_ref();
        let place = |layer: &String| {
            let nth = self.layers.iter().position(|l| l == layer);
            (Some(layer) == active, nth.unwrap_or(self.layers.len()))
        };
        let mut order: Vec<&Batch> = self.drawing.list.iter().collect();
        order.retain(|b| b.like.kind != "drc-gap");
        order.sort_by_cached_key(|b| {
            let text = matches!(b.like.shape, Shape::Text(_));
            (text, b.like.style != "fill", place(&b.like.layer))
        });
        for batch in order {
            let Some(strength) = self.strength(&batch.like) else {
                continue;
            };
            // Connections to a plane recede until the view is close enough to read them.
            let plane = batch.like.style == "planetrack" && list.view.zoom < 40.0;
            let strength = strength * self.behind(&batch.like) * if plane { 0.4 } else { 1.0 };
            list.batch(batch, strength);
        }
    }

    /// Findings over everything, then the running command's path and points.
    fn marks(&self, list: &mut List) {
        let state = &self.state;
        let focused = |id: &String| state.focus.contains(id);
        for item in &self.findings {
            let (Some(_), Shape::Circle { x, y, r }) = (self.strength(item), &item.shape) else {
                continue;
            };
            let gap = |i: &Arc<Item>| i.kind == "drc-gap" && i.id == item.id;
            if focused(&item.id) && self.items.iter().any(gap) {
                continue;
            }
            let picked =
                state.selected.contains(&item.id) || state.hovered.as_ref() == Some(&item.id);
            let faint =
                !state.focus.is_empty() && !picked && !focused(&item.id) && !state.all_findings;
            let color = hex(if item.style == "drc" {
                style::FINDING_ERROR
            } else {
                style::FINDING_WARNING
            });
            list.finding([*x, *y], *r, color, picked, if faint { 0.15 } else { 1.0 });
        }
        let accent = hex(style::SELECTED);
        for path in [&state.rubber, &state.drawing] {
            let points: Vec<_> = path.iter().map(|p| list.on_screen(*p)).collect();
            list.path(&points, 1.0, accent, Some([6.0, 4.0, 6.0, 4.0]));
        }
        for p in &state.drawing {
            let at = list.on_screen(*p);
            list.path(&[at, at], 3.0, accent, None);
        }
    }
}

struct List<'a> {
    view: &'a View,
    window: [f64; 4],
    tiles: &'a Tiles,
    zero: [f64; 2],
    colors: &'a HashMap<String, String>,
    pictures: &'a HashMap<String, Picture>,
    wanted: Vec<Wanted>,
    draws: Vec<Draw>,
    screen: Vec<Capsule>,
}

impl List<'_> {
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

    fn batch(&mut self, batch: &Batch, strength: f32) {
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

    fn raised(&mut self, batch: &Batch, how: &Raised, strength: Option<f32>) {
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

    fn on_screen(&self, p: [f64; 2]) -> [f32; 2] {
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
    fn path(&mut self, points: &[[f32; 2]], half: f32, color: Color, dash: Option<[f32; 4]>) {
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
    fn grid(&mut self, spacing: f64) {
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
    fn finding(&mut self, at: [f64; 2], r: f64, color: Color, picked: bool, strength: f32) {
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
