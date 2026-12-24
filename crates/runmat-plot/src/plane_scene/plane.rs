//! A drawing with its state: takes edits, answers picks, and lists what a view of it draws.

use super::batch::{alike, is_finding, Batch};
use super::buffers::{Buffers, Shapes, Spans};
use super::drawing::{Drawing, Name};
use super::frame::{Frame, List, View};
use super::shape;
use super::state::{always_shown, LayerDisplay, State};
use super::style::{self, hex, Color};
use super::text::font::PlaneFont;
use super::text::picture::{Picture, Wanted};
use super::tiles::reach;
use runmat_types::plane::{Item, SceneEdit, Shape};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// A drawing, what the host shows about it, and the shapes made from both.
pub struct Plane {
    pub font: PlaneFont,
    layers: Vec<String>,
    pub(super) drawing: Drawing,
    /// The drawing's batches from the bottom up.
    order: Vec<u32>,
    raised: Vec<Raised>,
    /// The shapes of the raised items.
    pub(super) raised_buffers: Buffers,
    /// The tiles the raised items are measured from.
    raised_tiles: Vec<u32>,
    state: State,
    /// How many states the buffers have had.
    states: u64,
    /// The lines the host drew, by their text.
    pub pictures: HashMap<String, Picture>,
}

/// Highlighted, staged, hovered or selected items, drawn again over the rest.
pub(super) struct Raised {
    items: Vec<Arc<Item>>,
    batches: Vec<Batch>,
    pub accent: Option<Color>,
    pub strength: f32,
}

impl Plane {
    /// An empty drawing whose letters come from `font`.
    pub fn new(font: PlaneFont) -> Self {
        Self {
            font,
            layers: Vec::new(),
            drawing: Drawing::default(),
            order: Vec::new(),
            raised: Vec::new(),
            raised_buffers: Buffers::default(),
            raised_tiles: Vec::new(),
            state: State::default(),
            states: 0,
            pictures: HashMap::new(),
        }
    }

    pub fn edit(&mut self, edit: SceneEdit) {
        self.layers = edit.layers;
        self.states += 1;
        let (parts, bounds) = (edit.parts, &edit.bounds);
        if self
            .drawing
            .edit(parts, bounds, &mut self.font, self.states)
        {
            self.raised.clear();
            self.raised_tiles.clear();
        }
        self.arrange();
        self.raise();
    }

    /// The lines the host should draw before this view shows.
    pub fn wanted(&self, view: &View) -> Vec<Wanted> {
        let mut list = self.list(view);
        self.batches(&mut list, |batch| !batch.hosted.is_empty());
        list.wanted
    }

    pub fn show(&mut self, state: State) {
        self.state = state;
        self.arrange();
        self.raise();
    }

    /// The items at a point, best pick first, as places in the drawing's list.
    pub fn at(&mut self, x: f64, y: f64, slop: f64) -> Vec<u32> {
        self.drawing.at(x, y, slop)
    }

    /// Gathers the items drawn again on top, in the order they go over each other. Their shapes are
    /// made again only when they are other items.
    fn raise(&mut self) {
        let state = &self.state;
        let of = |by: Name, names: &[String]| -> Vec<Arc<Item>> {
            let named = self.drawing.named(by, names.iter().map(String::as_str));
            named.into_iter().cloned().collect()
        };
        let mut stack: Vec<(Vec<Arc<Item>>, Option<Color>, f32)> = Vec::new();
        if !state.focus.is_empty() {
            stack.push((of(Name::Id, &state.focus), None, 1.0));
        } else if !state.nets.is_empty() {
            let mut on = of(Name::Net, &state.nets);
            // The net's pours first, so its own pads and tracks stay on top of them.
            on.sort_by_key(|i| i.style != "fill");
            stack.push((on, None, 1.0));
        }
        let accent = Some(hex(style::STAGED));
        stack.push((of(Name::Id, &state.staged), accent, 1.0));
        let ghost = state.ghost.iter().cloned().map(Arc::new).collect();
        stack.push((ghost, Some(hex(style::PREVIEW)), 0.6));
        let hovered = state.hovered.iter().filter(|id| !id.is_empty());
        let hovered: Vec<String> = hovered.cloned().collect();
        stack.push((of(Name::Id, &hovered), Some(hex(style::HOVER)), 1.0));
        let mut picked = of(Name::Id, &state.selected);
        // A finding with a gap keeps the gap's own color, which the accent would cover.
        let gaps = picked.iter().filter(|i| i.kind == "drc-gap");
        let gaps: HashSet<String> = gaps.map(|i| i.id.clone()).collect();
        picked.retain(|i| !gaps.contains(&i.id));
        stack.push((picked, Some(hex(style::SELECTED)), 1.0));
        for (items, _, _) in &mut stack {
            items.retain(|i| i.kind != "sheet" && !is_finding(i) && self.shown(i));
        }
        stack.retain(|(items, _, _)| !items.is_empty());
        let held = self.raised.iter().zip(&stack);
        let same = |(held, (items, accent, strength)): (&Raised, &(Vec<Arc<Item>>, _, _))| {
            let own = held.items.iter().zip(items);
            held.items.len() == items.len()
                && own.into_iter().all(|(a, b)| Arc::ptr_eq(a, b))
                && (held.accent, held.strength) == (*accent, *strength)
        };
        if self.raised.len() == stack.len() && held.into_iter().all(same) {
            return;
        }

        self.raised.clear();
        for number in self.raised_tiles.drain(..) {
            self.drawing.tiles.release(number);
        }
        self.states += 1;
        self.raised_buffers = Buffers::default();
        self.raised_buffers.state = self.states;
        for (items, accent, strength) in stack {
            let batches = self.stacked(&items);
            self.raised.push(Raised {
                items,
                batches,
                accent,
                strength,
            });
        }
    }

    /// Consecutive items that draw alike put together, so they draw one over the other. Every shape
    /// gets a line to carry the accent.
    fn stacked(&mut self, items: &[Arc<Item>]) -> Vec<Batch> {
        let mut batches = Vec::new();
        let mut made = Shapes::default();
        for same in items.chunk_by(|a, b| alike(a, b)) {
            made.clear();
            for item in same {
                let tile = self.drawing.tiles.of(reach(item));
                let number = self.drawing.tiles.hold(tile);
                self.raised_tiles.push(number);
                shape::add(item, (&tile, number), &mut self.font, true, &mut made);
            }
            let mut batch = Batch::new(same[0].clone());
            let spans = self.raised_buffers.put(&Spans::default(), &made);
            batch.add(None, &spans);
            batch.hosted.append(&mut made.hosted);
            batches.push(batch);
        }
        batches
    }

    pub(super) fn raised_batches(&self) -> impl Iterator<Item = &Batch> {
        self.raised.iter().flat_map(|raised| &raised.batches)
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
        let mut list = self.list(view);
        if let Some(spacing) = self.state.grid.filter(|s| *s > 0.0) {
            list.grid(spacing);
        }
        self.batches(&mut list, |_| true);
        self.marks(&mut list);
        Frame {
            background: hex(style::BOARD_BACKGROUND),
            draws: list.draws,
            screen: list.screen,
            places: self.drawing.tiles.places(zero, view.scale()),
            hatch: zero.map(|v| v.round() as f32),
        }
    }

    /// Puts pours first, then every other layer with the active one last, then text.
    fn arrange(&mut self) {
        let active = self.state.active_layer.as_ref();
        let place = |layer: &String| {
            let nth = self.layers.iter().position(|l| l == layer);
            (Some(layer) == active, nth.unwrap_or(self.layers.len()))
        };
        let batches = self.drawing.batches();
        let shown = batches.filter(|(_, batch, _)| batch.like.kind != "drc-gap");
        let mut order: Vec<_> = shown
            .map(|(id, batch, first)| {
                let like = &batch.like;
                let text = matches!(like.shape, Shape::Text(_));
                (text, like.style != "fill", place(&like.layer), first, id)
            })
            .collect();
        order.sort_unstable();
        self.order = order.into_iter().map(|(.., id)| id).collect();
    }

    fn list<'a>(&'a self, view: &'a View) -> List<'a> {
        let colors = &self.state.layer_view.colors;
        List::new(view, colors, &self.pictures)
    }

    /// The drawing, then what is raised over it, as far as `takes` says.
    fn batches(&self, list: &mut List, takes: impl Fn(&Batch) -> bool) {
        let drawing = self.order.iter().filter_map(|id| self.drawing.batch(*id));
        for batch in drawing.filter(|b| takes(b)) {
            let Some(strength) = self.strength(&batch.like) else {
                continue;
            };
            // Connections to a plane recede until the view is close enough to read them.
            let plane = batch.like.style == "planetrack" && list.view.zoom < 40.0;
            let strength = strength * self.behind(&batch.like) * if plane { 0.4 } else { 1.0 };
            list.batch(batch, strength);
        }
        for how in &self.raised {
            for batch in how.batches.iter().filter(|b| takes(b)) {
                list.raised(batch, how, self.strength(&batch.like));
            }
        }
    }

    /// Findings over everything, then the running command's path and points.
    fn marks(&self, list: &mut List) {
        let state = &self.state;
        let focused = |id: &String| state.focus.contains(id);
        // What is focused has been raised, so a gap among it is there to be found.
        let gap = |id: &String| {
            let mut raised = self.raised.iter().flat_map(|r| &r.items);
            raised.any(|i| i.kind == "drc-gap" && i.id == *id)
        };
        for item in self.drawing.findings() {
            let (Some(_), Shape::Circle { x, y, r }) = (self.strength(item), &item.shape) else {
                continue;
            };
            if focused(&item.id) && gap(&item.id) {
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
