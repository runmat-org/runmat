//! A drawing with its state: takes edits, answers picks, and lists what a view of it draws.

use super::batch::{batches, is_finding, Batch, Batches, Tiles, SCREEN};
use super::frame::{Frame, List, Place, View};
use super::pick::PickIndex;
use super::state::{always_shown, LayerDisplay, State};
use super::style::{self, hex, Color};
use super::text::font::PlaneFont;
use super::text::picture::{Picture, Wanted};
use runmat_types::plane::{Item, SceneEdit, ScenePart, Shape};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// A drawing, what the host shows about it, and the shapes made from both.
pub struct Plane {
    pub font: PlaneFont,
    items: Vec<Arc<Item>>,
    layers: Vec<String>,
    tiles: Tiles,
    pub drawing: Batches,
    /// The drawing's batches from the bottom up.
    order: Vec<usize>,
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
pub(super) struct Raised {
    batches: usize,
    pub accent: Option<Color>,
    pub strength: f32,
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
            order: Vec::new(),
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
            places,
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
        let list = &self.drawing.list;
        let mut order: Vec<usize> = (0..list.len()).collect();
        order.retain(|i| list[*i].like.kind != "drc-gap");
        order.sort_by_cached_key(|i| {
            let like = &list[*i].like;
            let text = matches!(like.shape, Shape::Text(_));
            (text, like.style != "fill", place(&like.layer))
        });
        self.order = order;
    }

    fn list<'a>(&'a self, view: &'a View) -> List<'a> {
        let colors = &self.state.layer_view.colors;
        List::new(view, &self.tiles, colors, &self.pictures)
    }

    /// The drawing, then what is raised over it, as far as `takes` says.
    fn batches(&self, list: &mut List, takes: impl Fn(&Batch) -> bool) {
        let drawing = self.order.iter().map(|i| &self.drawing.list[*i]);
        for batch in drawing.filter(|b| takes(b)) {
            let Some(strength) = self.strength(&batch.like) else {
                continue;
            };
            // Connections to a plane recede until the view is close enough to read them.
            let plane = batch.like.style == "planetrack" && list.view.zoom < 40.0;
            let strength = strength * self.behind(&batch.like) * if plane { 0.4 } else { 1.0 };
            list.batch(batch, strength);
        }
        let mut rest = self.raised.list.iter();
        for how in &self.raised_as {
            for batch in rest.by_ref().take(how.batches).filter(|b| takes(b)) {
                list.raised(batch, how, self.strength(&batch.like));
            }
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
