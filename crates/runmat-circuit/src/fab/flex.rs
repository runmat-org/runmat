//! What a board with regions or flex statements adds to its fabrication data: where the solder
//! mask is, the coverlay as it is cut, the stiffeners and their adhesive, the outline of each
//! construction and the bends. The Gerber files, the job trees and the region list all read
//! this, so they describe the same board.

use super::{image, Aperture, GerberLayer, Sink};
use crate::flex::construction::Area;
use crate::flex::{FlexModel, Stiffener};
use crate::geom::poly::{capsule_ring, circle_ring, rect_ring, PolySet, Ring};
use crate::geom::{Coord, Point, Rect};
use crate::layer_set::CopperIndex;
use crate::layout::{Board, Side, StackKind};
use crate::stack::StackLayer;

const TOL: Coord = 5_000;

/// The shapes a layer image draws, as rings.
#[derive(Default)]
struct Shapes {
    apertures: Vec<Aperture>,
    rings: Vec<Ring>,
}

impl Shapes {
    fn at(&self, ap: usize, p: Point) -> Ring {
        let half = |w: Coord, h: Coord| Point::new(w / 2, h / 2);
        match self.apertures[ap] {
            Aperture::Circle(d) => circle_ring(p, d / 2, TOL),
            Aperture::Rect(w, h) => rect_ring(Rect::new(p - half(w, h), p + half(w, h))),
            Aperture::Obround(w, h) => {
                let r = w.min(h) / 2;
                let e = Point::new(w / 2 - r, h / 2 - r);
                capsule_ring(p - e, p + e, r, TOL)
            }
        }
    }
}

impl Sink for Shapes {
    fn aperture(&mut self, a: Aperture, _function: &str) -> usize {
        self.apertures.push(a);
        self.apertures.len() - 1
    }
    fn object(&mut self, _attrs: &[(&str, String)]) {}
    fn flash(&mut self, ap: usize, p: Point) {
        self.rings.push(self.at(ap, p));
    }
    fn draw(&mut self, ap: usize, pts: &[Point]) {
        let r = match self.apertures[ap] {
            Aperture::Circle(d) => d / 2,
            Aperture::Rect(w, h) | Aperture::Obround(w, h) => w.min(h) / 2,
        };
        for w in pts.windows(2) {
            self.rings.push(capsule_ring(w[0], w[1], r, TOL));
        }
    }
    fn region(&mut self, ring: &Ring, _function: &str) {
        self.rings.push(ring.clone());
    }
}

/// What a layer's Gerber file draws, as one area.
pub fn layer_shapes(board: &Board, layer: GerberLayer) -> PolySet {
    let mut s = Shapes::default();
    image(board, layer, &mut s);
    PolySet::from_rings(s.rings)
}

/// The solder mask's openings on `side`, as its Gerber file has them.
pub fn mask_openings(board: &Board, side: Side) -> PolySet {
    layer_shapes(board, GerberLayer::Mask(side))
}

/// Where solder mask lies on `side`, pad openings not taken out. A construction that lists a
/// mask has it. In a layout that lists none, the rigid constructions have it. Coverlay takes
/// its place wherever it runs.
pub fn masked(board: &Board, flex: &FlexModel, side: Side) -> PolySet {
    let areas = &flex.construction.areas;
    let is_mask = |k: &StackKind| *k == StackKind::SolderMask;
    let lists = |a: &Area| {
        let l = &a.stackup.layers;
        let copper = match side {
            Side::Top => l.iter().position(|l| l.is_copper()),
            Side::Bottom => l.iter().rposition(|l| l.is_copper()),
        };
        l.iter().enumerate().any(|(k, l)| {
            is_mask(&l.kind) && copper.is_some_and(|c| (k < c) == (side == Side::Top))
        })
    };
    let anywhere = std::iter::once(&board.stackup)
        .chain(areas.iter().map(|a| &a.stackup))
        .any(|s| s.layers.iter().any(|l| is_mask(&l.kind)));
    let on = areas
        .iter()
        .filter(|a| lists(a) || (!anywhere && !a.stackup.flexible))
        .flat_map(|a| a.outline.rings())
        .collect();
    PolySet::from_rings(on).difference(&flex.cover.film(side))
}

/// The flex model of a board that has regions or flex statements.
pub fn flex_model(board: &Board) -> Option<FlexModel> {
    board.has_flex().then(|| FlexModel::of(board))
}

/// The coverlay left on `side`: its profile with the windows cut out.
pub fn coverlay(flex: &FlexModel, side: Side) -> PolySet {
    flex.cover.film(side)
}

/// Where a stiffener's adhesive is.
pub fn adhesive(s: &Stiffener) -> PolySet {
    s.attach.area(&s.area())
}

/// The step of the folding sequence each bend belongs to, from 1.
pub fn bend_step(flex: &FlexModel, k: usize) -> Option<usize> {
    Some(1 + flex.folds.steps.iter().position(|s| s.contains(&k))?)
}

/// The strip of the flat pattern each bend takes up; empty for a bend that has none.
pub fn bend_strip(flex: &FlexModel, k: usize) -> PolySet {
    let strip = flex.folds.strips.get(k).and_then(Option::as_ref);
    strip.map(|s| s.area.clone()).unwrap_or_default()
}

/// The width a profile line is drawn with.
const PROFILE_PEN: Coord = 50_000;

/// Draws `set` as filled regions, holes joined by cut-ins.
fn regions<S: Sink>(w: &mut S, set: &PolySet, function: &str) {
    for p in &set.polys {
        w.region(&crate::geom::poly::cut_in_contour(p), function);
    }
}

/// Draws the edges of `set`.
fn edges<S: Sink>(w: &mut S, set: &PolySet, function: &str) {
    let ap = w.aperture(Aperture::Circle(PROFILE_PEN), function);
    for r in set.rings() {
        let mut pts = r.clone();
        pts.extend(r.first().copied());
        w.draw(ap, &pts);
    }
}

/// Draws one of the layers only a board with flex data has.
pub(super) fn flex_image<S: Sink>(board: &Board, layer: GerberLayer, w: &mut S) {
    let Some(flex) = flex_model(board) else {
        return;
    };
    let stiffeners = &board.flex.stiffeners;
    match layer {
        GerberLayer::Coverlay(side) => regions(w, &coverlay(&flex, side), "Other,Coverlay"),
        GerberLayer::Stiffener(k) => {
            if let Some(s) = stiffeners.get(k as usize) {
                regions(w, &s.area(), "Other,Stiffener");
            }
        }
        GerberLayer::Adhesive(k) => {
            if let Some(s) = stiffeners.get(k as usize) {
                regions(w, &adhesive(s), "Other,Adhesive");
            }
        }
        GerberLayer::Region(k) => {
            if let Some(a) = flex.construction.areas.get(k as usize) {
                edges(w, &a.outline, "Profile");
            }
        }
        GerberLayer::Bends => {
            let ap = w.aperture(Aperture::Circle(PROFILE_PEN), "Other,Bend");
            for b in &board.flex.bends {
                w.draw(ap, &[b.a, b.b]);
            }
        }
        _ => {}
    }
}

/// Everywhere the mask file must be open because no mask is there: coverlay, flex tails.
pub(super) fn unmasked(board: &Board, flex: &FlexModel, side: Side) -> PolySet {
    crate::flex::construction::board_area(board).difference(&masked(board, flex, side))
}

/// Draws [`unmasked`] into the mask's image.
pub(super) fn open_unmasked<S: Sink>(board: &Board, flex: &FlexModel, side: Side, w: &mut S) {
    w.object(&[]);
    regions(w, &unmasked(board, flex, side), "Other,NoMask");
}

/// The rows of the layer table only a board with flex data has: name, kind, material,
/// thickness, file suffix and layer.
pub(super) struct FlexRow {
    pub name: String,
    pub kind: &'static str,
    pub material: String,
    pub thickness: Option<Coord>,
    pub layer: GerberLayer,
}

/// `name` as part of a file name.
pub fn file_word(name: &str) -> String {
    name.chars()
        .map(|c| match c {
            'a'..='z' | 'A'..='Z' | '0'..='9' | '-' | '_' => c,
            _ => '_',
        })
        .collect()
}

pub(super) fn flex_rows(board: &Board) -> Vec<FlexRow> {
    let Some(flex) = flex_model(board) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for side in [Side::Top, Side::Bottom] {
        if coverlay(&flex, side).is_empty() {
            continue;
        }
        let film = flex.construction.areas.iter().find_map(|a| {
            let k = a.stackup.cover(side);
            a.stackup.layers[k]
                .iter()
                .find(|l| l.kind == StackKind::Coverlay)
        });
        out.push(FlexRow {
            name: format!("{}.Coverlay", super::plan::side_name(side)),
            kind: "coverlay",
            material: film.map(|l| l.material.name.clone()).unwrap_or_default(),
            thickness: film.map(|l| l.thickness),
            layer: GerberLayer::Coverlay(side),
        });
    }
    for (k, s) in (0u16..).zip(&board.flex.stiffeners) {
        let p = super::plan::side_name(s.side);
        if let Some(plate) = &s.plate {
            out.push(FlexRow {
                name: format!("{p}.Stiffener.{}", s.name),
                kind: "stiffener",
                material: plate.material.name.clone(),
                thickness: Some(plate.thickness),
                layer: GerberLayer::Stiffener(k),
            });
        }
        out.push(FlexRow {
            name: format!("{p}.Adhesive.{}", s.name),
            kind: "adhesive",
            material: s.attach.material.name.clone(),
            thickness: Some(s.attach.thickness),
            layer: GerberLayer::Adhesive(k),
        });
    }
    if flex.construction.is_regional() {
        for (k, a) in (0u16..).zip(&flex.construction.areas) {
            out.push(FlexRow {
                name: format!("Region.{}", area_name(a)),
                kind: "region",
                material: String::new(),
                thickness: Some(a.stackup.thickness()),
                layer: GerberLayer::Region(k),
            });
        }
    }
    if !board.flex.bends.is_empty() {
        out.push(FlexRow {
            name: "Bends".into(),
            kind: "bend",
            material: String::new(),
            thickness: None,
            layer: GerberLayer::Bends,
        });
    }
    out
}

/// What the outputs of `req` don't carry of a board with flex data, and where it is instead.
pub fn left_out(board: &Board, req: &super::set::FabRequest) -> Vec<String> {
    let mut out = Vec::new();
    if !board.has_flex() {
        return out;
    }
    let list = format!("{}-regions.json", board.name);
    if req.gerber {
        out.push(format!(
            "The Gerber job file holds the board's own stackup alone. {list} gives every region's layers, files and drill spans."
        ));
    }
    if req.drawing {
        out.push(
            "The fabrication drawing's stackup table lists the board's own stackup, without the regions'."
                .into(),
        );
    }
    let trees = [(req.odb, "ODB++"), (req.ipc2581, "IPC-2581")];
    let named: Vec<&str> = trees.iter().filter(|t| t.0).map(|t| t.1).collect();
    if !named.is_empty() {
        out.push(format!(
            "{} {} no field for foil grain and temper, lamination order or a stiffener's finished thickness. {} has them.",
            named.join(" and "),
            if named.len() == 1 { "has" } else { "have" },
            match (req.gerber, req.odb) {
                (true, _) => list.as_str(),
                (false, true) => "user/regions.json in the ODB++ job",
                (false, false) => "The region list, written with the Gerber files,",
            }
        ));
    }
    out
}

/// What a construction is called in fabrication data: its region's name, or its stackup's for
/// the board outside every region.
pub fn area_name(a: &Area) -> &str {
    match a.region {
        Some(_) => &a.name,
        None if a.stackup.name.is_empty() => "board",
        None => &a.stackup.name,
    }
}

/// A physical layer of the whole board. One that several stackups list is one entry.
pub struct TableLayer<'a> {
    /// Unique in the table: the layer's own name, with its stackup's when two layers that
    /// differ share a name.
    pub name: String,
    pub layer: &'a StackLayer,
    /// The board's index of a copper layer.
    pub foil: Option<CopperIndex>,
    /// The outer face it lies on, for a layer outside every foil of its stackup.
    pub side: Option<Side>,
    /// It is in at least one flexible construction, and in at least one rigid one.
    pub flexible: bool,
    pub rigid: bool,
}

/// Every physical layer, top to bottom, and which of them each area has, in order.
pub struct LayerTable<'a> {
    pub layers: Vec<TableLayer<'a>>,
    pub areas: Vec<Vec<usize>>,
}

fn same(a: &StackLayer, b: &StackLayer) -> bool {
    // A foil may be plated on one construction and bare on another.
    a.name == b.name
        && if a.is_copper() || b.is_copper() {
            a.is_copper() && b.is_copper()
        } else {
            a.kind == b.kind && a.thickness == b.thickness && a.material == b.material
        }
}

impl<'a> LayerTable<'a> {
    pub fn of(board: &'a Board, flex: &'a FlexModel) -> LayerTable<'a> {
        let names = board.stackup.copper_names();
        let mut layers: Vec<TableLayer> = Vec::new();
        let mut areas = vec![Vec::new(); flex.construction.areas.len()];
        // The primary stackup lists every foil, so it sets the order; areas that use it are
        // last in the construction's list.
        let stacks = std::iter::once((None, &board.stackup)).chain(
            flex.construction
                .areas
                .iter()
                .enumerate()
                .map(|(k, a)| (Some(k), &a.stackup)),
        );
        for (area, stack) in stacks {
            let ls = &stack.layers;
            let first = ls.iter().position(|l| l.is_copper());
            let last = ls.iter().rposition(|l| l.is_copper());
            let mut after = 0;
            for (k, l) in ls.iter().enumerate() {
                let at = match layers.iter().position(|t| same(t.layer, l)) {
                    Some(at) => at,
                    None => {
                        // Outside the foils it lies nearest to: a tail's film sits against the
                        // tail's outer foil, inside what the islands press onto it.
                        let next = ls[k + 1..]
                            .iter()
                            .find_map(|n| layers.iter().position(|t| same(t.layer, n)));
                        let at = next.unwrap_or(after).max(after);
                        let taken = layers.iter().any(|t| t.name == l.name);
                        layers.insert(
                            at,
                            TableLayer {
                                name: match taken || l.name.is_empty() {
                                    true => format!("{} ({})", l.name, stack.name),
                                    false => l.name.clone(),
                                },
                                layer: l,
                                foil: l
                                    .is_copper()
                                    .then(|| names.iter().position(|n| *n == l.name))
                                    .flatten()
                                    .map(|i| i as CopperIndex),
                                side: match (first, last) {
                                    (Some(f), _) if k < f => Some(Side::Top),
                                    (_, Some(f)) if k > f => Some(Side::Bottom),
                                    _ => None,
                                },
                                flexible: false,
                                rigid: false,
                            },
                        );
                        for own in areas.iter_mut().flatten() {
                            *own += usize::from(*own >= at);
                        }
                        at
                    }
                };
                after = at + 1;
                if let Some(area) = area {
                    layers[at].flexible |= stack.flexible;
                    layers[at].rigid |= !stack.flexible;
                    areas[area].push(at);
                }
            }
        }
        LayerTable { layers, areas }
    }
}
