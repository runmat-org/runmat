//! Via stubs and back-drill.
//!
//! A via is plated through every copper layer it is drilled through (`from..=to`), but its net
//! only connects on some of them: the layers where its tracks or pads touch the barrel or its
//! pours cover it. The
//! plated barrel past the outermost connected layer is a stub. An open stub much shorter than a
//! quarter wave loads the line like a shunt capacitance `C = t_stub / Z`, which delays an edge on
//! a `Z` line by `Z · C / 2`, so a stub adds half its own propagation delay to its net
//! ([`ViaStub::delay`], counted by [`super::delay::net_timing`]).
//!
//! Rules on the via's net or class:
//! - `stub_max`: the longest stub allowed (DRC `via-stub`).
//! - `backdrill = true`: drill out each stub that reaches the board surface, from that surface,
//!   down to the connected layer (its *must-not-cut* layer), leaving `backdrill_stub` of barrel
//!   (the fabricator's depth tolerance, 0.2 mm when unset).
//! - `backdrill_oversize`: how much wider the back-drill is than the via's drill (0.2 mm when
//!   unset).
//!
//! A stub inside the board (a buried via's, or a blind via's inner end) can't be back-drilled;
//! only a shorter span fixes it.
//!
//! Lengths are in nanometres; depths are measured from the outer copper's surface.

use super::connections::ViaConnections;
use super::delay::DelayModel;
use crate::board_rules::{props, BItem, BoardGraph, BoardRules, RuleValue};
use crate::geom::{mm, Coord};
use crate::layer_set::CopperIndex;
use crate::layout::{Board, ItemId, NetId, Stackup, Via};

/// The back-drill's residual stub when `backdrill_stub` is unset.
pub const DEFAULT_BACKDRILL_STUB: Coord = 200_000;
/// The back-drill's oversize over the via drill when `backdrill_oversize` is unset.
pub const DEFAULT_BACKDRILL_OVERSIZE: Coord = 200_000;

/// The board face a back-drill enters from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Face {
    Top,
    Bottom,
}

impl Face {
    pub fn word(self) -> &'static str {
        match self {
            Face::Top => "top",
            Face::Bottom => "bottom",
        }
    }
}

/// A back-drill: a larger, controlled-depth hole that removes a via's stub.
#[derive(Clone, Debug, PartialEq)]
pub struct Backdrill {
    pub face: Face,
    pub diameter: Coord,
    /// From the outer copper's surface.
    pub depth: Coord,
    /// The connected layer the drill stops short of.
    pub must_not_cut: CopperIndex,
    /// The barrel left past the must-not-cut layer's centre.
    pub residual: Coord,
}

/// One end of a via's stub.
#[derive(Clone, Debug, PartialEq)]
pub struct Stub {
    pub face: Face,
    /// The plated barrel past the connected layer's centre, before any back-drill.
    pub drilled: Coord,
    /// What is left after the back-drill (equal to `drilled` without one).
    pub length: Coord,
    pub backdrill: Option<Backdrill>,
    /// Whether the stub reaches the board surface (a back-drill can remove it).
    pub open_to_surface: bool,
}

/// A via whose barrel runs past the layers its net connects on.
#[derive(Clone, Debug, PartialEq)]
pub struct ViaStub {
    pub via: ItemId,
    pub net: NetId,
    /// The outermost connected copper layers, top-most first.
    pub connected: (CopperIndex, CopperIndex),
    pub stubs: Vec<Stub>,
    /// The longest stub left.
    pub length: Coord,
    /// The net's `stub_max`, if any.
    pub max: Option<Coord>,
    /// The delay the stubs add, ps.
    pub delay: f64,
}

/// The copper layers in `v`'s span where its net's tracks or pads touch the barrel, or its pours
/// cover it.
pub fn connected_layers(board: &Board, v: &Via) -> Vec<CopperIndex> {
    if v.net.is_none() {
        return vec![];
    }
    ViaConnections::new(board).connected_layers(v)
}

fn len_rule(rules: &BoardRules, g: &BoardGraph, it: BItem, prop: &str, default: Coord) -> Coord {
    rules.len(g, it, prop).unwrap_or(default)
}

/// Every via on the board with a stub, with its back-drill where the rules ask for one.
pub fn via_stubs(board: &Board, rules: &BoardRules, g: &BoardGraph) -> Vec<ViaStub> {
    if board.vias.is_empty() {
        return vec![];
    }
    let connections = ViaConnections::new(board);
    via_stubs_with_connections(board, board.vias.values(), rules, g, &connections)
}

pub(super) fn via_stubs_with_connections<'a>(
    board: &Board,
    vias: impl Iterator<Item = &'a Via>,
    rules: &BoardRules,
    g: &BoardGraph,
    connections: &ViaConnections<'_>,
) -> Vec<ViaStub> {
    let Some(model) = StubModel::new(&board.stackup) else {
        return vec![];
    };
    vias.filter_map(|v| model.stub(rules, g, v, &connections.connected_layers(v)))
        .collect()
}

/// The stackup as a stub needs it.
pub(super) struct StubModel<'a> {
    stackup: &'a Stackup,
    delay: DelayModel,
    /// The board's outer copper surfaces.
    top: Coord,
    bottom: Coord,
}

impl<'a> StubModel<'a> {
    /// `None` for a stack without copper.
    pub fn new(stackup: &'a Stackup) -> Option<Self> {
        let last = stackup.copper_count().saturating_sub(1);
        Some(StubModel {
            stackup,
            top: face_z(stackup, 0, true)?,
            bottom: face_z(stackup, last, false)?,
            delay: DelayModel::new(stackup),
        })
    }

    /// The stubs of `v`, whose net connects on the layers `on` (top-most first), or `None` when its
    /// barrel ends on them.
    pub fn stub(
        &self,
        rules: &BoardRules,
        g: &BoardGraph,
        v: &Via,
        on: &[CopperIndex],
    ) -> Option<ViaStub> {
        let s = self.stackup;
        let net = v.net?;
        let (&lo, &hi) = (on.first()?, on.last()?);
        if (lo, hi) == (v.from, v.to) {
            return None;
        }
        let it = BItem::Via(v.id);
        let backdrill = matches!(
            rules.value(g, it, props::BACKDRILL),
            Some(RuleValue::Bool(true))
        );
        let residual = len_rule(rules, g, it, props::BACKDRILL_STUB, DEFAULT_BACKDRILL_STUB);
        let oversize = len_rule(
            rules,
            g,
            it,
            props::BACKDRILL_OVERSIZE,
            DEFAULT_BACKDRILL_OVERSIZE,
        );
        let mut stubs = vec![];
        let mut delay = 0.0;
        for (face, used, end) in [(Face::Top, lo, v.from), (Face::Bottom, hi, v.to)] {
            if used == end {
                continue;
            }
            let (Some(c), Some(e)) = (s.copper_z(used), face_z(s, end, face == Face::Top)) else {
                continue;
            };
            let drilled = (c - e).abs();
            let open = match face {
                Face::Top => e == self.top,
                Face::Bottom => e == self.bottom,
            };
            let bd = (backdrill && open && drilled > residual).then(|| Backdrill {
                face,
                diameter: v.drill + oversize,
                depth: drilled - residual,
                must_not_cut: used,
                residual,
            });
            let length = bd.as_ref().map_or(drilled, |b| b.residual);
            // The stub's own delay at the dielectric it crosses, half of it seen by the edge.
            let stub_delay = self.delay.via(used, end).delay
                * (length as f64 / s.span_length(used, end).max(1) as f64);
            delay += stub_delay / 2.0;
            stubs.push(Stub {
                face,
                drilled,
                length,
                backdrill: bd,
                open_to_surface: open,
            });
        }
        let length = stubs.iter().map(|x| x.length).max()?;
        Some(ViaStub {
            via: v.id,
            net,
            connected: (lo, hi),
            stubs,
            length,
            max: rules.len(g, it, props::STUB_MAX),
            delay,
        })
    }
}

/// The depth of a copper layer's top or bottom face.
fn face_z(s: &Stackup, l: CopperIndex, top: bool) -> Option<Coord> {
    let k = s.copper_index(l)?;
    let above: Coord = s.layers[..k].iter().map(|x| x.thickness).sum();
    Some(if top {
        above
    } else {
        above + s.layers[k].thickness
    })
}

/// A back-drill depth as the fab drawing states it, mm.
pub fn depth_mm(depth: Coord) -> f64 {
    (depth as f64 / mm(1.0) as f64 * 1000.0).round() / 1000.0
}

/// Every back-drill on the board under its own rules, with its via's position, for the drill
/// files and the fabrication drawing.
pub fn board_backdrills(board: &Board) -> Vec<(crate::geom::Point, Backdrill)> {
    if board.vias.is_empty() {
        return vec![];
    }
    let (mut rules, _) = BoardRules::for_board(board);
    let g = BoardGraph::new(board, &[]);
    rules.rebuild(&g);
    let mut out = vec![];
    for st in via_stubs(board, &rules, &g) {
        let Some(v) = board.vias.get(&st.via) else {
            continue;
        };
        out.extend(
            st.stubs
                .into_iter()
                .filter_map(|s| s.backdrill)
                .map(|b| (v.at, b)),
        );
    }
    out.sort_by_key(|(at, b)| (b.face, b.must_not_cut, b.diameter, b.depth, *at));
    out
}

/// The copper layers a back-drill cuts, 1-based top first: from its face to the layer next to
/// its must-not-cut layer.
pub fn cut_layers(b: &Backdrill, copper_count: CopperIndex) -> (CopperIndex, CopperIndex) {
    match b.face {
        Face::Top => (1, b.must_not_cut),
        Face::Bottom => (b.must_not_cut + 2, copper_count),
    }
}
