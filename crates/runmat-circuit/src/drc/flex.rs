//! Region checks for rigid-flex boards: the construction itself, copper on layers a region
//! doesn't have, and what sits too near the line where flex meets rigid.
//!
//! These run whole on every update of a board that has regions or flex statements.
//!
//! | Code | Checks |
//! |---|---|
//! | `region-outline`, `region-overlap`, `region-seam` | a region off the board, on another region, or drawn short of a seam |
//! | `foil-order`, `foil-mismatch`, `stack-step` | stackups that can't share the foils they name |
//! | `lamination` | a pressing order that misses a bonding layer or presses one twice |
//! | `layer-not-in-region` | copper on a layer the local stackup does not have |
//! | `land-not-outer` | a surface land on a foil that is not outermost there |
//! | `transition-setback` | a hole, land or part too near the line between flex and rigid |
//! | `inside-corner` | an inside corner of the outline or a cutout in flex, tighter than `inside_radius` |

use super::*;
use crate::flex::construction::{inside, Area};
use crate::flex::limits;
use crate::flex::places::{common, overlaps};
use crate::flex::{FlexModel, Issue, Subject};
use crate::geom::poly::{PolySet, Ring};
use crate::geom::to_mm;
use crate::layout::{PlacedPad, Side};

/// A set with its rings as a primitive, for exact distances.
pub(super) struct Shape {
    pub set: PolySet,
    pub prim: Prim,
}

impl Shape {
    pub fn of(set: PolySet) -> Shape {
        Shape {
            prim: Prim::polygon(set.rings()),
            set,
        }
    }
    pub fn is_empty(&self) -> bool {
        self.set.is_empty()
    }
    /// The gap to `p`, zero when they overlap, infinite from an empty set.
    pub fn gap(&self, p: &Prim) -> f64 {
        if self.is_empty() {
            f64::INFINITY
        } else {
            self.prim.gap(p).max(0.0)
        }
    }
    pub fn overlaps(&self, p: &Prim) -> bool {
        !self.is_empty() && overlaps(p, &self.prim, &self.set)
    }
}

/// One whole-board pass over the flex checks.
pub(super) struct FlexCheck<'a> {
    pub board: &'a Board,
    pub model: &'a FlexModel,
    pub pads: Vec<PlacedPad>,
    pub out: Findings,
}

impl Drc {
    pub(super) fn check_flex(&mut self, board: &Board, rules: &BoardRules, g: &BoardGraph) {
        self.flex = Findings::default();
        if !board.has_flex() {
            return;
        }
        let model = FlexModel::of(board);
        let mut c = FlexCheck {
            board,
            model: &model,
            pads: board.all_pads(),
            out: Findings::default(),
        };
        c.construction();
        c.lamination();
        c.lands();
        c.transitions();
        c.corners();
        c.bends();
        c.coverlay();
        c.stiffeners();
        self.missing_layers(&mut c, g);
        self.flex = c.out;
        for f in Self::rule_conflicts(board, rules, &self.diff_pairs) {
            self.flex.put(f);
        }
    }

    /// Copper on a foil the construction doesn't have there.
    fn missing_layers(&self, c: &mut FlexCheck, g: &BoardGraph) {
        let missing = &c.model.construction.missing;
        for (&layer, area) in missing {
            let shape = Shape::of(area.clone());
            let mut illegal: BTreeMap<BItem, PolySet> = BTreeMap::new();
            self.index.visit(&area.bbox(), |s, _| {
                let p = self.slot(s);
                if !p.layers.contains(layer) || !shape.overlaps(&p.prim) {
                    return;
                }
                let part = drilled_through(c, g, p.owner, layer, &p.prim, common(&p.prim, area));
                if !part.is_empty() {
                    let e = illegal.entry(p.owner).or_default();
                    *e = e.union(&part);
                }
            });
            for (item, part) in illegal {
                c.missing_layer(item, layer, &part);
            }
            for z in c.board.zones.values().filter(|z| z.layers.contains(&layer)) {
                let item = BItem::Zone(z.id);
                let stray = z.fill.get(&layer).map(|f| f.intersection(area));
                match stray.filter(|s| crate::flex::construction::wider_than(s, 2)) {
                    Some(part) => c.missing_layer(item, layer, &part),
                    None => {
                        let drawn = crate::flex::construction::polygon_set(&z.outline);
                        let legal = c.model.construction.foil_area(layer);
                        if drawn.intersection(&legal).is_empty() {
                            c.missing_layer(item, layer, &drawn.intersection(area));
                        }
                    }
                }
            }
        }
    }
}

/// The part of a drilled land that is copper: a hole through every foil of a thin tail has
/// no land on a foil the tail does not have.
fn drilled_through(
    c: &FlexCheck,
    g: &BoardGraph,
    item: BItem,
    layer: CopperIndex,
    prim: &Prim,
    part: PolySet,
) -> PolySet {
    let (from, to) = match item {
        BItem::Via(v) => (g.board.vias[&v].from, g.board.vias[&v].to),
        BItem::Pad(f, k) => {
            let drilled = g.board.footprints[&f].package.pads[k as usize]
                .drill
                .is_some();
            if !drilled {
                return part;
            }
            (0, g.board.copper_count().saturating_sub(1))
        }
        _ => return part,
    };
    let at = match (item, &prim.core) {
        (_, crate::geom::shape::Core::Point(p)) => *p,
        _ => prim.bbox().center(),
    };
    let Some(area) = c.model.construction.area_at(at) else {
        return part;
    };
    match area.foils.as_slice() {
        [first, .., last] | [first @ last]
            if from <= *first && to >= *last && !area.foils.contains(&layer) =>
        {
            part.difference(&area.outline)
        }
        _ => part,
    }
}

/// The copper a `layer-not-in-region` finding is about: the exact part on the missing layer.
pub fn layer_fragment(board: &Board, f: &DrcFinding) -> Option<PolySet> {
    let (item, layer) = (*f.items.first()?, f.layer?);
    if f.code != "layer-not-in-region" {
        return None;
    }
    let construction = crate::flex::construction::Construction::of(board);
    let area = construction.missing.get(&layer)?;
    let rings: Vec<Ring> = match item {
        BItem::Zone(z) => board.zones.get(&z)?.fill.get(&layer)?.rings(),
        _ => owner_prims(board, item)
            .into_iter()
            .filter(|p| p.1.contains(layer))
            .flat_map(|p| p.2.outline(0, crate::geom::ARC_TOL))
            .collect(),
    };
    Some(PolySet::from_rings(rings).intersection(area))
}

impl FlexCheck<'_> {
    pub fn limit(&self, key: &str) -> limits::Limit {
        self.board.flex.limits.get(key)
    }

    pub fn issue(&mut self, i: Issue) {
        self.out.put(DrcFinding {
            code: i.code.into(),
            severity: i.severity,
            items: vec![BItem::Flex(i.subject)],
            layer: None,
            at: i.at,
            actual: i.actual,
            required: i.required,
            rule: "construction".into(),
            source: SourceKey::default(),
            message: i.message,
        });
    }

    /// A finding against a flex limit.
    pub fn against(
        &mut self,
        code: &str,
        items: Vec<BItem>,
        at: Point,
        (actual, limit): (f64, &limits::Limit),
        message: String,
    ) {
        self.out.put(DrcFinding {
            code: code.into(),
            severity: limit.severity,
            items: key_items(items),
            layer: None,
            at,
            actual: Some(actual),
            required: Some(limit.value),
            rule: limit.rule.clone(),
            source: limit.source.clone(),
            message,
        });
    }

    fn missing_layer(&mut self, item: BItem, layer: CopperIndex, part: &PolySet) {
        let Some(worst) = part
            .polys
            .iter()
            .max_by(|a, b| a.area().total_cmp(&b.area()))
        else {
            return;
        };
        let worst = PolySet {
            polys: vec![worst.clone()],
        };
        let at = inside(&worst);
        let c = &self.model.construction;
        let Some(area) = c.area_at(at) else { return };
        let names = self.board.stackup.copper_names();
        let name = |l: CopperIndex| names.get(l as usize).cloned().unwrap_or_default();
        let b = worst.bbox();
        let (w, h) = (to_mm(b.width()), to_mm(b.height()));
        let mut message = format!(
            "{w:.3} × {h:.3} mm of copper on {} in `{}`, whose stackup has {}",
            name(layer),
            area.name,
            if area.foils.is_empty() {
                "no copper".to_owned()
            } else {
                let foils: Vec<String> = area.foils.iter().map(|l| name(*l)).collect();
                format!("only {}", foils.join(", "))
            }
        );
        if let BItem::Pad(f, k) = item {
            let fp = &self.board.footprints[&f];
            let surface = fp.package.pads[k as usize].kind == PadKind::Smd;
            if let (true, Some(l)) = (surface, area.outer_foil(fp.side)) {
                message.push_str(&format!("; `land = {}` puts it on the outer foil", name(l)));
            }
        }
        self.out.put(DrcFinding {
            code: "layer-not-in-region".into(),
            severity: Severity::Error,
            items: vec![item],
            layer: Some(layer),
            at,
            actual: None,
            required: None,
            rule: area.stackup.name.clone(),
            source: SourceKey::default(),
            message,
        });
    }

    fn construction(&mut self) {
        let (c, folds) = (&self.model.construction, &self.model.folds);
        let at = self.board.outline.bbox().center();
        let names = crate::flex::names::faults(self.board)
            .into_iter()
            .map(|(subject, m)| Issue::error("flex-names", subject, at, m));
        let issues: Vec<Issue> = names
            .chain(c.issues.iter().cloned())
            .chain(folds.issues.iter().cloned())
            .collect();
        for i in issues {
            self.issue(i);
        }
    }

    /// A stack that writes its pressing order presses each bonding layer once, and never
    /// before what is inside it.
    fn lamination(&mut self) {
        let at = self.board.outline.bbox().center();
        let stacks = std::iter::once(&self.board.stackup).chain(self.board.stackups.values());
        let mut found = Vec::new();
        for (k, s) in (0u32..).zip(stacks) {
            if s.lamination.is_empty() {
                continue;
            }
            let mut fault = |m: String| {
                found.push(Issue::error("lamination", Subject::Stackup(k), at, m));
            };
            for l in &s.layers {
                let times = s
                    .lamination
                    .iter()
                    .flatten()
                    .filter(|n| **n == l.name)
                    .count();
                let bonds = l.role().is_some_and(|r| r.bonds());
                if bonds && times != 1 {
                    fault(format!(
                        "stackup `{}` presses `{}` {times} times; each bonding layer cures in one press",
                        s.name, l.name
                    ));
                } else if !bonds && times > 0 {
                    fault(format!(
                        "stackup `{}` presses `{}`, which is not a bonding layer",
                        s.name, l.name
                    ));
                }
            }
        }
        for i in found {
            self.issue(i);
        }
    }

    /// Surface lands on the foil that is outermost where they are.
    fn lands(&mut self) {
        let names = self.board.stackup.copper_names();
        let mut found = Vec::new();
        for p in self.pads.iter().filter(|p| p.kind == PadKind::Smd) {
            let Some(area) = self.model.construction.area_at(p.center) else {
                continue;
            };
            let Some(outer) = area.outer_foil(p.side) else {
                continue;
            };
            if p.layers.contains(&outer) && area.open_foil(p.side).is_none() {
                found.push(DrcFinding {
                    code: "land-not-outer".into(),
                    severity: Severity::Warning,
                    items: vec![BItem::Pad(p.footprint, p.index as u32)],
                    layer: Some(outer),
                    at: p.center,
                    actual: None,
                    required: None,
                    rule: area.stackup.name.clone(),
                    source: SourceKey::default(),
                    message: format!("the base film of `{}` covers this land", area.name),
                });
                continue;
            }
            let buried = p
                .layers
                .iter()
                .find(|l| area.foils.contains(l) && **l != outer);
            let back = area.outer_foil(match p.side {
                Side::Top => Side::Bottom,
                Side::Bottom => Side::Top,
            });
            if let Some(&l) = buried.filter(|l| Some(**l) != back) {
                let name = |l: CopperIndex| names[l as usize].clone();
                found.push(DrcFinding {
                    code: "land-not-outer".into(),
                    severity: Severity::Error,
                    items: vec![BItem::Pad(p.footprint, p.index as u32)],
                    layer: Some(l),
                    at: p.center,
                    actual: None,
                    required: None,
                    rule: area.stackup.name.clone(),
                    source: SourceKey::default(),
                    message: format!(
                        "surface land on {}, but {} is the outer foil in `{}`",
                        name(l),
                        name(outer),
                        area.name
                    ),
                });
            }
        }
        for f in found {
            self.out.put(f);
        }
    }

    /// Every plated or bare hole with its owner.
    pub fn holes(&self) -> Vec<(BItem, Prim)> {
        let vias = self
            .board
            .vias
            .values()
            .map(|v| (BItem::Via(v.id), Prim::circle(v.at, v.drill / 2)));
        let pads = self.pads.iter().filter_map(|p| {
            let drill = p.drill?;
            Some((
                BItem::Pad(p.footprint, p.index as u32),
                Prim::circle(p.center, drill / 2),
            ))
        });
        vias.chain(pads).collect()
    }

    /// Everything that has to keep off flexing copper: via lands, pads and part outlines.
    pub fn obstacles(&self) -> Vec<(BItem, Prim)> {
        let vias = self
            .board
            .vias
            .values()
            .map(|v| (BItem::Via(v.id), Prim::circle(v.at, v.diameter / 2)));
        let pads = self
            .pads
            .iter()
            .map(|p| (BItem::Pad(p.footprint, p.index as u32), p.prim.clone()));
        let parts = self.board.footprints.values().filter_map(|f| {
            let rings = f.courtyard();
            (!rings.is_empty()).then(|| (BItem::Footprint(f.id), Prim::polygon(rings)))
        });
        vias.chain(pads).chain(parts).collect()
    }

    fn transitions(&mut self) {
        let c = &self.model.construction;
        let (flex, rigid) = (Shape::of(c.flexible()), Shape::of(c.rigid()));
        if flex.is_empty() || rigid.is_empty() {
            return;
        }
        let near = self.limit(limits::RIGID_SETBACK);
        for (item, hole) in self.holes() {
            let gap = flex.gap(&hole);
            if rigid.set.contains(hole.anchor()) == Some(true) && short_of(gap, near.length()) {
                let m = format!("hole {:.3} mm from the flex", gap * 1e-6);
                let at = hole.anchor();
                self.against("transition-setback", vec![item], at, (gap, &near), m);
            }
        }
        let near = self.limit(limits::FLEX_SETBACK);
        for (item, prim) in self.obstacles() {
            let gap = rigid.gap(&prim);
            if flex.overlaps(&prim) && short_of(gap, near.length()) {
                let m = format!("{:.3} mm from rigid material, on flex", gap * 1e-6);
                let at = prim.anchor();
                self.against("transition-setback", vec![item], at, (gap, &near), m);
            }
        }
    }

    /// Inside corners of the board's edge where it is flex: a sharp one starts a tear.
    fn corners(&mut self) {
        let flex = self.model.construction.flexible();
        let limit = self.limit(limits::INSIDE_RADIUS);
        if flex.is_empty() || limit.length() <= 0 {
            return;
        }
        let whole = crate::flex::construction::board_area(self.board);
        for c in whole.rings().iter().flat_map(|r| corner_radii(r, false)) {
            let (at, r) = (c.at, c.radius);
            if short_of(r + c.slack, limit.length()) && flex.contains(at) != Some(false) {
                let m = format!("inside corner of {:.3} mm radius in flex", r * 1e-6);
                let edge = vec![BItem::Edge];
                self.against("inside-corner", edge, at, (r, &limit), m);
            }
        }
    }

    /// The construction area at a point.
    pub fn area_at(&self, at: Point) -> Option<&Area> {
        self.model.construction.area_at(at)
    }
}

/// How far a drawn arc's facets may stand off the true arc before its corners count as sharp.
const FACET: f64 = 10_000.0;

/// The radius at one corner of a ring.
pub(super) struct Corner {
    pub at: Point,
    pub radius: f64,
    /// How far the radius may be out: an arc's points are on whole nanometres, so short facets
    /// turn by slightly more or less than they should.
    pub slack: f64,
}

/// The radius at each corner that turns left (`left`) or right of a ring with material on its
/// left. A corner between facets of an arc has the arc's radius; a corner between two long
/// edges has the radius of the largest arc whose facets would look like it.
pub(super) fn corner_radii(ring: &Ring, left: bool) -> Vec<Corner> {
    let n = ring.len();
    let mut out = Vec::new();
    for k in 0..n {
        let (a, b, c) = (ring[(k + n - 1) % n], ring[k], ring[(k + 1) % n]);
        let (u, v) = ((b - a).to_f(), (c - b).to_f());
        let turn = (u.0 * v.1 - u.1 * v.0).atan2(u.0 * v.0 + u.1 * v.1);
        if turn == 0.0 || (turn > 0.0) != left {
            continue;
        }
        let half = turn.abs() / 2.0;
        let edge = u.0.hypot(u.1).min(v.0.hypot(v.1));
        let of_edge = edge / (2.0 * half.sin());
        let of_facet = FACET / (1.0 / half.cos() - 1.0);
        let radius = of_edge.min(of_facet);
        out.push(Corner {
            at: b,
            radius,
            slack: 1.0 + 1.5 * radius / (edge * turn.abs()),
        });
    }
    out
}
