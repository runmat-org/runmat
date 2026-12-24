//! Copper checks: clearance between items and to pours, annular rings and holes, keepouts,
//! board regions and bend radii, and the hole checks.

use super::*;
use crate::board_rules::regional::Set;
use crate::board_rules::{props, BItem, BoardGraph, BoardRules, RuleValue};
use crate::elab::Severity;
use crate::geom::shape::Prim;
use crate::geom::{Coord, Point, Rect};
use crate::layer_set::CopperIndex;
use crate::layout::{Board, ViaKind};
use std::collections::BTreeSet;

impl Drc {
    /// Item-to-item clearance from owner `o`. With `one_sided`, only pairs with a larger
    /// owner are checked (a full run visits both sides, so each pair is measured once).
    pub(super) fn clearance_pairs(
        &mut self,
        board: &Board,
        rules: &BoardRules,
        g: &BoardGraph,
        o: BItem,
        one_sided: bool,
    ) {
        let radius = rules.max_clearance();
        let pid = rules.pair.prop_id(props::CLEARANCE);
        let keys = self.owners.get(&o).cloned().unwrap_or_default();
        let mut found: Vec<DrcFinding> = Vec::new();
        for s in keys {
            let p = self.slot(s);
            let pb = p.prim.bbox();
            self.index.visit(&pb.inflate(radius), |ns, nb| {
                let np = self.slots[ns as usize].as_ref().unwrap();
                if np.owner == o || (one_sided && np.owner < o) {
                    return;
                }
                let Some(shared) = p.layers.first_common(&np.layers) else {
                    return;
                };
                if p.net.is_some() && p.net == np.net {
                    return;
                }
                if rules.differs_along(g, o, np.owner) {
                    found.extend(self.clearance_along(rules, g, p, np, shared));
                    return;
                }
                let mut req = rules.pair_len_id(o, np.owner, pid);
                // Pads of one footprint are spaced by its land pattern: the board's and the net
                // classes' clearances apply to them only through a rule written for them; otherwise only pads
                // that touch are a finding (a land pattern that shorts its pins).
                let same_footprint =
                    matches!((o, np.owner), (BItem::Pad(a, _), BItem::Pad(b, _)) if a == b);
                if same_footprint
                    && BoardRules::is_board_wide(
                        &rules.pair_origin(o, np.owner, props::CLEARANCE).0,
                    )
                {
                    req = 1;
                }
                if !pb.inflate(req).intersects(nb) {
                    return;
                }
                let gap = p.prim.gap(&np.prim);
                if super::short_of(gap, req) {
                    let (rule, source) = rules.pair_origin(o, np.owner, props::CLEARANCE);
                    if same_footprint && req == 1 {
                        let mut f = clearance_finding(
                            vec![o, np.owner],
                            shared,
                            p.prim.anchor(),
                            gap,
                            0,
                            rule,
                            source,
                        );
                        f.message = "pads of one footprint on different nets touch".into();
                        found.push(f);
                        return;
                    }
                    let at = if (p.owner, p.sub) < (np.owner, np.sub) {
                        p.prim.anchor()
                    } else {
                        np.prim.anchor()
                    };
                    found.push(clearance_finding(
                        vec![o, np.owner],
                        shared,
                        at,
                        gap,
                        req,
                        rule,
                        source,
                    ));
                }
            });
            if matches!(o, BItem::Zone(_)) {
                continue;
            }
            for z in &self.zones {
                self.zone_probe(board, rules, g, p, z, &mut found);
            }
        }
        for f in found {
            self.put(f);
        }
    }

    /// One item primitive against one zone fill: clearance across the fill's edges, or
    /// containment when no edge crosses it.
    pub(super) fn zone_probe(
        &self,
        board: &Board,
        rules: &BoardRules,
        g: &BoardGraph,
        p: &CPrim,
        z: &ZoneFill,
        found: &mut Vec<DrcFinding>,
    ) {
        if !p.layers.contains(z.layer) || (p.net.is_some() && p.net == z.net) {
            return;
        }
        if rules.differs_along(g, p.owner, z.zone) {
            found.extend(self.pour_clearance_along(board, rules, g, p, z));
            return;
        }
        let pb = p.prim.bbox();
        let req = rules.pair_len_id(p.owner, z.zone, rules.pair.prop_id(props::CLEARANCE));
        if !z.edges.bbox().inflate(req).intersects(&pb) {
            return;
        }
        let pr = z.edges.probe(&p.prim, req);
        let origin = || rules.pair_origin(p.owner, z.zone, props::CLEARANCE);
        if super::short_of(pr.gap, req) {
            let (rule, source) = origin();
            found.push(clearance_finding(
                vec![p.owner, z.zone],
                z.layer,
                p.prim.anchor(),
                pr.gap,
                req,
                rule,
                source,
            ));
        } else if pr.inside == Some(true) {
            let (rule, source) = origin();
            let mut f = clearance_finding(
                vec![p.owner, z.zone],
                z.layer,
                p.prim.anchor(),
                0.0,
                req,
                rule,
                source,
            );
            f.message = "copper inside another net's zone fill".into();
            found.push(f);
        }
    }

    /// Every item near the fills of `zones` against those fills, plus their zone-to-zone
    /// clearance (after an edit to a zone).
    pub(super) fn check_zone_items(
        &mut self,
        board: &Board,
        rules: &BoardRules,
        g: &BoardGraph,
        zones: &BTreeSet<BItem>,
    ) {
        let mut found = Vec::new();
        for z in self.zones.iter().filter(|z| zones.contains(&z.zone)) {
            let mut seen = BTreeSet::new();
            self.index
                .visit(&z.edges.bbox().inflate(rules.max_clearance()), |s, _| {
                    seen.insert(s);
                });
            for s in seen {
                self.zone_probe(board, rules, g, self.slot(s), z, &mut found);
            }
        }
        for f in found {
            self.put(f);
        }
        self.check_zone_pairs(rules, g, Some(zones));
    }

    /// Clearance between fills of different nets on one layer. With `only`, pairs involving
    /// those zones; otherwise every pair once.
    pub(super) fn check_zone_pairs(
        &mut self,
        rules: &BoardRules,
        g: &BoardGraph,
        only: Option<&BTreeSet<BItem>>,
    ) {
        let pid = rules.pair.prop_id(props::CLEARANCE);
        let mut found = Vec::new();
        for (i, a) in self.zones.iter().enumerate() {
            for b in &self.zones[i + 1..] {
                if a.layer != b.layer || a.zone == b.zone || (a.net.is_some() && a.net == b.net) {
                    continue;
                }
                if only.is_some_and(|o| !o.contains(&a.zone) && !o.contains(&b.zone)) {
                    continue;
                }
                if rules.differs_along(g, a.zone, b.zone) {
                    found.extend(self.pours_along(rules, g, a, b));
                    continue;
                }
                let req = rules.pair_len_id(a.zone, b.zone, pid);
                if !a.edges.bbox().inflate(req).intersects(&b.edges.bbox()) {
                    continue;
                }
                let mut worst: Option<(f64, Point)> = None;
                a.edges.visit_near(&b.edges.bbox().inflate(req), |p, q| {
                    let e = Prim::segment(p, q, 0);
                    let g = b.edges.probe(&e, req).gap;
                    if super::short_of(g, req) && worst.is_none_or(|w| g < w.0) {
                        worst = Some((g, p));
                    }
                });
                if let Some((g, at)) = worst {
                    let (rule, source) = rules.pair_origin(a.zone, b.zone, props::CLEARANCE);
                    found.push(clearance_finding(
                        vec![a.zone, b.zone],
                        a.layer,
                        at,
                        g,
                        req,
                        rule,
                        source,
                    ));
                }
            }
        }
        for f in found {
            self.put(f);
        }
    }

    pub(super) fn check_owner(
        &mut self,
        board: &Board,
        rules: &BoardRules,
        g: &BoardGraph,
        o: BItem,
        full: bool,
    ) {
        let n = board.copper_count();
        if let BItem::Zone(_) = o {
            // Zones are checked from the item side in a full run; after an edit to a zone,
            // every item near its fill is re-probed against it.
            if !full {
                self.check_zone_items(board, rules, g, &BTreeSet::from([o]));
            }
            return;
        }
        self.clearance_pairs(board, rules, g, o, full);
        // Edge clearance and outside-board.
        if let Some(keys) = self.owners.get(&o).cloned() {
            let mut worst: Option<(f64, Point, Set<Coord>)> = None;
            for place in rules.split(g, o) {
                let set = rules.pair_len_in(g, place, o, BItem::Edge, props::EDGE_CLEARANCE);
                for k in &keys {
                    let whole = &self.slot(*k).prim;
                    let Some(p) = part_in(g, place, whole) else {
                        continue;
                    };
                    let pr = self.outline.probe(&p, set.value);
                    let gap = if pr.inside == Some(false) {
                        -1.0
                    } else {
                        pr.gap
                    };
                    let short = set.value as f64 - gap;
                    if super::short_of(gap, set.value)
                        && worst
                            .as_ref()
                            .is_none_or(|w| short > w.2.value as f64 - w.0)
                    {
                        worst = Some((gap, p.anchor(), set.clone()));
                    }
                }
            }
            if let Some((gap, at, set)) = worst {
                let (req, rule, source) = (set.value, set.rule, set.source);
                self.put(DrcFinding {
                    code: "edge-clearance".into(),
                    severity: Severity::Error,
                    items: vec![o],
                    layer: None,
                    at,
                    actual: Some(gap.max(0.0)),
                    required: Some(req as f64),
                    rule,
                    source,
                    message: if gap < 0.0 {
                        "copper outside the board outline".into()
                    } else {
                        format!("{:.4} mm from the board edge", gap * 1e-6)
                    },
                });
            }
        }
        match o {
            BItem::Track(t) => {
                let tr = &board.tracks[&t];
                for place in rules.split(g, o) {
                    self.track_width(rules, g, tr, place);
                }
                self.keepout_check(board, o, &[tr.layer], "tracks");
            }
            BItem::Via(v) => {
                let via = &board.vias[&v];
                self.ring_and_hole(rules, g, o, via.diameter, via.drill, via.at, via.micro);
                let kind = g.via_kind(via);
                let place = rules.place_at(g, via.at);
                if let Some(Set {
                    value: RuleValue::ViaKinds(ks),
                    rule,
                    source,
                }) = rules.value_in(g, place, o, props::VIA_TYPES)
                {
                    if !ks.contains(&kind) {
                        self.put(DrcFinding {
                            code: "via-type".into(),
                            severity: Severity::Error,
                            items: vec![o],
                            layer: Some(via.from),
                            at: via.at,
                            actual: None,
                            required: None,
                            rule,
                            source,
                            message: format!(
                                "{kind:?} via ({}–{}) is not allowed here",
                                via.from, via.to
                            ),
                        });
                    }
                }
                if kind == ViaKind::Micro && via.to - via.from != 1 {
                    self.put(DrcFinding {
                        code: "via-type".into(),
                        severity: Severity::Error,
                        items: vec![o],
                        layer: Some(via.from),
                        at: via.at,
                        actual: None,
                        required: None,
                        rule: "fab".into(),
                        source: SourceKey::default(),
                        message: "a microvia must span exactly one layer pair".into(),
                    });
                }
                let layers: Vec<CopperIndex> = via.layers().collect();
                self.keepout_check(board, o, &layers, "vias");
            }
            BItem::Pad(f, k) => {
                let fp = &board.footprints[&f];
                let Some(p) = fp.pad(k as usize, n) else {
                    return;
                };
                if let (Some(d), true) = (p.drill, p.plated) {
                    let b = p.prim.bbox();
                    let size = b.width().min(b.height());
                    self.ring_and_hole(rules, g, o, size, d, p.center, false);
                } else if let Some(d) = p.drill {
                    let min = hole_min(rules, g, o, p.center);
                    if d < min.value {
                        self.hole_finding(o, d, min, p.center);
                    }
                }
                let layers: Vec<CopperIndex> = p.layers.iter().copied().collect();
                self.keepout_check(board, o, &layers, "pads");
            }
            _ => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn ring_and_hole(
        &mut self,
        rules: &BoardRules,
        g: &BoardGraph,
        o: BItem,
        dia: Coord,
        drill: Coord,
        at: Point,
        micro: bool,
    ) {
        let ring = (dia - drill) / 2;
        let place = rules.place_at(g, at);
        let amin = rules
            .len_in(g, place, o, props::ANNULAR_MIN)
            .unwrap_or_default();
        if ring < amin.value {
            let Set {
                value: amin,
                rule,
                source,
            } = amin;
            self.put(DrcFinding {
                code: "annular-ring".into(),
                severity: Severity::Error,
                items: vec![o],
                layer: None,
                at,
                actual: Some(ring as f64),
                required: Some(amin as f64),
                rule,
                source,
                message: format!("annular ring {:.4} mm", ring as f64 * 1e-6),
            });
        }
        let mut hmin = hole_min(rules, g, o, at);
        if micro {
            hmin.value = hmin.value.min(crate::geom::mm(0.1));
        }
        if drill < hmin.value {
            self.hole_finding(o, drill, hmin, at);
        }
    }

    pub(super) fn hole_finding(&mut self, o: BItem, d: Coord, min: Set<Coord>, at: Point) {
        self.put(DrcFinding {
            code: "hole-size".into(),
            severity: Severity::Error,
            items: vec![o],
            layer: None,
            at,
            actual: Some(d as f64),
            required: Some(min.value as f64),
            rule: min.rule,
            source: min.source,
            message: format!("drill {:.4} mm", d as f64 * 1e-6),
        });
    }

    pub(super) fn keepout_check(
        &mut self,
        board: &Board,
        o: BItem,
        layers: &[CopperIndex],
        what: &str,
    ) {
        let keys = self.owners.get(&o).cloned().unwrap_or_default();
        for k in board.keepouts.values() {
            let forbidden = match what {
                "tracks" => k.rules.tracks,
                "vias" => k.rules.vias,
                "pads" => k.rules.pads,
                _ => false,
            };
            if !forbidden || !(k.layers.is_empty() || layers.iter().any(|l| k.layers.contains(l))) {
                continue;
            }
            let ko = Prim::polygon(k.outline.rings().cloned().collect());
            if keys.iter().any(|ck| self.slot(*ck).prim.gap(&ko) < 0.0) {
                self.put(DrcFinding {
                    code: "keepout".into(),
                    severity: Severity::Error,
                    items: vec![o],
                    layer: layers.first().copied(),
                    at: self.slot(keys[0]).prim.anchor(),
                    actual: None,
                    required: None,
                    rule: k.name.clone(),
                    source: SourceKey::default(),
                    message: format!("{what} are not allowed in keepout `{}`", k.name),
                });
            }
        }
    }

    pub(super) fn check_holes(
        &mut self,
        board: &Board,
        rules: &BoardRules,
        g: &BoardGraph,
        only: Option<&BTreeSet<BItem>>,
    ) {
        let mut holes: Vec<(BItem, Point, Coord)> = Vec::new();
        for v in board.vias.values() {
            holes.push((BItem::Via(v.id), v.at, v.drill / 2));
        }
        for p in board.all_pads() {
            if let Some(d) = p.drill {
                holes.push((BItem::Pad(p.footprint, p.index as u32), p.center, d / 2));
            }
        }
        let mut grid: Grid<usize> = Grid::new(crate::geom::mm(2.0));
        for (i, h) in holes.iter().enumerate() {
            grid.insert(i, Rect::new(h.1, h.1).inflate(h.2));
        }
        let radius = rules
            .pair
            .max_value_by(props::HOLE_TO_HOLE, |v| v.as_len().unwrap_or(0))
            .unwrap_or(0);
        for (i, h) in holes.iter().enumerate() {
            if only.is_some_and(|s| !s.contains(&h.0)) {
                continue;
            }
            for j in grid.query(&Rect::new(h.1, h.1).inflate(h.2 + radius)) {
                if j == i {
                    continue;
                }
                // The same finding whichever of the two holes an edit reached.
                let (h, o) = (&holes[i.min(j)], &holes[i.max(j)]);
                // Pads of one footprint (connectors) still need hole spacing.
                let gap = h.1.dist(o.1) - (h.2 + o.2) as f64;
                let need = |at: Point| {
                    let place = rules.place_at(g, at);
                    rules.pair_len_in(g, place, h.0, o.0, props::HOLE_TO_HOLE)
                };
                let (a, b) = (need(h.1), need(o.1));
                let Set {
                    value: req,
                    rule,
                    source,
                } = if b.value > a.value { b } else { a };
                if super::short_of(gap, req) {
                    self.put(DrcFinding {
                        code: "hole-to-hole".into(),
                        severity: Severity::Error,
                        items: key_items(vec![h.0, o.0]),
                        layer: None,
                        at: h.1.min(o.1),
                        actual: Some(gap.max(0.0)),
                        required: Some(req as f64),
                        rule,
                        source,
                        message: format!("holes {:.4} mm apart", gap.max(0.0) * 1e-6),
                    });
                }
            }
        }
    }
}

/// The smallest drill allowed for `o`, by the rules where it is drilled.
fn hole_min(rules: &BoardRules, g: &BoardGraph, o: BItem, at: Point) -> Set<Coord> {
    rules
        .len_in(g, rules.place_at(g, at), o, props::HOLE_MIN)
        .unwrap_or_default()
}

/// The part of `prim` in `place`, or all of it.
pub(super) fn part_in(g: &BoardGraph, place: Option<usize>, prim: &Prim) -> Option<Prim> {
    match place {
        None => Some(prim.clone()),
        Some(k) => g.places().part(k, prim),
    }
}

pub(super) fn clearance_finding(
    items: Vec<BItem>,
    layer: CopperIndex,
    at: Point,
    gap: f64,
    req: Coord,
    rule: String,
    source: SourceKey,
) -> DrcFinding {
    DrcFinding {
        code: "clearance".into(),
        severity: Severity::Error,
        items: key_items(items),
        layer: Some(layer),
        at,
        actual: Some(gap.max(0.0)),
        required: Some(req as f64),
        rule,
        source,
        message: {
            let (g, r) = super::mm_pair(gap, req);
            format!("clearance {g} mm < {r} mm")
        },
    }
}
