//! Checks for rules that name a region or a bend: each part of an item takes the rules of the
//! place it is in ([`crate::board_rules::regional`]).
//!
//! | Code | Checks |
//! |---|---|
//! | `rule-conflict` | rules that no track of a net can meet in one place, found before routing |

use super::copper::{clearance_finding, part_in};
use super::*;
use crate::board_rules::regional::Set;
use crate::board_rules::{props, TrackProbe, PROBE_TRACK};
use crate::geom::poly::{rect_ring, PolySet};
use crate::geom::Rect;
use crate::layout::Track;

/// The worst of the gaps found so far: the one shortest of its rule.
#[derive(Default)]
struct Worst(Option<(f64, Set<Coord>, Point)>);

impl Worst {
    fn see(&mut self, gap: f64, need: Set<Coord>, at: Point) {
        let short = need.value as f64 - gap;
        let worse = |w: &(f64, Set<Coord>, Point)| short > w.1.value as f64 - w.0;
        if short_of(gap, need.value) && self.0.as_ref().is_none_or(worse) {
            self.0 = Some((gap, need, at));
        }
    }
    fn finding(self, items: Vec<BItem>, layer: CopperIndex) -> Option<DrcFinding> {
        let (gap, need, at) = self.0?;
        Some(clearance_finding(
            items,
            layer,
            at,
            gap,
            need.value,
            need.rule,
            need.source,
        ))
    }
}

impl Drc {
    pub(super) fn track_width(
        &mut self,
        rules: &BoardRules,
        g: &BoardGraph,
        tr: &Track,
        place: Option<usize>,
    ) {
        let o = BItem::Track(tr.id);
        let min = rules.len_in(g, place, o, props::TRACK_WIDTH_MIN);
        let max = rules.len_in(g, place, o, props::TRACK_WIDTH_MAX);
        let broken = min
            .filter(|m| tr.width < m.value)
            .or(max.filter(|m| tr.width > m.value));
        let Some(limit) = broken else { return };
        let at = place
            .and_then(|k| Some(g.places().part(k, tr.prims().first()?)?.anchor()))
            .unwrap_or(tr.endpoints().0);
        self.put(DrcFinding {
            code: "track-width".into(),
            severity: Severity::Error,
            items: vec![o],
            layer: Some(tr.layer),
            at,
            actual: Some(tr.width as f64),
            required: Some(limit.value as f64),
            rule: limit.rule,
            source: limit.source,
            message: format!("track width {:.4} mm", tr.width as f64 * 1e-6),
        });
    }

    /// Clearance between two items whose rules differ along them: each part of each against
    /// the whole of the other.
    pub(super) fn clearance_along(
        &self,
        rules: &BoardRules,
        g: &BoardGraph,
        a: &CPrim,
        b: &CPrim,
        layer: CopperIndex,
    ) -> Option<DrcFinding> {
        let whole = a.prim.gap(&b.prim);
        if !short_of(whole, rules.max_clearance()) {
            return None;
        }
        let one_footprint =
            matches!((a.owner, b.owner), (BItem::Pad(x, _), BItem::Pad(y, _)) if x == y);
        let mut worst = Worst::default();
        for (x, y) in [(a, b), (b, a)] {
            for k in g.places_of(x.owner) {
                let mut need = rules.pair_len_in(g, Some(k), a.owner, b.owner, props::CLEARANCE);
                if one_footprint && BoardRules::is_board_wide(&need.rule) {
                    need.value = 1;
                }
                if !short_of(whole, need.value) {
                    continue;
                }
                if let Some(part) = part_in(g, Some(k), &x.prim) {
                    worst.see(part.gap(&y.prim).max(whole), need, part.anchor());
                }
            }
        }
        worst.finding(vec![a.owner, b.owner], layer)
    }

    /// [`Drc::clearance_along`] between an item and a pour.
    pub(super) fn pour_clearance_along(
        &self,
        board: &Board,
        rules: &BoardRules,
        g: &BoardGraph,
        p: &CPrim,
        z: &ZoneFill,
    ) -> Option<DrcFinding> {
        let mut worst = Worst::default();
        let need = |k| rules.pair_len_in(g, Some(k), p.owner, z.zone, props::CLEARANCE);
        for k in g.places_of(p.owner) {
            let Some(part) = part_in(g, Some(k), &p.prim) else {
                continue;
            };
            let need = need(k);
            let pr = z.edges.probe(&part, need.value);
            let gap = if pr.inside == Some(true) { 0.0 } else { pr.gap };
            worst.see(gap, need, part.anchor());
        }
        let near = p.prim.bbox().inflate(rules.max_clearance());
        let BItem::Zone(id) = z.zone else { return None };
        let fill = board.zones.get(&id).and_then(|z2| z2.fill.get(&z.layer));
        for k in g.places().near(&near) {
            let Some(fill) = fill else { break };
            let window = PolySet::from_rings(vec![rect_ring(near)]);
            let there = fill
                .intersection(&window)
                .intersection(&g.places().places[k].area);
            if !there.is_empty() {
                let gap = p.prim.gap(&Prim::polygon(there.rings()));
                worst.see(gap, need(k), p.prim.anchor());
            }
        }
        worst.finding(vec![p.owner, z.zone], z.layer)
    }

    /// Clearance between two pours whose rules differ along them.
    pub(super) fn pours_along(
        &self,
        rules: &BoardRules,
        g: &BoardGraph,
        a: &ZoneFill,
        b: &ZoneFill,
    ) -> Option<DrcFinding> {
        let radius = rules.max_clearance();
        let mut worst = Worst::default();
        for (x, y) in [(a, b), (b, a)] {
            x.edges.visit_near(&y.edges.bbox().inflate(radius), |p, q| {
                if !y.edges.any_near(&Rect::from_points([p, q]).inflate(radius)) {
                    return;
                }
                for (k, p, q) in g.places().pieces(p, q) {
                    let need = rules.pair_len_in(g, Some(k), a.zone, b.zone, props::CLEARANCE);
                    let gap = y.edges.probe(&Prim::segment(p, q, 0), need.value).gap;
                    worst.see(gap, need, p);
                }
            });
        }
        worst.finding(vec![a.zone, b.zone], a.layer)
    }

    /// Rules no track can meet: checked for each net on each layer of each place, whether or
    /// not it is routed.
    pub(super) fn rule_conflicts(
        board: &Board,
        rules: &BoardRules,
        pairs: &[(NetId, NetId)],
    ) -> Vec<DrcFinding> {
        let mut out = Vec::new();
        if !rules.regional {
            return out;
        }
        let mut g = BoardGraph::new(board, pairs);
        let count = g.places().places.len();
        let mm = |v: Coord| crate::geom::to_mm(v);
        for net in (0..board.nets.len() as u32).map(NetId) {
            let partner = pairs.iter().find_map(|&(p, n)| (p == net).then_some(n));
            for k in 0..count {
                let region = g.places().places[k].region.clone();
                let foils = match g.construction().areas.iter().find(|a| a.name == region) {
                    Some(a) => a.foils.clone(),
                    None => continue,
                };
                let at = crate::flex::construction::inside(&g.places().places[k].area);
                for layer in foils {
                    g.probe = Some(TrackProbe {
                        net: Some(net),
                        layer,
                        width: 0,
                    });
                    let t = BItem::Track(PROBE_TRACK);
                    let len = |p| rules.len_in(&g, Some(k), t, p);
                    let mut conflict = |actual: Coord, need: Set<Coord>, what: String| {
                        out.push(DrcFinding {
                            code: "rule-conflict".into(),
                            severity: Severity::Error,
                            items: vec![BItem::Net(net.0)],
                            layer: Some(layer),
                            at,
                            actual: Some(actual as f64),
                            required: Some(need.value as f64),
                            rule: need.rule,
                            source: need.source,
                            message: format!(
                                "no track of `{}` can meet the rules in `{region}`: {what}",
                                board.net_name(net)
                            ),
                        });
                    };
                    let min = len(props::TRACK_WIDTH_MIN).unwrap_or_default();
                    let max = len(props::TRACK_WIDTH_MAX);
                    if let Some(max) = max.clone().filter(|m| m.value < min.value) {
                        let what = format!(
                            "{} mm at most ({}) and {} mm at least",
                            mm(max.value),
                            max.rule,
                            mm(min.value)
                        );
                        conflict(max.value, min.clone(), what);
                    }
                    if partner.is_some() {
                        if let Some(w) = len(props::DIFF_WIDTH) {
                            let bound = Some(min)
                                .filter(|m| w.value < m.value)
                                .or(max.filter(|m| w.value > m.value));
                            if let Some(bound) = bound {
                                let what = format!(
                                    "a pair width of {} mm ({}) outside a track width of {} mm",
                                    mm(w.value),
                                    w.rule,
                                    mm(bound.value)
                                );
                                conflict(w.value, bound, what);
                            }
                        }
                    }
                    if let (Some(n), Some(gap)) = (partner, len(props::DIFF_GAP)) {
                        // Both halves are tracks here, so a rule between tracks counts.
                        let x = rules.pair.probe(&g.in_place(k), t);
                        g.probe = Some(TrackProbe {
                            net: Some(n),
                            layer,
                            width: 0,
                        });
                        let y = rules.pair.probe(&g.in_place(k), t);
                        let clear = rules.pair.resolve_probes(&x, &y, props::CLEARANCE);
                        let value = clear.as_ref().and_then(|c| c.value.as_len()).unwrap_or(0);
                        if gap.value < value {
                            let (rule, source) = clear
                                .and_then(|c| c.rule)
                                .map(|w| (w.rule_id, w.source))
                                .unwrap_or_else(|| rules.default_origin(props::CLEARANCE));
                            let what = format!(
                                "a pair gap of {} mm ({}) under a clearance of {} mm",
                                mm(gap.value),
                                gap.rule,
                                mm(value)
                            );
                            conflict(
                                gap.value,
                                Set {
                                    value,
                                    rule,
                                    source,
                                },
                                what,
                            );
                        }
                    }
                }
            }
        }
        out
    }
}
