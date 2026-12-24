//! Checks whose result rests on more nets than the one they name: matched groups (each member
//! against the longest, through series parts) and controlled tracks over their reference planes'
//! pours. They read what the run already holds, so every run takes them whole.

use super::nets::net_anchor;
use super::*;
use crate::board_rules::{props, BItem, BoardGraph, BoardRules, RuleValue};
use crate::elab::Severity;
use crate::layer_set::CopperIndex;
use crate::layout::{Board, NetId};
use std::collections::BTreeMap;

impl Drc {
    pub(super) fn check_matched(&mut self, board: &Board, rules: &BoardRules, g: &BoardGraph) {
        self.groups = crate::high_speed::groups::groups(board, rules, g, self.routed.timing());
        let mut out = Findings::default();
        self.match_groups(board, rules, g, &mut out);
        return_paths(board, rules, g, &mut out);
        self.matched = out;
    }

    fn match_groups(&self, board: &Board, rules: &BoardRules, g: &BoardGraph, out: &mut Findings) {
        // Match groups.
        let mut groups: BTreeMap<String, Vec<NetId>> = BTreeMap::new();
        for i in 0..board.nets.len() as u32 {
            if let Some(RuleValue::Text(gname)) = rules.value(g, BItem::Net(i), props::MATCH_GROUP)
            {
                groups.entry(gname).or_default().push(NetId(i));
            }
        }
        for (gname, members) in &groups {
            if members.len() < 2 {
                continue;
            }
            let ls: Vec<f64> = members.iter().map(|m| self.routed_length(*m)).collect();
            let spread = ls.iter().cloned().fold(f64::MIN, f64::max)
                - ls.iter().cloned().fold(f64::MAX, f64::min);
            let skew = members
                .iter()
                .filter_map(|m| rules.len(g, BItem::Net(m.0), props::SKEW_MAX))
                .min();
            if let Some(s) = skew {
                if spread > s as f64 {
                    out.put(DrcFinding {
                        code: "skew".into(),
                        severity: Severity::Error,
                        items: key_items(members.iter().map(|m| BItem::Net(m.0)).collect()),
                        layer: None,
                        at: net_anchor(board, members[0]),
                        actual: Some(spread),
                        required: Some(s as f64),
                        rule: gname.clone(),
                        source: SourceKey::default(),
                        message: format!(
                            "match group `{gname}` length spread {:.3} mm",
                            spread * 1e-6
                        ),
                    });
                }
            }
        }
        // Groups with a target or tolerance: each member against the target, in length or
        // delay, through series parts where its rules say so.
        for group in &self.groups {
            let checked = group.members.iter().any(|m| {
                let it = BItem::Net(m.net.0);
                rules.value(g, it, props::MATCH_TARGET).is_some()
                    || rules.value(g, it, props::MATCH_TOLERANCE).is_some()
            });
            if !checked {
                continue;
            }
            let unit = group.basis.unit();
            for m in &group.members {
                use crate::high_speed::groups::Status;
                if matches!(m.status, Status::Matched | Status::Unrouted) {
                    continue;
                }
                out.put(DrcFinding {
                    code: "length-match".into(),
                    severity: Severity::Error,
                    items: vec![BItem::Net(m.net.0)],
                    layer: None,
                    at: net_anchor(board, m.net),
                    actual: Some(m.value),
                    required: Some(group.target),
                    rule: group.rule.clone(),
                    source: group.source.clone(),
                    message: format!(
                        "net `{}` in group `{}` is {:.3} {unit}, {} the {}target {:.3} {unit} by {:.3} {unit} (tolerance {:.3} {unit})",
                        m.name,
                        group.name,
                        m.value,
                        if m.deviation < 0.0 { "short of" } else { "over" },
                        if group.written { "" } else { "longest member's " },
                        group.target,
                        m.deviation.abs(),
                        group.tolerance
                    ),
                });
            }
        }
    }
}

fn return_paths(board: &Board, rules: &BoardRules, g: &BoardGraph, out: &mut Findings) {
    // Controlled tracks over splits and gaps in their reference planes.
    for c in crate::high_speed::return_path::crossings(board, rules, g) {
        use crate::high_speed::return_path::{gap_text, CrossingKind};
        let names = board.stackup.copper_names();
        let name = |l: CopperIndex| names.get(l as usize).cloned().unwrap_or_default();
        let it = BItem::Track(c.track);
        let (rule, source, actual, required, what) = match &c.kind {
            CrossingKind::Split { from, to } => {
                let (rule, source) = rules.single_origin(g, BItem::Net(c.net.0), props::IMPEDANCE);
                (
                    rule,
                    source,
                    None,
                    None,
                    format!(
                        "crosses a split in its reference plane {} (`{}` to `{}`)",
                        name(c.plane),
                        board.net_name(*from),
                        board.net_name(*to)
                    ),
                )
            }
            CrossingKind::Gap { length } => {
                let (rule, source) = rules.single_origin(g, it, props::RETURN_GAP_MAX);
                let max = rules
                    .len(g, it, props::RETURN_GAP_MAX)
                    .unwrap_or(crate::high_speed::return_path::DEFAULT_GAP_MAX);
                (
                    rule,
                    source,
                    Some(*length as f64),
                    Some(max as f64),
                    format!(
                        "runs {} over a gap in its reference plane {}",
                        gap_text(*length),
                        name(c.plane)
                    ),
                )
            }
        };
        let mut items = vec![it, BItem::Net(c.net.0)];
        items.extend(c.zones.iter().map(|&z| BItem::Zone(z)));
        out.put(DrcFinding {
            code: "return-path".into(),
            severity: Severity::Error,
            items: key_items(items),
            layer: Some(c.layer),
            at: c.at,
            actual,
            required,
            rule,
            source,
            message: format!(
                "`{}` on {} {what}; its return current detours around it",
                board.net_name(c.net),
                name(c.layer)
            ),
        });
    }
}
