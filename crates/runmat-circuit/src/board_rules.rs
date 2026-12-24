//! Board design rules through `runmat-rules`.
//!
//! [`BoardGraph`] presents a [`Board`] as a selector item graph:
//!
//! | Kind | Matches also | Name (`#…`) | Classes (`.…`) | Attributes | Parent |
//! |---|---|---|---|---|---|
//! | `net` | | net name | its net class | `class`, `name` | — |
//! | `footprint` | `component` | designator | `top`/`bottom`, `smd`/`tht` | `ref`, `value`, `package`, `side`, `locked`, properties | — |
//! | `pad` | `copper` | `U1.3` | `smd`, `tht`, `npth`, `connector`, `thermal` | `name`, `net`, `width`, `height`, `drill` | footprint |
//! | `track`, `arc` | `copper` (`arc` is also `track`) | — | — | `width`, `layer`, `net`, `length` | — |
//! | `via` | `copper` | — | `through`/`blind`/`buried`/`micro` | `diameter`, `drill`, `from`, `to`, `net` | — |
//! | `zone` | `copper` | zone name | — | `priority`, `net`, `layer` | — |
//! | `edge` | | `edge` | — | — | — (the board outline, for edge clearance) |
//!
//! Pseudo-classes: `:net-class(a, b…)`, `:net(name…)` (a trailing `*` is a prefix match),
//! `:layer(outer|inner|top|bottom|<name>…)`, `:side(top|bottom)`, `:diff-pair`,
//! `:in-room(name)`, `:in-region(name…)` and `:in-bend(name…)` ([`regional`]).
//!
//! Single-item properties (see [`props`]) and pair properties (clearances) are evaluated
//! with the shared precedence of `runmat-rules`; [`BoardRules::new`] seeds every property
//! with the board's [`FabLimits`] as the default, so every lookup has a value and an
//! explanation.

use crate::geom::{Coord, Point};
use crate::layer_set::CopperIndex;
use crate::layout::{Board, FabLimits, ItemId, Layer, NetId, ViaKind};
use crate::library::PadKind;
use crate::units::RegistryUnits;
use runmat_rules::{
    AttrValue, Cascade, Dim, ItemGraph, PairCascade, PairRule, PseudoArg, Quantity, Rule, Schema,
    Selector, SelectorError, SourceKey, SourceOrder,
};
use std::collections::{BTreeMap, BTreeSet};

mod graph;
pub mod regional;

pub use graph::{BoardGraph, TrackProbe, PROBE_TRACK};

/// Item key in the board graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BItem {
    Edge,
    Net(u32),
    Footprint(ItemId),
    Pad(ItemId, u32),
    Track(ItemId),
    Via(ItemId),
    Zone(ItemId),
    /// A stackup, region, bend, coverlay, stiffener or fold statement.
    Flex(crate::flex::Subject),
}

#[derive(Clone, Debug, PartialEq)]
pub enum RuleValue {
    Len(Coord),
    Num(f64),
    Int(i64),
    Bool(bool),
    Text(String),
    ViaKinds(Vec<ViaKind>),
    /// A delay, in picoseconds (`300 ps`, `0.3 ns`).
    Time(f64),
}

impl RuleValue {
    pub fn as_len(&self) -> Option<Coord> {
        match self {
            RuleValue::Len(v) => Some(*v),
            _ => None,
        }
    }
    pub fn num(&self) -> Option<f64> {
        match self {
            RuleValue::Num(v) => Some(*v),
            RuleValue::Int(v) => Some(*v as f64),
            RuleValue::Len(v) => Some(*v as f64),
            RuleValue::Time(v) => Some(*v),
            _ => None,
        }
    }
    /// A delay in ps, if the value is one.
    pub fn as_time(&self) -> Option<f64> {
        match self {
            RuleValue::Time(v) => Some(*v),
            _ => None,
        }
    }
    pub fn int(&self) -> Option<i64> {
        match self {
            RuleValue::Int(v) => Some(*v),
            _ => None,
        }
    }
    pub fn text(&self) -> Option<&str> {
        match self {
            RuleValue::Text(v) => Some(v),
            _ => None,
        }
    }
}

/// Property names.
pub mod props {
    pub const TRACK_WIDTH: &str = "track_width";
    pub const TRACK_WIDTH_MIN: &str = "track_width_min";
    pub const TRACK_WIDTH_MAX: &str = "track_width_max";
    pub const VIA_DIAMETER: &str = "via_diameter";
    pub const VIA_DRILL: &str = "via_drill";
    pub const ANNULAR_MIN: &str = "annular_min";
    pub const HOLE_MIN: &str = "hole_min";
    pub const VIA_TYPES: &str = "via_types";
    pub const DIFF_GAP: &str = "diff_gap";
    pub const DIFF_WIDTH: &str = "diff_width";
    pub const DIFF_UNCOUPLED_MAX: &str = "diff_uncoupled_max";
    pub const LENGTH_MIN: &str = "length_min";
    pub const LENGTH_MAX: &str = "length_max";
    pub const SKEW_MAX: &str = "skew_max";
    pub const MATCH_GROUP: &str = "match_group";
    /// A match group's target, a length or a delay (see [`crate::high_speed::groups`]).
    pub const MATCH_TARGET: &str = "match_target";
    /// How far a member may sit from its group's target, a length or a delay.
    pub const MATCH_TOLERANCE: &str = "match_tolerance";
    /// Whether a net's signal continues through two-pin series parts
    /// ([`crate::high_speed::signals`]).
    pub const THROUGH_PARTS: &str = "through_parts";
    /// A series part's own delay, counted in the signal through it.
    pub const THROUGH_DELAY: &str = "through_delay";
    /// A net class's copper etch factor (thickness over a side's undercut), for the
    /// field-solved cross-section ([`crate::high_speed::cross_section`]).
    pub const ETCH_FACTOR: &str = "etch_factor";
    /// The longest via stub allowed on a net (see [`crate::high_speed::stubs`]).
    pub const STUB_MAX: &str = "stub_max";
    /// Whether a net's via stubs are back-drilled from the board surface.
    pub const BACKDRILL: &str = "backdrill";
    /// The barrel a back-drill leaves past its must-not-cut layer.
    pub const BACKDRILL_STUB: &str = "backdrill_stub";
    /// How much wider a back-drill is than the via's drill.
    pub const BACKDRILL_OVERSIZE: &str = "backdrill_oversize";
    /// Whether a net's tracks are checked over their reference planes (controlled nets are by
    /// default; see [`crate::high_speed::return_path`]).
    pub const RETURN_PATH: &str = "return_path";
    /// The longest stretch a checked track may run over no reference-plane copper.
    pub const RETURN_GAP_MAX: &str = "return_gap_max";
    pub const IMPEDANCE: &str = "impedance";
    /// A pair's differential impedance target, Ω (see [`crate::high_speed::controlled`]).
    pub const DIFF_IMPEDANCE: &str = "diff_impedance";
    pub const THERMAL_GAP: &str = "thermal_gap";
    pub const SPOKE_WIDTH: &str = "spoke_width";
    pub const SPOKE_MIN: &str = "spoke_min";
    pub const ZONE_CONNECT: &str = "zone_connect";
    /// How far a pad's solder-mask opening grows past the pad (negative shrinks it); a pad's
    /// own mask margin wins, and 0.05 mm is the default under every rule.
    pub const MASK_EXPANSION: &str = "mask_expansion";
    // Pair properties.
    pub const CLEARANCE: &str = "clearance";
    pub const HOLE_TO_HOLE: &str = "hole_to_hole";
    pub const SILK_CLEARANCE: &str = "silk_clearance";
    pub const COURTYARD_CLEARANCE: &str = "courtyard_clearance";
    pub const EDGE_CLEARANCE: &str = "edge_clearance";
}

/// The kinds of rule Rules writes (`board.rules`), each with the property its value sets.
/// Clearance and silk are pair properties, written `between` the selection and everything.
pub const RULE_KINDS: &[(&str, &str)] = &[
    ("clearance", props::CLEARANCE),
    ("width", props::TRACK_WIDTH),
    ("via", props::VIA_DIAMETER),
    ("diff_pair", props::DIFF_GAP),
    ("length", props::LENGTH_MAX),
    ("impedance", props::IMPEDANCE),
    ("plane", props::THERMAL_GAP),
    ("mask", props::MASK_EXPANSION),
    ("silk", props::SILK_CLEARANCE),
];

/// Whether `prop` is a pair property (a clearance between two items).
pub fn is_pair_property(prop: &str) -> bool {
    matches!(
        prop,
        props::CLEARANCE
            | props::HOLE_TO_HOLE
            | props::SILK_CLEARANCE
            | props::COURTYARD_CLEARANCE
            | props::EDGE_CLEARANCE
    )
}

/// The priority net-class rules start from (see [`Board::rule_specs`]): below any written
/// rule's, so a board rule of the same specificity overrides a class.
pub const NET_CLASS_PRIORITY: i32 = -1000;

/// The schema rule selectors are validated against.
pub fn schema() -> Schema {
    let len = runmat_rules::AttrType::Num(Dim::LENGTH);
    Schema::new()
        .kinds(&[
            "edge",
            "net",
            "footprint",
            "component",
            "pad",
            "track",
            "arc",
            "via",
            "zone",
            "copper",
        ])
        .attr("net", runmat_rules::AttrType::Str)
        .attr("class", runmat_rules::AttrType::Str)
        .attr("name", runmat_rules::AttrType::Str)
        .attr("ref", runmat_rules::AttrType::Str)
        .attr("value", runmat_rules::AttrType::Str)
        .attr("package", runmat_rules::AttrType::Str)
        .attr("side", runmat_rules::AttrType::Str)
        .attr("locked", runmat_rules::AttrType::Bool)
        .attr("width", len)
        .attr("height", len)
        .attr("drill", len)
        .attr("diameter", len)
        .attr("length", len)
        .attr("layer", runmat_rules::AttrType::Str)
        .attr("from", runmat_rules::AttrType::Num(Dim::NONE))
        .attr("to", runmat_rules::AttrType::Num(Dim::NONE))
        .attr("priority", runmat_rules::AttrType::Num(Dim::NONE))
        .pseudo("net-class", 1, 32)
        .pseudo("net", 1, 64)
        .pseudo("layer", 1, usize::MAX)
        .pseudo("side", 1, 1)
        .pseudo("diff-pair", 0, 0)
        .pseudo("in-room", 1, 8)
        .pseudo(regional::IN_REGION, 1, 32)
        .pseudo(regional::IN_BEND, 1, 32)
}

/// A rule as authored (front ends build these).
#[derive(Clone, Debug, PartialEq)]
pub struct RuleSpec {
    pub id: String,
    pub selector: String,
    /// Second selector for pair rules.
    pub other: Option<String>,
    pub priority: i32,
    pub source: SourceKey,
    pub order: SourceOrder,
    pub decls: Vec<(String, RuleValue)>,
}

impl RuleSpec {
    pub fn single(id: &str, selector: &str) -> Self {
        RuleSpec {
            id: id.into(),
            selector: selector.into(),
            other: None,
            priority: 0,
            source: SourceKey::default(),
            order: SourceOrder::default(),
            decls: vec![],
        }
    }
    pub fn pair(id: &str, a: &str, b: &str) -> Self {
        RuleSpec {
            other: Some(b.into()),
            ..RuleSpec::single(id, a)
        }
    }
    pub fn set(mut self, p: &str, v: RuleValue) -> Self {
        self.decls.push((p.into(), v));
        self
    }
    pub fn at(mut self, source: SourceKey, order: SourceOrder) -> Self {
        self.source = source;
        self.order = order;
        self
    }
    pub fn priority(mut self, p: i32) -> Self {
        self.priority = p;
        self
    }
}

/// Compiled board rules: single-item cascade plus pair cascade.
pub struct BoardRules {
    pub single: Cascade<RuleValue, BItem>,
    pub pair: PairCascade<RuleValue, BItem>,
    pub specs: Vec<RuleSpec>,
    /// The rule a property falls back to when no rule sets it: the layout's `limits` value
    /// (`limits.clearance` at its text) or, when the layout doesn't write it, RunMat's default
    /// rule set (`default.clearance`, no source).
    pub defaults: BTreeMap<&'static str, (String, SourceKey)>,
    /// Whether any rule names a region or a bend, so values may differ along an item.
    pub regional: bool,
}

/// The `limits` key behind each property's default, if a limit sets it.
pub const LIMIT_OF: [(&str, &str); 7] = [
    (props::CLEARANCE, "clearance"),
    (props::TRACK_WIDTH_MIN, "track"),
    (props::HOLE_MIN, "drill"),
    (props::ANNULAR_MIN, "annular"),
    (props::HOLE_TO_HOLE, "hole_to_hole"),
    (props::EDGE_CLEARANCE, "copper_to_edge"),
    (props::SILK_CLEARANCE, "silk_to_pad"),
];

/// The name of RunMat's default rule set, the origin of every value a layout doesn't write.
pub const DEFAULT_RULE_SET: &str = "RunMat default limits";

fn default_origins(limits: &FabLimits) -> BTreeMap<&'static str, (String, SourceKey)> {
    let defaults = [
        props::CLEARANCE,
        props::TRACK_WIDTH_MIN,
        props::TRACK_WIDTH,
        props::TRACK_WIDTH_MAX,
        props::VIA_DIAMETER,
        props::VIA_DRILL,
        props::ANNULAR_MIN,
        props::HOLE_MIN,
        props::VIA_TYPES,
        props::SPOKE_MIN,
        props::HOLE_TO_HOLE,
        props::SILK_CLEARANCE,
        props::COURTYARD_CLEARANCE,
        props::EDGE_CLEARANCE,
    ];
    defaults
        .into_iter()
        .map(|prop| {
            let written = LIMIT_OF
                .iter()
                .find(|(p, _)| *p == prop)
                .and_then(|(_, key)| Some((*key, limits.sources.get(*key)?)));
            let origin = match written {
                Some((key, src)) => (format!("limits.{key}"), src.clone()),
                None => (format!("default.{prop}"), SourceKey::default()),
            };
            (prop, origin)
        })
        .collect()
}

impl BoardRules {
    /// The rules a board is checked against: its limits, its net classes and its own rules
    /// ([`Board::rule_specs`]).
    pub fn for_board(board: &Board) -> (BoardRules, Vec<(String, SelectorError)>) {
        BoardRules::new(&board.limits, &board.rule_specs())
    }

    /// Compiles rules; selector errors (syntax or schema) are returned per rule id.
    pub fn new(
        limits: &FabLimits,
        specs: &[RuleSpec],
    ) -> (BoardRules, Vec<(String, SelectorError)>) {
        let u = RegistryUnits;
        let schema = schema();
        let mut single: Cascade<RuleValue, BItem> = Cascade::new();
        let mut pair: PairCascade<RuleValue, BItem> = PairCascade::new();
        let l = |v| Some(RuleValue::Len(v));
        single.register_property(props::TRACK_WIDTH_MIN, false, l(limits.min_track));
        single.register_property(
            props::TRACK_WIDTH,
            false,
            l(limits.min_track.max(crate::geom::mm(0.2))),
        );
        single.register_property(props::TRACK_WIDTH_MAX, false, None);
        single.register_property(
            props::VIA_DIAMETER,
            false,
            l(limits.min_via_diameter.max(crate::geom::mm(0.6))),
        );
        single.register_property(
            props::VIA_DRILL,
            false,
            l(limits.min_drill.max(crate::geom::mm(0.3))),
        );
        single.register_property(props::ANNULAR_MIN, false, l(limits.min_annular));
        single.register_property(props::HOLE_MIN, false, l(limits.min_drill));
        single.register_property(
            props::VIA_TYPES,
            false,
            Some(RuleValue::ViaKinds(vec![
                ViaKind::Through,
                ViaKind::Blind,
                ViaKind::Buried,
                ViaKind::Micro,
            ])),
        );
        single.register_property(props::DIFF_GAP, false, None);
        single.register_property(props::DIFF_WIDTH, false, None);
        single.register_property(props::DIFF_UNCOUPLED_MAX, false, None);
        single.register_property(props::LENGTH_MIN, false, None);
        single.register_property(props::LENGTH_MAX, false, None);
        single.register_property(props::SKEW_MAX, false, None);
        single.register_property(props::MATCH_GROUP, false, None);
        single.register_property(props::MATCH_TARGET, false, None);
        single.register_property(props::MATCH_TOLERANCE, false, None);
        single.register_property(props::THROUGH_PARTS, false, None);
        single.register_property(props::THROUGH_DELAY, false, None);
        single.register_property(props::ETCH_FACTOR, false, None);
        single.register_property(props::STUB_MAX, false, None);
        single.register_property(props::BACKDRILL, false, None);
        single.register_property(props::BACKDRILL_STUB, false, None);
        single.register_property(props::BACKDRILL_OVERSIZE, false, None);
        single.register_property(props::RETURN_PATH, false, None);
        single.register_property(props::RETURN_GAP_MAX, false, None);
        single.register_property(props::IMPEDANCE, false, None);
        single.register_property(props::DIFF_IMPEDANCE, false, None);
        single.register_property(props::THERMAL_GAP, true, None);
        single.register_property(props::SPOKE_WIDTH, true, None);
        single.register_property(props::SPOKE_MIN, true, Some(RuleValue::Int(2)));
        single.register_property(props::ZONE_CONNECT, true, None);
        single.register_property(props::MASK_EXPANSION, false, None);
        pair.set_default(props::CLEARANCE, RuleValue::Len(limits.min_clearance));
        pair.set_default(props::HOLE_TO_HOLE, RuleValue::Len(limits.min_hole_to_hole));
        pair.set_default(
            props::SILK_CLEARANCE,
            RuleValue::Len(limits.min_silk_to_pad),
        );
        pair.set_default(props::COURTYARD_CLEARANCE, RuleValue::Len(0));
        pair.set_default(
            props::EDGE_CLEARANCE,
            RuleValue::Len(limits.min_copper_to_edge),
        );
        let mut errs = Vec::new();
        for s in specs {
            let parse =
                |t: &str, errs: &mut Vec<(String, SelectorError)>| match Selector::parse(t, &u) {
                    Ok(sel) => {
                        let v = sel.validate(&schema);
                        if v.is_empty() {
                            Some(sel)
                        } else {
                            errs.extend(v.into_iter().map(|e| (s.id.clone(), e)));
                            None
                        }
                    }
                    Err(e) => {
                        errs.push((s.id.clone(), e));
                        None
                    }
                };
            let Some(a) = parse(&s.selector, &mut errs) else {
                continue;
            };
            match &s.other {
                None => {
                    let mut r = Rule::new(&s.id, a)
                        .priority(s.priority)
                        .at(s.source.clone(), s.order);
                    for (p, v) in &s.decls {
                        r = r.set(p.clone(), v.clone());
                    }
                    single.push_rule(r);
                }
                Some(o) => {
                    let Some(b) = parse(o, &mut errs) else {
                        continue;
                    };
                    let mut r = PairRule::new(&s.id, a, b)
                        .priority(s.priority)
                        .at(s.source.clone(), s.order);
                    for (p, v) in &s.decls {
                        r = r.set(p.clone(), v.clone());
                    }
                    pair.push_rule(r);
                }
            }
        }
        (
            BoardRules {
                single,
                pair,
                specs: specs.to_vec(),
                defaults: default_origins(limits),
                regional: specs.iter().any(|s| !s.places_named().is_empty()),
            },
            errs,
        )
    }

    pub fn rebuild(&mut self, g: &BoardGraph) {
        self.single.rebuild(g);
        self.pair.rebuild(g);
    }

    pub fn len(&self, g: &BoardGraph, it: BItem, prop: &str) -> Option<Coord> {
        self.single
            .resolve(g, it, prop)
            .and_then(|r| r.value.as_len())
    }
    pub fn value(&self, g: &BoardGraph, it: BItem, prop: &str) -> Option<RuleValue> {
        self.single.resolve(g, it, prop).map(|r| r.value)
    }
    pub fn pair_len(&self, a: BItem, b: BItem, prop: &str) -> Coord {
        self.pair_len_id(a, b, self.pair.prop_id(prop))
    }
    /// [`BoardRules::pair_len`] by interned property id: a memo lookup, no allocation.
    pub fn pair_len_id(&self, a: BItem, b: BItem, prop: runmat_rules::PropId) -> Coord {
        self.pair.with_resolved(a, b, prop, |r| {
            r.and_then(|r| r.value.as_len()).unwrap_or(0)
        })
    }
    /// The rule matches of a track about to be placed (for routers).
    pub fn probe(&self, board: &Board, p: TrackProbe) -> runmat_rules::Probe {
        self.pair.probe(
            &BoardGraph::new(board, &[]).probe(p),
            BItem::Track(PROBE_TRACK),
        )
    }
    /// The value of `prop` on a track about to be placed: the best rule whose selector the
    /// probe matches (by specificity, then priority, then source order), as the cascade ranks
    /// them. A class's per-layer impedance widths reach routers this way.
    pub fn probe_value(&self, board: &Board, p: TrackProbe, prop: &str) -> Option<RuleValue> {
        let g = BoardGraph::new(board, &[]).probe(p);
        let it = BItem::Track(PROBE_TRACK);
        self.single
            .rules()
            .filter_map(|(h, r)| {
                let d = r.declared(prop)?;
                let s = r.selector.matches(&g, it)?;
                Some(((s, r.priority, r.order, h), d.value.clone()))
            })
            .max_by(|a, b| a.0.cmp(&b.0))
            .map(|(_, v)| v)
    }
    /// The track width `net` takes on `layer`: its rules' `track_width` there (a class's
    /// impedance width on that layer, else its class or board width), else `fallback`.
    pub fn width_on(
        &self,
        board: &Board,
        net: Option<NetId>,
        layer: CopperIndex,
        fallback: Coord,
    ) -> Coord {
        self.probe_value(
            board,
            TrackProbe {
                net,
                layer,
                width: fallback,
            },
            props::TRACK_WIDTH,
        )
        .and_then(|v| v.as_len())
        .unwrap_or(fallback)
    }
    /// The via `net` takes, (drill, diameter), from its rules' `via_drill` and `via_diameter`
    /// (its class's, else the board's), when both are set.
    pub fn via_for(&self, board: &Board, net: Option<NetId>) -> Option<(Coord, Coord)> {
        let probe = TrackProbe {
            net,
            layer: 0,
            width: 0,
        };
        let get = |p| self.probe_value(board, probe, p).and_then(|v| v.as_len());
        Some((get(props::VIA_DRILL)?, get(props::VIA_DIAMETER)?))
    }
    /// A pair's width and gap on `layer`, from its rules (`diff_width`, `diff_gap`), if set.
    pub fn pair_on(
        &self,
        board: &Board,
        net: NetId,
        layer: CopperIndex,
    ) -> (Option<Coord>, Option<Coord>) {
        let probe = TrackProbe {
            net: Some(net),
            layer,
            width: 0,
        };
        let get = |p| self.probe_value(board, probe, p).and_then(|v| v.as_len());
        (get(props::DIFF_WIDTH), get(props::DIFF_GAP))
    }
    /// A pair length between a probed track and an item.
    pub fn probe_len(&self, p: &runmat_rules::Probe, other: BItem, prop: &str) -> Coord {
        self.pair
            .resolve_probe(p, other, prop)
            .and_then(|r| r.value.as_len())
            .unwrap_or(0)
    }
    /// Largest clearance any rule can require: the spatial query radius.
    pub fn max_clearance(&self) -> Coord {
        self.pair
            .max_value_by(props::CLEARANCE, |v| v.as_len().unwrap_or(0))
            .unwrap_or(0)
    }
    /// The rule id and source that set a pair value, for findings.
    pub fn pair_origin(&self, a: BItem, b: BItem, prop: &str) -> (String, SourceKey) {
        match self.pair.resolve(a, b, prop).and_then(|r| r.rule) {
            Some(w) => (w.rule_id, w.source),
            None => self.default_origin(prop),
        }
    }
    pub fn single_origin(&self, g: &BoardGraph, it: BItem, prop: &str) -> (String, SourceKey) {
        match self.single.resolve(g, it, prop).map(|r| r.origin) {
            Some(runmat_rules::Origin::Rule {
                rule_id, source, ..
            }) => (rule_id, source),
            Some(runmat_rules::Origin::Inherited { origin, .. }) => match *origin {
                runmat_rules::Origin::Rule {
                    rule_id, source, ..
                } => (rule_id, source),
                _ => self.default_origin(prop),
            },
            _ => self.default_origin(prop),
        }
    }
    /// The origin of `prop`'s value when no rule sets it (see [`BoardRules::defaults`]).
    pub fn default_origin(&self, prop: &str) -> (String, SourceKey) {
        self.defaults
            .get(prop)
            .cloned()
            .unwrap_or_else(|| (format!("default.{prop}"), SourceKey::default()))
    }
    /// Whether `rule` is a fallback value (a `limits` entry or RunMat's default), not a rule.
    pub fn is_fallback(rule: &str) -> bool {
        rule.starts_with("limits.") || rule.starts_with("default.")
    }
    /// Whether `rule` applies board-wide by net (a fallback or a net class) rather than being
    /// written for particular items.
    pub fn is_board_wide(rule: &str) -> bool {
        BoardRules::is_fallback(rule) || rule.starts_with("net_class.")
    }
}

/// Layer of a technical item, for silk checks.
pub fn silk_layer(side: crate::layout::Side) -> Layer {
    Layer::Silk(side)
}

/// Helper so callers can name points in rules tests.
pub fn pt(x: f64, y: f64) -> Point {
    Point::mm(x, y)
}
