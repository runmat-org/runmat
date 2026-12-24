//! The board as the rules see it: each item's type, layers, net, class and nesting.

use super::*;
use std::collections::HashMap;
use std::sync::OnceLock;

/// The id of the hypothetical track a router is about to place (see [`BoardGraph::probe`]).
pub const PROBE_TRACK: ItemId = ItemId(u64::MAX);

/// A track not on the board yet: net, layer and width.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackProbe {
    pub net: Option<NetId>,
    pub layer: CopperIndex,
    pub width: Coord,
}

/// The board as an item graph, plus derived membership the pseudo-classes need.
pub struct BoardGraph<'a> {
    pub board: &'a Board,
    pub diff_nets: BTreeSet<u32>,
    /// Answers for `BItem::Track(PROBE_TRACK)` without adding it to the board.
    pub probe: Option<TrackProbe>,
    /// `R1.2` by pad, made when a selector first asks for a pad's name.
    pad_names: OnceLock<HashMap<(ItemId, u32), String>>,
    room_of: BTreeMap<ItemId, Vec<String>>,
    pub(super) place: regional::Where,
}

impl<'a> BoardGraph<'a> {
    pub fn new(board: &'a Board, diff_pairs: &[(NetId, NetId)]) -> Self {
        let mut room_of: BTreeMap<ItemId, Vec<String>> = BTreeMap::new();
        for r in &board.rooms {
            for f in board.footprints.values() {
                let inside = r
                    .members
                    .iter()
                    .any(|m| m == &f.reference || Some(m) == f.component.as_ref())
                    || r.outline.contains(f.at) == Some(true);
                if inside {
                    room_of.entry(f.id).or_default().push(r.name.clone());
                }
            }
        }
        let mut diff_nets = BTreeSet::new();
        for (p, n) in diff_pairs {
            diff_nets.insert(p.0);
            diff_nets.insert(n.0);
        }
        BoardGraph {
            board,
            diff_nets,
            probe: None,
            pad_names: OnceLock::new(),
            room_of,
            place: Default::default(),
        }
    }

    /// The graph answering also for a probe track (not listed in `items`).
    pub fn probe(mut self, p: TrackProbe) -> Self {
        self.probe = Some(p);
        self
    }

    fn pad_names(&self) -> &HashMap<(ItemId, u32), String> {
        self.pad_names.get_or_init(|| {
            let footprints = self.board.footprints.values();
            let pads = footprints.flat_map(|f| {
                let named = f.package.pads.iter().enumerate();
                named.map(|(k, p)| ((f.id, k as u32), format!("{}.{}", f.reference, p.name)))
            });
            pads.collect()
        })
    }

    pub(super) fn probe_of(&self, it: BItem) -> Option<TrackProbe> {
        match it {
            BItem::Track(PROBE_TRACK) => self.probe,
            _ => None,
        }
    }

    pub fn net_of(&self, it: BItem) -> Option<NetId> {
        if let Some(p) = self.probe_of(it) {
            return p.net;
        }
        let b = self.board;
        match it {
            BItem::Net(n) => Some(NetId(n)),
            BItem::Pad(f, k) => {
                let fp = &b.footprints[&f];
                fp.pad_nets.get(&fp.package.pads[k as usize].name).copied()
            }
            BItem::Track(t) => b.tracks[&t].net,
            BItem::Via(v) => b.vias[&v].net,
            BItem::Zone(z) => b.zones[&z].net,
            _ => None,
        }
    }

    fn layers_of(&self, it: BItem) -> Vec<CopperIndex> {
        if let Some(p) = self.probe_of(it) {
            return vec![p.layer];
        }
        let b = self.board;
        let n = b.copper_count();
        match it {
            BItem::Track(t) => vec![b.tracks[&t].layer],
            BItem::Via(v) => b.vias[&v].layers().collect(),
            BItem::Zone(z) => b.zones[&z].layers.clone(),
            BItem::Pad(f, k) => {
                let fp = &b.footprints[&f];
                fp.pad(k as usize, n)
                    .map(|p| p.layers.into_iter().collect())
                    .unwrap_or_default()
            }
            BItem::Footprint(f) => {
                vec![if b.footprints[&f].side == crate::layout::Side::Top {
                    0
                } else {
                    n.saturating_sub(1)
                }]
            }
            _ => vec![],
        }
    }

    pub fn copper_items(&self) -> impl Iterator<Item = BItem> + '_ {
        self.items().into_iter().filter(|i| {
            matches!(
                i,
                BItem::Pad(..) | BItem::Track(_) | BItem::Via(_) | BItem::Zone(_)
            )
        })
    }
}

fn len_attr(v: Coord) -> AttrValue {
    AttrValue::Num(Quantity::length_m(v as f64 * 1e-9))
}

impl ItemGraph for BoardGraph<'_> {
    type Id = BItem;
    fn items(&self) -> Vec<BItem> {
        let b = self.board;
        let mut items = vec![BItem::Edge];
        items.extend((0..b.nets.len() as u32).map(BItem::Net));
        for f in b.footprints.values() {
            items.push(BItem::Footprint(f.id));
            items.extend((0..f.package.pads.len() as u32).map(|k| BItem::Pad(f.id, k)));
        }
        items.extend(b.tracks.keys().map(|k| BItem::Track(*k)));
        items.extend(b.vias.keys().map(|k| BItem::Via(*k)));
        items.extend(b.zones.keys().map(|k| BItem::Zone(*k)));
        items
    }
    fn kind(&self, id: BItem) -> &str {
        match id {
            BItem::Edge => "edge",
            BItem::Net(_) => "net",
            BItem::Footprint(_) => "footprint",
            BItem::Pad(..) => "pad",
            BItem::Track(PROBE_TRACK) if self.probe.is_some() => "track",
            BItem::Track(t) => match self.board.tracks[&t].geom {
                crate::layout::TrackGeom::Segment { .. } => "track",
                crate::layout::TrackGeom::Arc { .. } => "arc",
            },
            BItem::Via(_) => "via",
            BItem::Zone(_) => "zone",
            BItem::Flex(_) => "flex",
        }
    }
    fn is_kind(&self, id: BItem, kind: &str) -> bool {
        let k = self.kind(id);
        k == kind
            || (kind == "copper"
                && matches!(
                    id,
                    BItem::Pad(..) | BItem::Track(_) | BItem::Via(_) | BItem::Zone(_)
                ))
            || (kind == "track" && k == "arc")
            || (kind == "component" && k == "footprint")
    }
    fn name(&self, id: BItem) -> Option<&str> {
        let b = self.board;
        match id {
            BItem::Edge => Some("edge"),
            BItem::Net(n) => b.nets.get(n as usize).map(|n| n.name.as_str()),
            BItem::Footprint(f) => b.footprints.get(&f).map(|f| f.reference.as_str()),
            BItem::Zone(z) => b.zones.get(&z).map(|z| z.name.as_str()),
            BItem::Pad(f, k) => self.pad_names().get(&(f, k)).map(String::as_str),
            _ => None,
        }
    }
    fn has_class(&self, id: BItem, c: &str) -> bool {
        let b = self.board;
        match id {
            BItem::Net(n) => b.nets[n as usize].class.as_deref() == Some(c),
            BItem::Footprint(f) => {
                let fp = &b.footprints[&f];
                match c {
                    "top" => fp.side == crate::layout::Side::Top,
                    "bottom" => fp.side == crate::layout::Side::Bottom,
                    "smd" => fp.package.smd,
                    "tht" => !fp.package.smd,
                    _ => false,
                }
            }
            BItem::Pad(f, k) => {
                let p = &b.footprints[&f].package.pads[k as usize];
                match c {
                    "smd" => p.kind == PadKind::Smd,
                    "tht" => p.kind == PadKind::Tht,
                    "npth" => p.kind == PadKind::Npth,
                    "connector" => p.kind == PadKind::Connector,
                    "thermal" => p.thermal_pad,
                    _ => false,
                }
            }
            BItem::Via(v) => {
                let k = self.via_kind(&b.vias[&v]);
                matches!(
                    (k, c),
                    (ViaKind::Through, "through")
                        | (ViaKind::Blind, "blind")
                        | (ViaKind::Buried, "buried")
                        | (ViaKind::Micro, "micro")
                )
            }
            _ => false,
        }
    }
    fn attr(&self, id: BItem, name: &str) -> Option<AttrValue> {
        let b = self.board;
        let net_name = || self.net_of(id).map(|n| AttrValue::str(b.net_name(n)));
        match (id, name) {
            (_, "net") => net_name(),
            (BItem::Net(n), "class") => b.nets[n as usize].class.clone().map(AttrValue::Str),
            (BItem::Net(n), "name") => Some(AttrValue::str(&b.nets[n as usize].name)),
            (BItem::Footprint(f), _) => {
                let fp = &b.footprints[&f];
                match name {
                    "ref" => Some(AttrValue::str(&fp.reference)),
                    "value" => Some(AttrValue::str(&fp.value)),
                    "package" => Some(AttrValue::str(&fp.package.name)),
                    "side" => Some(AttrValue::str(if fp.side == crate::layout::Side::Top {
                        "top"
                    } else {
                        "bottom"
                    })),
                    "locked" => Some(AttrValue::Bool(fp.locked)),
                    other => fp.properties.get(other).map(AttrValue::str),
                }
            }
            (BItem::Pad(f, k), _) => {
                let p = &b.footprints[&f].package.pads[k as usize];
                let (w, h) = p.shape.size();
                match name {
                    "name" => Some(AttrValue::str(&p.name)),
                    "width" => Some(len_attr(w)),
                    "height" => Some(len_attr(h)),
                    "drill" => p.drill.as_ref().map(|d| len_attr(d.diameter)),
                    _ => None,
                }
            }
            (BItem::Track(PROBE_TRACK), _) if self.probe.is_some() => {
                let p = self.probe.unwrap();
                match name {
                    "width" => Some(len_attr(p.width)),
                    "layer" => Some(AttrValue::str(crate::layout::copper_name(
                        p.layer,
                        b.copper_count(),
                    ))),
                    _ => None,
                }
            }
            (BItem::Track(t), _) => {
                let tr = &b.tracks[&t];
                match name {
                    "width" => Some(len_attr(tr.width)),
                    "layer" => Some(AttrValue::str(crate::layout::copper_name(
                        tr.layer,
                        b.copper_count(),
                    ))),
                    "length" => Some(len_attr(tr.length() as Coord)),
                    _ => None,
                }
            }
            (BItem::Via(v), _) => {
                let via = &b.vias[&v];
                match name {
                    "diameter" => Some(len_attr(via.diameter)),
                    "drill" => Some(len_attr(via.drill)),
                    "from" => Some(AttrValue::Num(Quantity::scalar(via.from as f64))),
                    "to" => Some(AttrValue::Num(Quantity::scalar(via.to as f64))),
                    _ => None,
                }
            }
            (BItem::Zone(z), _) => {
                let zz = &b.zones[&z];
                match name {
                    "priority" => Some(AttrValue::Num(Quantity::scalar(zz.priority as f64))),
                    "name" => Some(AttrValue::str(&zz.name)),
                    _ => None,
                }
            }
            _ => None,
        }
    }
    fn parent(&self, id: BItem) -> Option<BItem> {
        match id {
            BItem::Pad(f, _) => Some(BItem::Footprint(f)),
            _ => None,
        }
    }
    fn children(&self, id: BItem) -> Vec<BItem> {
        match id {
            BItem::Footprint(f) => (0..self.board.footprints[&f].package.pads.len() as u32)
                .map(|k| BItem::Pad(f, k))
                .collect(),
            _ => vec![],
        }
    }
    fn pseudo(&self, id: BItem, name: &str, args: &[PseudoArg]) -> Option<bool> {
        let b = self.board;
        let n = b.copper_count();
        match name {
            "net-class" => {
                let class = self
                    .net_of(id)
                    .and_then(|n| b.nets[n.0 as usize].class.clone());
                Some(args.iter().any(|a| Some(&a.text) == class.as_ref()))
            }
            "net" => {
                let Some(net) = self.net_of(id) else {
                    return Some(false);
                };
                let nm = b.net_name(net);
                Some(args.iter().any(|a| match a.text.strip_suffix('*') {
                    Some(p) => nm.starts_with(p),
                    None => a.text == nm,
                }))
            }
            "layer" => {
                let ls = self.layers_of(id);
                Some(args.iter().any(|a| {
                    ls.iter().any(|&l| match a.text.as_str() {
                        "outer" => l == 0 || l + 1 == n,
                        "inner" => l > 0 && l + 1 < n,
                        "top" => l == 0,
                        "bottom" => l + 1 == n,
                        t => crate::layout::copper_name(l, n) == t,
                    })
                }))
            }
            "side" => {
                let side = match id {
                    BItem::Footprint(f) | BItem::Pad(f, _) => b.footprints[&f].side,
                    _ => return Some(false),
                };
                Some(args.iter().any(|a| {
                    (a.text == "top" && side == crate::layout::Side::Top)
                        || (a.text == "bottom" && side == crate::layout::Side::Bottom)
                }))
            }
            "diff-pair" => Some(
                self.net_of(id)
                    .is_some_and(|n| self.diff_nets.contains(&n.0)),
            ),
            regional::IN_REGION | regional::IN_BEND => {
                Some(self.in_named_place(id, name, args, None))
            }
            "in-room" => {
                let f = match id {
                    BItem::Footprint(f) | BItem::Pad(f, _) => f,
                    _ => return Some(false),
                };
                let rooms = self.room_of.get(&f);
                Some(
                    args.iter()
                        .any(|a| rooms.is_some_and(|r| r.contains(&a.text))),
                )
            }
            _ => None,
        }
    }
}
