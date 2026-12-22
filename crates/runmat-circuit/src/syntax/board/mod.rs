//! The `.circuit.layout` board front end on the shared design grammar.
//!
//! A layout file holds one board: its stackups, outline, rules, nets, placement, copper and
//! annotations, the packages its footprints use, and the `sync { }` section
//! ([`super::layout`]). Every item is one statement, except tracks and vias: a net's copper is
//! one `route` record, its tracks and vias one per line. Every statement but the stackup,
//! route and package blocks is one line, so a board with 10k tracks diffs line by line.
//!
//! ```text
//! import { ctl } from "./ctl.circuit"
//!
//! layout ctl {
//!     stackup main {
//!         finish = ENIG
//!         layer "F.Cu" = { kind = copper, thickness = 0.035 mm, weight = 1, material = copper }
//!         layer core = { kind = core, thickness = 1.51 mm, material = fr4 }
//!         layer "B.Cu" = { kind = copper, thickness = 0.035 mm, weight = 1, material = copper }
//!     }
//!     region flex = { stackup = flex2, outline = [[0, 0], [10, 0], [10, 5]] mm }
//!     bend fold = { from = [2, 0] mm, to = [2, 5] mm, radius = 1 mm, angle = 90 deg, duty = install }
//!     folding = { fixed = R1, steps = [[fold]] }
//!     outline = [[0, 0], [100, 0], [100, 80], [0, 80]] mm
//!     cutout = [[40, 30], [40, 50], [60, 50], [60, 30]] mm
//!     limits = { clearance = 0.15 mm, track = 0.15 mm, via_diameter = 0.45 mm, drill = 0.2 mm, … }
//!     net_class power = { track_width = 0.5 mm, clearance = 0.2 mm }
//!     rule hv = { between = [":net-class(hv)", "*"], clearance = 0.8 mm, priority = 2 }
//!     rule hv_lv = { between = [":net-class(hv)", ":net-class(lv)"], clearance = 1.5 mm }
//!     net GND : power
//!     net "+3V3" : power
//!     net SW
//!     room ch0 = { outline = [[0, 0], [20, 0], [20, 20], [0, 20]] mm, members = [R1, C1] }
//!     footprint R1 = { package = R0402, at = [10.5, 20] mm, rotation = 90 deg, side = bottom, locked = true, pads = { "1" = GND, "2" = SW } }
//!     fiducial FID1 = { at = [3, 3] mm, diameter = 1 mm, opening = 2 mm }
//!     route GND = {
//!         tracks = [
//!             { layer = F.Cu, width = 0.25 mm, from = [10, 20] mm, to = [30, 20] mm },
//!             { layer = F.Cu, width = 0.25 mm, from = [30, 20] mm, mid = [31, 21] mm, to = [32, 20] mm },
//!         ]
//!         vias = [
//!             { at = [5, 5] mm, size = 0.6 mm, drill = 0.3 mm, layers = [F.Cu, In1.Cu] },
//!         ]
//!     }
//!     route = {
//!         tracks = [
//!             { layer = B.Cu, width = 0.2 mm, from = [1, 1] mm, to = [2, 2] mm },
//!         ]
//!     }
//!     pour GND = { name = gnd, layers = [F.Cu, B.Cu], outline = [[0, 0], [100, 0], [100, 80]] mm, priority = 1 }
//!     keepout antenna = { outline = [[…]], layers = [F.Cu], tracks = true, vias = true, pours = true }
//!     text "REV A" = { layer = F.SilkS, at = [90, 5] mm, size = 1 mm, thickness = 0.15 mm }
//!     graphic line = { layer = F.SilkS, points = [[0, 0], [5, 0]] mm, width = 0.12 mm }
//!     dimension = { layer = "User.1", from = [0, 0] mm, to = [100, 0] mm, offset = 5 mm, precision = 2 }
//!     package R0402 = {
//!         pads = [
//!             { number = "1", shape = roundrect, size = [0.5, 0.6] mm, at = [-0.5, 0] mm, layers = smd },
//!             { number = "2", shape = roundrect, size = [0.5, 0.6] mm, at = [0.5, 0] mm, layers = smd }
//!         ],
//!         courtyard = rect([-1, -0.5] mm, [1, 0.5] mm),
//!         silk = line([-0.2, 0.4] mm, [0.2, 0.4] mm)
//!     }
//!     sync { … }
//! }
//! ```
//!
//! - **Lengths** carry their unit and are exact to the nanometre (`0.25 mm`, `50 mil`); a list
//!   of lengths takes one trailing unit (`[10, 20] mm`). **Angles** carry an angle unit
//!   (`90 deg`). The printer writes millimetres and degrees.
//! - **Nets** are named where they are used (`route GND = …`, `pour GND = …`); copper with no
//!   net is one unnamed `route = { … }`. Every net is declared with `net <name> [: <class>]`,
//!   and a net has one route. A track with `mid` is an arc through that point.
//! - **Footprints** name their package; the package is defined once in the file, so a layout
//!   is self-contained. The link from a footprint to its schematic component lives only in
//!   `sync { }`.
//! - A field at its default is left out (`rotation = 0 deg`, `side = top`, `locked = false`).
//! - **Sites** key each statement (`footprint.R1`, `route.GND`, `net.GND`, `package.R0402`)
//!   and each track and via of a route (`track[17]`, `arc[2]`, `via[4]`, numbered in source
//!   order across routes), and map to its span, for diagnostics, selection and structured edits
//!   ([`ParsedBoard`]).
//!
//! The reader assigns item ids in source order; [`canonical`] renumbers a board the same way,
//! so `parse(print(b)) == canonical(b)` and printing is a fixed point.

use super::values::*;
use crate::geom::poly::Polygon;
use crate::layer_set::CopperIndex;
use crate::layout::*;
use crate::library::Package;
use runmat_language::ast::Headed;
use runmat_language::document::UseItem;
use runmat_language::{parse_source, Dialect, FeaSyntaxDiagnostic};
use runmat_types::Span;
use std::collections::{BTreeMap, HashMap};

mod read;
mod items;
mod limits;
mod stackup;
mod package;
mod flex;
mod graphic;
mod print;
pub mod authored;

use flex::*;
use graphic::*;
use items::*;
pub use limits::with_fabrication_settings;
use limits::*;
use package::*;
pub use print::*;
pub use read::*;
use stackup::*;

/// The `.circuit.layout` statement words: one registry for the board and its sync section.
pub use super::layout::words;

mod reparse;
mod repackage;
pub(crate) use reparse::{item_of, read_window, window_items, window_replaced};
pub use reparse::{reparse_board, reparse_board_keeping, BoardDelta, BoardItem};

/// The words of item statements: each reads into one board item with its own id, except a
/// route, which reads into one item per track and via.
const ITEM_WORDS: [&str; 8] = [
    words::FOOTPRINT,
    words::FIDUCIAL,
    words::ROUTE,
    words::POUR,
    words::KEEPOUT,
    words::TEXT,
    words::GRAPHIC,
    words::DIMENSION,
];

/// The section a statement belongs to: statements print grouped, in this order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Group {
    Stackup,
    Region,
    Flex,
    Outline,
    Limits,
    NetClass,
    Rule,
    Net,
    Room,
    Footprint,
    Fiducial,
    Copper,
    Via,
    Pour,
    Keepout,
    Text,
    Graphic,
    Dimension,
    Package,
    Sync,
}

/// A route's two lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RouteList {
    Tracks,
    Vias,
}

impl RouteList {
    pub fn key(self) -> &'static str {
        match self {
            RouteList::Tracks => words::TRACKS,
            RouteList::Vias => words::VIAS,
        }
    }
}

/// Where a track or via is written: its net's route (`None` for the net-less route) and list.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RouteKey {
    pub net: Option<String>,
    pub list: RouteList,
}

/// One statement as the printer writes it. A route prints as its tracks and vias, one
/// [`Printed`] each, with their [`RouteKey`]; [`print_board`] writes the route around them.
#[derive(Clone, Debug, PartialEq)]
pub struct Printed {
    pub group: Group,
    pub site: String,
    /// The statement, its first line unindented and the rest indented for a layout block; a
    /// track or via is its record (`{ … }`).
    pub text: String,
    pub item: Option<ItemId>,
    pub route: Option<RouteKey>,
}

/// One statement as the reader found it, or one track or via of a route (with its
/// [`RouteKey`]; the route itself is in [`ParsedBoard::routes`]).
#[derive(Clone, Debug, PartialEq)]
pub struct BoardStatement {
    pub group: Group,
    pub site: String,
    /// The statement without surrounding trivia; a track or via: its record, `{` to `}`.
    pub span: Span,
    pub item: Option<ItemId>,
    pub route: Option<RouteKey>,
    /// The statement writes its item's id (`id = 12`); an item that writes none is numbered
    /// by each read.
    pub written_id: bool,
}

/// A route statement as the reader found it.
#[derive(Clone, Debug, PartialEq)]
pub struct RouteStatement {
    /// The net's name, `None` for the net-less route.
    pub net: Option<String>,
    /// `route.<net>`, or `route` for the net-less route.
    pub site: String,
    pub span: Span,
    /// Its lists, in source order.
    pub lists: Vec<RouteListSpan>,
}

/// Where a route's list is written.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RouteListSpan {
    pub list: RouteList,
    /// The entry, `tracks` to `]`.
    pub entry: Span,
    /// The list, `[` to `]`.
    pub items: Span,
}

/// A parsed `.circuit.layout` file.
#[derive(Clone, Debug)]
pub struct ParsedBoard {
    /// The board, when the source is free of errors.
    pub board: Option<Board>,
    pub name: Option<String>,
    /// The file's imports, one per name.
    pub uses: Vec<UseItem>,
    /// The layout's `circuit = <name>` field: the imported name of the circuit it lays out.
    pub circuit: Option<String>,
    /// Every statement the reader took, in source order, with each route's tracks and vias in
    /// place of the route.
    pub statements: Vec<BoardStatement>,
    /// The route statements, in source order.
    pub routes: Vec<RouteStatement>,
    /// Site → statement span.
    pub spans: BTreeMap<String, Span>,
    /// Item → its statement's site.
    pub sites: BTreeMap<ItemId, String>,
    /// The layout declaration's block, `{` to `}`.
    pub block: Option<Span>,
    pub diagnostics: Vec<FeaSyntaxDiagnostic>,
    /// The packages the file defines, by the name footprints give them.
    pub packages: HashMap<String, Package>,
}

/* ------------------------------------------------------------------------------------------------
 * Sites
 * --------------------------------------------------------------------------------------------- */

/// Site keys, issued in statement order by the reader and the printer alike.
#[derive(Default)]
struct Sites {
    counts: HashMap<&'static str, usize>,
    named: HashMap<String, usize>,
}

impl Sites {
    fn indexed(&mut self, word: &'static str) -> String {
        let n = self.counts.entry(word).or_default();
        *n += 1;
        format!("{word}[{}]", *n - 1)
    }
    fn named(&mut self, word: &str, name: &str) -> String {
        let site = format!("{word}.{name}");
        let n = self.named.entry(site.clone()).or_default();
        *n += 1;
        if *n == 1 {
            site
        } else {
            format!("{site}~{n}")
        }
    }
}

/* ------------------------------------------------------------------------------------------------
 * Layers and enums
 * --------------------------------------------------------------------------------------------- */

fn side_name(s: Side) -> &'static str {
    match s {
        Side::Top => "top",
        Side::Bottom => "bottom",
    }
}

fn side_of(v: &Val) -> Read<Side> {
    match text(v)?.as_str() {
        "top" => Ok(Side::Top),
        "bottom" => Ok(Side::Bottom),
        other => Err(diagnostic(
            "circuit.board.invalid",
            v.span,
            format!("`{other}` is not a side; expected `top` or `bottom`"),
        )),
    }
}

fn fixed_layer_name(l: Layer) -> Option<String> {
    let f = |s: Side, top: &str, bottom: &str| {
        Some(match s {
            Side::Top => top.to_owned(),
            Side::Bottom => bottom.to_owned(),
        })
    };
    match l {
        Layer::Copper(_) => None,
        Layer::Mask(s) => f(s, "F.Mask", "B.Mask"),
        Layer::Paste(s) => f(s, "F.Paste", "B.Paste"),
        Layer::Silk(s) => f(s, "F.SilkS", "B.SilkS"),
        Layer::Fab(s) => f(s, "F.Fab", "B.Fab"),
        Layer::Courtyard(s) => f(s, "F.CrtYd", "B.CrtYd"),
        Layer::Edge => Some("Edge.Cuts".into()),
        Layer::User(n) => Some(format!("User.{n}")),
    }
}

/// Layer names of one board: its copper layers by stackup name, and the fixed layers.
struct Layers {
    copper: Vec<String>,
    texts: Vec<String>,
    by_name: HashMap<String, CopperIndex>,
}

impl Layers {
    fn of(stackup: &Stackup) -> Layers {
        let copper = stackup.copper_names();
        let n = copper.len() as CopperIndex;
        let mut by_name = HashMap::new();
        // The conventional names first, so a stackup's own names win.
        for i in 0..n {
            by_name.insert(copper_name(i, n), i);
        }
        for (i, name) in copper.iter().enumerate() {
            by_name.insert(name.clone(), i as CopperIndex);
        }
        Layers {
            texts: copper.iter().map(|c| dotted_text(c)).collect(),
            copper,
            by_name,
        }
    }

    fn copper_text(&self, i: CopperIndex) -> String {
        self.texts
            .get(i as usize)
            .cloned()
            .unwrap_or_else(|| dotted_text(&format!("Cu{i}")))
    }

    fn layer_text(&self, l: Layer) -> String {
        match l {
            Layer::Copper(i) => self.copper_text(i),
            other => dotted_text(&fixed_layer_name(other).unwrap_or_default()),
        }
    }

    fn copper(&self, v: &Val) -> Read<CopperIndex> {
        let name = text(v)?;
        self.by_name.get(&name).copied().ok_or_else(|| {
            diagnostic(
                "circuit.board.invalid",
                v.span,
                format!(
                    "`{name}` is not a copper layer of this stackup; it has {}",
                    self.copper.join(", ")
                ),
            )
        })
    }

    fn layer(&self, v: &Val) -> Read<Layer> {
        let name = text(v)?;
        if let Some(i) = self.by_name.get(&name) {
            return Ok(Layer::Copper(*i));
        }
        let fixed = [
            Layer::Mask(Side::Top),
            Layer::Mask(Side::Bottom),
            Layer::Paste(Side::Top),
            Layer::Paste(Side::Bottom),
            Layer::Silk(Side::Top),
            Layer::Silk(Side::Bottom),
            Layer::Fab(Side::Top),
            Layer::Fab(Side::Bottom),
            Layer::Courtyard(Side::Top),
            Layer::Courtyard(Side::Bottom),
            Layer::Edge,
        ];
        if let Some(l) = fixed
            .into_iter()
            .find(|l| fixed_layer_name(*l).as_deref() == Some(name.as_str()))
        {
            return Ok(l);
        }
        if let Some(n) = name
            .strip_prefix("User.")
            .and_then(|n| n.parse::<u8>().ok())
        {
            return Ok(Layer::User(n));
        }
        Err(diagnostic(
            "circuit.board.invalid",
            v.span,
            format!("`{name}` is not a layer of this board"),
        ))
    }
}

fn connect_name(c: PadConnect) -> &'static str {
    match c {
        PadConnect::Solid => "solid",
        PadConnect::Thermal => "thermal",
        PadConnect::ThermalThtOnly => "thermal_tht",
        PadConnect::None => "no_connection",
    }
}

fn connect_of(v: &Val) -> Read<PadConnect> {
    Ok(match text(v)?.as_str() {
        "solid" => PadConnect::Solid,
        "thermal" => PadConnect::Thermal,
        "thermal_tht" => PadConnect::ThermalThtOnly,
        "no_connection" => PadConnect::None,
        other => {
            return Err(diagnostic(
                "circuit.board.invalid",
                v.span,
                format!(
                    "`{other}` is not a pad connection; expected solid, thermal, thermal_tht \
                     or no_connection"
                ),
            ))
        }
    })
}

const NM2_PER_MM2: f64 = 1e12;

fn islands_text(i: IslandPolicy) -> String {
    match i {
        IslandPolicy::Remove => "remove".into(),
        IslandPolicy::Keep => "keep".into(),
        IslandPolicy::RemoveBelow(area) => {
            let mm2 = area / NM2_PER_MM2;
            if mm2 * NM2_PER_MM2 == area {
                format!("{} mm2", f64_text(mm2))
            } else {
                format!("{} nm2", f64_text(area))
            }
        }
    }
}

fn islands_of(v: &Val) -> Read<IslandPolicy> {
    match &v.v {
        V::Word(w) if w == "remove" => Ok(IslandPolicy::Remove),
        V::Word(w) if w == "keep" => Ok(IslandPolicy::Keep),
        V::Qty(t, unit) if unit == "mm2" || unit == "nm2" => {
            let a: f64 = t
                .parse()
                .map_err(|_| diagnostic("circuit.board.invalid", v.span, "expected an area"))?;
            Ok(IslandPolicy::RemoveBelow(if unit == "mm2" {
                a * NM2_PER_MM2
            } else {
                a
            }))
        }
        _ => Err(diagnostic(
            "circuit.board.invalid",
            v.span,
            "islands are `remove`, `keep` or an area to remove below (`0.5 mm2`)",
        )),
    }
}
