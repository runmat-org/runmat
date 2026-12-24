//! Flex and rigid-flex construction: regions, bends, coverlay, stiffeners and their limits.
//!
//! The flat pattern is the source of truth. [`FlexDesign`] is what a layout says about it, and
//! the other modules derive from that:
//!
//! - [`construction`]: which stack-up applies where, where each foil exists, and how the
//!   stacks line up in height. Checks, pours and thickness all read it.
//! - [`fold`]: each bend's strip on the flat pattern, the islands between strips, and the
//!   rigid motion of every island at any fold state.
//! - [`pose`]: where every point of the flat pattern goes in a pose.
//! - [`cover`]: coverlay film and windows, stiffener footprints and finished local thickness.
//! - [`limits`]: the process limits and bend ratios flex checks measure against.
//! - [`places`]: the parts of the board a rule selects with `:in-region` and `:in-bend`.
//! - [`names`]: references a layout makes that name nothing.

pub mod construction;
pub mod cover;
pub mod fold;
pub mod limits;
pub mod names;
pub mod places;
pub mod pose;

pub use limits::FlexLimits;

use crate::elab::Severity;
use crate::geom::poly::Polygon;
use crate::geom::{Coord, Point};
use crate::layout::{Board, Side};
use crate::stack::Material;

/// A region of the board using one stackup (rigid-flex). The rest of the board uses the
/// primary stackup.
#[derive(Clone, Debug, PartialEq)]
pub struct StackRegion {
    pub name: String,
    pub outline: Polygon,
    pub stackup: String,
}

/// A fold along the line `a`–`b`, which crosses the board from edge to edge.
///
/// The part of the board on [`Folding::fixed`]'s side stays; the other side moves. A positive
/// angle folds the moving side toward the board's top. The order of `a` and `b` has no
/// meaning, so a fold is reversed by negating its angle.
#[derive(Clone, Debug, PartialEq)]
pub struct Bend {
    pub name: String,
    pub a: Point,
    pub b: Point,
    /// Radius of the inside face at the full angle.
    pub radius: Coord,
    /// Full fold angle in degrees.
    pub angle: f64,
    /// Least half-width of the area each side of the line where holes, lands and parts are not
    /// allowed. The bend's own strip and process setback apply when they are wider.
    pub keepout: Coord,
    /// Depth of the neutral surface from the inside face. Half the local thickness when unset.
    pub neutral: Option<Coord>,
    pub duty: Option<Duty>,
    pub exception: Option<BendException>,
}

/// How often a bend moves in service.
#[derive(Clone, Debug, PartialEq)]
pub enum Duty {
    /// Bent once, to install the board.
    Install,
    /// Flexed in service.
    Repeated(Motion),
}

/// The service motion of a repeated bend.
#[derive(Clone, Debug, PartialEq)]
pub struct Motion {
    /// The angles the bend moves between, degrees.
    pub from: f64,
    pub to: f64,
    pub cycles: u64,
    /// How far the bend travels along the board, for a rolling bend. Zero when it stays put.
    pub travel: Coord,
    /// Service temperature range, °C.
    pub temperature: Option<(f64, f64)>,
}

/// A supplier's agreement to a tighter bend than the ratios give.
#[derive(Clone, Debug, PartialEq)]
pub struct BendException {
    pub radius: Coord,
    /// The document that records the agreement.
    pub reference: String,
}

/// What stays still while the board folds.
#[derive(Clone, Debug, PartialEq)]
pub enum FixedAt {
    /// The island under a footprint, by designator.
    Footprint(String),
    Point(Point),
}

/// The bends that fold together.
#[derive(Clone, Debug, PartialEq)]
pub struct FoldStep {
    pub name: Option<String>,
    pub bends: Vec<String>,
}

/// The order the board folds in, and what it folds around.
#[derive(Clone, Debug, PartialEq)]
pub struct Folding {
    pub fixed: FixedAt,
    /// In order. A board that gives no steps folds one bend at a time, as written.
    pub steps: Vec<FoldStep>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FoldKind {
    Flat,
    Assembly,
    Service,
}

impl FoldKind {
    pub const WORDS: [(FoldKind, &'static str); 3] = [
        (FoldKind::Flat, "flat"),
        (FoldKind::Assembly, "assembly"),
        (FoldKind::Service, "service"),
    ];
    pub fn word(self) -> &'static str {
        Self::WORDS.iter().find(|(k, _)| *k == self).unwrap().1
    }
}

/// A named pose. A bend it doesn't list is at its full angle, except in a flat state, where
/// every bend is at zero.
#[derive(Clone, Debug, PartialEq)]
pub struct FoldState {
    pub name: String,
    pub kind: FoldKind,
    pub angles: Vec<(String, f64)>,
}

/// The coverlay on one face: where the film is and where it is open.
#[derive(Clone, Debug, PartialEq)]
pub struct Coverlay {
    pub name: String,
    pub side: Side,
    /// The film's edge. Unset, the film covers every region whose stackup has a coverlay on
    /// this side and reaches `overlap` into the regions beside them.
    pub outline: Option<Polygon>,
    pub overlap: Coord,
    pub windows: Vec<CoverWindow>,
    /// Opens a window around each land, this much larger than the land (negative laps over
    /// it).
    pub pad_windows: Option<Coord>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CoverWindow {
    pub outline: Polygon,
    /// The least width of each land that must stay bare after registration and adhesive flow.
    pub exposure: Coord,
    /// The same along each land's longer side: the length a contact slides on.
    pub exposure_length: Coord,
}

/// A stiff plate bonded to one face, or, with no plate, adhesive tape alone.
#[derive(Clone, Debug, PartialEq)]
pub struct Stiffener {
    pub name: String,
    pub side: Side,
    pub outline: Polygon,
    pub plate: Option<Plate>,
    pub attach: Attach,
    /// The thickness the finished board must have here, for a connector that grips it.
    pub finished: Option<Finished>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Plate {
    pub material: Material,
    pub thickness: Coord,
    pub tolerance: Coord,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Attach {
    /// Pressure-sensitive tape, or an adhesive cured in the press.
    pub pressure_sensitive: bool,
    pub material: Material,
    /// Finished (cured or applied) thickness.
    pub thickness: Coord,
    pub tolerance: Coord,
    /// Where the adhesive is, when it doesn't cover the whole plate.
    pub outline: Option<Polygon>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Finished {
    pub thickness: Coord,
    pub tolerance: Coord,
}

/// Everything a layout says about flexing, besides its regions and stackups.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FlexDesign {
    pub bends: Vec<Bend>,
    pub folding: Option<Folding>,
    pub states: Vec<FoldState>,
    pub coverlays: Vec<Coverlay>,
    pub stiffeners: Vec<Stiffener>,
    pub limits: FlexLimits,
}

/// What an [`Issue`] is about, by its place in the board's lists. Stackup 0 is the primary
/// one; the others follow in name order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Subject {
    Stackup(u32),
    Region(u32),
    Bend(u32),
    Folding,
    State(u32),
    Coverlay(u32),
    Stiffener(u32),
}

/// A fault in the construction itself: a check finding before any copper is looked at.
#[derive(Clone, Debug, PartialEq)]
pub struct Issue {
    pub code: &'static str,
    pub severity: Severity,
    pub subject: Subject,
    pub at: Point,
    pub actual: Option<f64>,
    pub required: Option<f64>,
    pub message: String,
}

impl Issue {
    pub fn error(code: &'static str, subject: Subject, at: Point, message: String) -> Issue {
        Issue {
            code,
            severity: Severity::Error,
            subject,
            at,
            actual: None,
            required: None,
            message,
        }
    }
    pub fn measured(mut self, actual: f64, required: f64) -> Issue {
        self.actual = Some(actual);
        self.required = Some(required);
        self
    }
    pub fn warning(mut self) -> Issue {
        self.severity = Severity::Warning;
        self
    }
}

/// Everything the checks derive from a board's regions, stackups and flex statements.
pub struct FlexModel {
    pub construction: construction::Construction,
    pub cover: cover::Covering,
    pub folds: fold::Folds,
}

impl FlexModel {
    pub fn of(board: &Board) -> FlexModel {
        let construction = construction::Construction::of(board);
        // Bends take the film as drawn: a land's own window doesn't thin a bend, so moving a
        // part never moves a bend's edge.
        let drawn = cover::Covering::of(board, &construction, &[]);
        let folds = fold::Folds::of(board, &construction, &drawn);
        FlexModel {
            cover: cover::Covering::of(board, &construction, &cover::lands(board)),
            construction,
            folds,
        }
    }
}

impl Board {
    /// Whether the board says anything about regions or flexing.
    pub fn has_flex(&self) -> bool {
        !self.regions.is_empty() || self.stackup.flexible || self.flex != FlexDesign::default()
    }
    /// The named stackup, the primary one included.
    pub fn stackup_named(&self, name: &str) -> Option<&crate::stack::Stackup> {
        if self.stackup.name == name {
            return Some(&self.stackup);
        }
        self.stackups.get(name)
    }
    pub fn bend(&self, name: &str) -> Option<&Bend> {
        self.flex.bends.iter().find(|b| b.name == name)
    }
    /// Folds a bend the other way. Its line, the fixed island and the folding order stay.
    pub fn reverse_bend(&mut self, name: &str) -> bool {
        let Some(b) = self.flex.bends.iter_mut().find(|b| b.name == name) else {
            return false;
        };
        b.angle = -b.angle;
        if let Some(Duty::Repeated(m)) = &mut b.duty {
            (m.from, m.to) = (-m.from, -m.to);
        }
        for s in &mut self.flex.states {
            for (n, a) in &mut s.angles {
                if n == name {
                    *a = -*a;
                }
            }
        }
        true
    }
}
