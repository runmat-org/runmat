//! Coverlay and stiffeners on the flat pattern, and the finished thickness they give.

use super::construction::{polygon_set, Area, Construction};
use super::{Attach, Coverlay, Stiffener};
use crate::geom::poly::{deflate, inflate, PolySet, Ring};
use crate::geom::{Coord, ARC_TOL};
use crate::layout::{Board, PlacedPad, Side};
use crate::library::PadKind;
use crate::stack::StackLayer;
use std::ops::Range;

pub const SIDES: [Side; 2] = [Side::Top, Side::Bottom];

fn index(side: Side) -> usize {
    match side {
        Side::Top => 0,
        Side::Bottom => 1,
    }
}

/// One window as it is cut: drawn, or opened around a land.
#[derive(Clone, Debug, PartialEq)]
pub struct Opening {
    /// The coverlay's place in the board's list.
    pub coverlay: u32,
    pub area: PolySet,
    pub exposure: Coord,
    pub exposure_length: Coord,
}

/// Where each face's film is, and where it is open.
#[derive(Clone, Debug, Default)]
pub struct Covering {
    /// The film's edge, windows not taken out, per side.
    film: [PolySet; 2],
    openings: [Vec<Opening>; 2],
    open: [PolySet; 2],
}

/// The layers present at a place, and their faces.
#[derive(Clone, Debug, PartialEq)]
pub struct Section {
    /// The stackup's layers that are there, without a coverlay that isn't.
    pub layers: Range<usize>,
    /// Nominal thickness of those layers.
    pub thickness: Coord,
    /// The same with every layer at the thick end of its tolerance.
    pub max_thickness: Coord,
    /// Depth of the top face below the primary stackup's top face.
    pub top: Coord,
}

impl Section {
    fn of(area: &Area, layers: Range<usize>) -> Section {
        let sum = |ls: &[StackLayer], f: fn(&StackLayer) -> Coord| ls.iter().map(f).sum::<Coord>();
        let own = &area.stackup.layers[layers.clone()];
        Section {
            thickness: sum(own, |l| l.thickness),
            max_thickness: sum(own, |l| l.thickness + l.tolerance),
            top: area.depth + sum(&area.stackup.layers[..layers.start], |l| l.thickness),
            layers,
        }
    }
    pub fn bottom(&self) -> Coord {
        self.top + self.thickness
    }
}

/// A bare land: a surface pad a coverlay may have to open for.
pub fn lands(board: &Board) -> Vec<PlacedPad> {
    board
        .all_pads()
        .into_iter()
        .filter(|p| p.kind != PadKind::Npth && !p.layers.is_empty())
        .collect()
}

/// Whether pad `p` has copper on the foil `area` can open on `side`.
pub fn on_face(area: &Area, p: &PlacedPad, side: Side) -> bool {
    area.open_foil(side).is_some_and(|l| p.layers.contains(&l))
}

impl Covering {
    /// The covering with the drawn windows and a window around each of `pads`, where the
    /// coverlay opens for lands ([`lands`]).
    pub fn of(board: &Board, c: &Construction, pads: &[PlacedPad]) -> Covering {
        let mut out = Covering::default();
        if !c
            .areas
            .iter()
            .any(|a| SIDES.iter().any(|s| !a.stackup.cover(*s).is_empty()))
        {
            return out;
        }
        let whole = super::construction::board_area(board);
        for side in SIDES {
            let k = index(side);
            let covered = PolySet::from_rings(
                c.areas
                    .iter()
                    .filter(|a| !a.stackup.cover(side).is_empty())
                    .flat_map(|a| a.outline.rings())
                    .collect(),
            );
            let own: Vec<(u32, &Coverlay)> = (0u32..)
                .zip(&board.flex.coverlays)
                .filter(|(_, v)| v.side == side)
                .collect();
            if own.is_empty() {
                out.film[k] = covered;
                continue;
            }
            for (i, v) in own {
                let film = match &v.outline {
                    Some(p) => polygon_set(p),
                    None if v.overlap > 0 => {
                        inflate(&covered.rings(), v.overlap, ARC_TOL).intersection(&whole)
                    }
                    None => covered.clone(),
                };
                for w in &v.windows {
                    out.openings[k].push(Opening {
                        coverlay: i,
                        area: polygon_set(&w.outline),
                        exposure: w.exposure,
                        exposure_length: w.exposure_length,
                    });
                }
                if let Some(grow) = v.pad_windows {
                    for p in pads {
                        let face = c.area_at(p.center).is_some_and(|a| on_face(a, p, side));
                        if !face || film.contains(p.center) == Some(false) {
                            continue;
                        }
                        let land = PolySet::from_rings(p.prim.outline(0, ARC_TOL));
                        let area = if grow > 0 {
                            PolySet::from_rings(p.prim.outline(grow, ARC_TOL))
                        } else if grow < 0 {
                            deflate(&land, -grow, ARC_TOL)
                        } else {
                            land
                        };
                        out.openings[k].push(Opening {
                            coverlay: i,
                            area,
                            exposure: 0,
                            exposure_length: 0,
                        });
                    }
                }
                out.film[k] = out.film[k].union(&film);
            }
            out.open[k] = PolySet::from_rings(
                out.openings[k]
                    .iter()
                    .flat_map(|o| o.area.rings())
                    .collect(),
            );
        }
        out
    }

    pub fn openings(&self, side: Side) -> &[Opening] {
        &self.openings[index(side)]
    }
    /// The film's edge on `side`, with its windows not taken out.
    pub fn extent(&self, side: Side) -> &PolySet {
        &self.film[index(side)]
    }
    /// The film left on `side`.
    pub fn film(&self, side: Side) -> PolySet {
        self.film[index(side)].difference(&self.open[index(side)])
    }

    /// The layers of `area` present somewhere in `within`: the thickest section there.
    pub fn section(&self, area: &Area, within: &PolySet) -> Section {
        self.pick(area, |side| {
            let film = self.film(side).intersection(&area.outline);
            !film.intersection(within).is_empty()
        })
    }

    /// The layers of `area` present everywhere in `within`: the thinnest section there.
    pub fn bare_section(&self, area: &Area, within: &PolySet) -> Section {
        let here = within.intersection(&area.outline);
        self.pick(area, |side| here.difference(&self.film(side)).is_empty())
    }

    /// The layers of `area` with its coverlay present or open on each side.
    pub fn section_with(&self, area: &Area, top: bool, bottom: bool) -> Section {
        self.pick(area, |side| if side == Side::Top { top } else { bottom })
    }

    fn pick(&self, area: &Area, covered: impl Fn(Side) -> bool) -> Section {
        let top = area.stackup.cover(Side::Top);
        let bottom = area.stackup.cover(Side::Bottom);
        let from = if top.is_empty() || covered(Side::Top) {
            0
        } else {
            top.end
        };
        let to = if bottom.is_empty() || covered(Side::Bottom) {
            area.stackup.layers.len()
        } else {
            bottom.start
        };
        Section::of(area, from..to.max(from))
    }
}

impl Attach {
    /// Where the adhesive is, for a plate or tape drawn as `outline`.
    pub fn area(&self, outline: &PolySet) -> PolySet {
        match &self.outline {
            Some(p) => polygon_set(p).intersection(outline),
            None => outline.clone(),
        }
    }
}

impl Stiffener {
    pub fn area(&self) -> PolySet {
        polygon_set(&self.outline)
    }
    /// What it adds to the board's thickness, nominal and at the thick end of tolerance.
    pub fn added(&self) -> (Coord, Coord) {
        let plate = self
            .plate
            .as_ref()
            .map_or((0, 0), |p| (p.thickness, p.tolerance));
        let t = plate.0 + self.attach.thickness;
        (t, t + plate.1 + self.attach.tolerance)
    }
}

/// The finished thickness a stiffener gives the board, for the construction under it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Buildup {
    pub min: Coord,
    pub nominal: Coord,
    pub max: Coord,
}

/// The board's thickness over `s`, stiffeners on the other face included, per area it lies on.
/// Where contacts are open over the stiffener, only they count: a connector grips those, and
/// the stiffener usually runs on under the coverlay.
pub fn buildups(
    board: &Board,
    c: &Construction,
    cover: &Covering,
    pads: &[PlacedPad],
    s: &Stiffener,
) -> Vec<Buildup> {
    let whole = s.area();
    let contacts: Vec<Ring> = pads
        .iter()
        .filter(|p| p.prim.bbox().intersects(&whole.bbox()))
        .flat_map(|p| {
            let land = PolySet::from_rings(p.prim.outline(0, ARC_TOL));
            SIDES
                .iter()
                .filter(|side| c.area_at(p.center).is_some_and(|a| on_face(a, p, **side)))
                .flat_map(|side| cover.openings(*side))
                .flat_map(|o| o.area.intersection(&land).rings())
                .collect::<Vec<_>>()
        })
        .collect();
    let gripped = whole.intersection(&PolySet::from_rings(contacts));
    let own = if gripped.is_empty() { whole } else { gripped };
    let mut out = Vec::new();
    for a in &c.areas {
        let here = own.intersection(&a.outline);
        if here.is_empty() {
            continue;
        }
        let (thick, thin) = (cover.section(a, &here), cover.bare_section(a, &here));
        let mut b = Buildup {
            min: 2 * thin.thickness - thin.max_thickness,
            nominal: thick.thickness,
            max: thick.max_thickness,
        };
        for other in &board.flex.stiffeners {
            if !std::ptr::eq(other, s)
                && (other.side == s.side || other.area().intersection(&here).is_empty())
            {
                continue;
            }
            let (nominal, max) = other.added();
            b.nominal += nominal;
            b.max += max;
            if std::ptr::eq(other, s) || here.difference(&other.area()).is_empty() {
                b.min += 2 * nominal - max;
            }
        }
        out.push(b);
    }
    out
}
