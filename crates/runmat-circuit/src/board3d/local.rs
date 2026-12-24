//! The folded board as slabs: what is at each place of the flat pattern, how thick it is
//! there, and where the pose puts it.
//!
//! The 3D view and the exact solid both read [`LocalBoard`], so what a fit check measures is
//! what the 3D tab shows. Lengths are millimetres with z = 0 at the primary stackup's bottom
//! face, the frame of a board that doesn't fold. Nothing here is rounded up for display: a
//! 0.12 mm tail is 0.12 mm thick.

use super::{solid_body, Seat, SolidBody};
use crate::flex::cover::Section;
use crate::flex::pose::{Place, Pose, PoseRequest};
use crate::flex::{FlexModel, Stiffener};
use crate::geom::poly::PolySet;
use crate::geom::{to_mm, Coord, Point};
use crate::layer_set::CopperIndex;
use crate::layout::{Board, Footprint, Side};

/// A rotation and a translation, mm.
pub type Rigid = ([[f64; 3]; 3], [f64; 3]);

/// A part of the board with one construction, one set of films and one motion.
#[derive(Clone, Debug)]
pub struct Cell {
    pub place: Place,
    /// Its place in the construction's areas.
    pub area: usize,
    pub outline: PolySet,
    /// Heights of its two faces (mm).
    pub z0: f64,
    pub z1: f64,
    /// Whether coverlay lies over it, top and bottom.
    pub film: [bool; 2],
}

/// A stiffener, its adhesive, or tape, over one cell.
#[derive(Clone, Debug)]
pub struct Backing {
    pub place: Place,
    /// Its place in the board's stiffeners.
    pub stiffener: usize,
    /// The adhesive or tape, not the plate.
    pub adhesive: bool,
    pub outline: PolySet,
    pub z0: f64,
    pub z1: f64,
}

/// The slabs of a board and the pose that places them.
pub struct LocalBoard<'a> {
    pub board: &'a Board,
    pub flex: &'a FlexModel,
    pub pose: Pose<'a>,
    pub cells: Vec<Cell>,
    pub backings: Vec<Backing>,
    /// The primary stackup's thickness (mm): how far z = 0 is below the foils' datum.
    base: f64,
}

const NM: f64 = 1e-6;

/// Slivers narrower than this are rounding along a shared edge, not board.
const SLIVER: Coord = 2_000;

impl<'a> LocalBoard<'a> {
    pub fn of(
        board: &'a Board,
        flex: &'a FlexModel,
        request: &PoseRequest,
    ) -> Result<LocalBoard<'a>, String> {
        let pose = Pose::of(board, &flex.folds, request)?;
        let base = to_mm(board.stackup.thickness());
        let places = pose.places();
        let height = |depth: Coord| base - to_mm(depth);
        let films = [Side::Top, Side::Bottom].map(|s| flex.cover.film(s));
        let mut cells = Vec::new();
        for (area, a) in flex.construction.areas.iter().enumerate() {
            let covers = [Side::Top, Side::Bottom].map(|s| !a.stackup.cover(s).is_empty());
            for (film, outline) in split(&a.outline, &films, covers) {
                let s: Section = flex.cover.section_with(a, film[0], film[1]);
                for (place, own) in &places {
                    let outline = outline.intersection(own);
                    if !crate::flex::construction::wider_than(&outline, SLIVER) {
                        continue;
                    }
                    cells.push(Cell {
                        place: *place,
                        area,
                        outline,
                        z0: height(s.bottom()),
                        z1: height(s.top),
                        film,
                    });
                }
            }
        }
        let backings = board
            .flex
            .stiffeners
            .iter()
            .enumerate()
            .flat_map(|(k, s)| backing(k, s, &cells))
            .collect();
        Ok(LocalBoard {
            board,
            flex,
            pose,
            cells,
            backings,
            base,
        })
    }

    /// The same slabs in another pose.
    pub fn posed(&self, request: &PoseRequest) -> Result<LocalBoard<'a>, String> {
        Ok(LocalBoard {
            board: self.board,
            flex: self.flex,
            pose: Pose::of(self.board, &self.flex.folds, request)?,
            cells: self.cells.clone(),
            backings: self.backings.clone(),
            base: self.base,
        })
    }

    /// Where a point of the flat board (mm) goes in the pose.
    pub fn apply(&self, place: Place, p: [f64; 3]) -> [f64; 3] {
        let flat = [p[0] / NM, p[1] / NM, (p[2] - self.base) / NM];
        let q = self.pose.apply(place, flat);
        [q[0] * NM, q[1] * NM, q[2] * NM + self.base]
    }

    /// The rigid motion (mm) of what stands on the board at `p` of the flat pattern: `r` then
    /// `t`.
    pub fn frame(&self, place: Place, p: (f64, f64)) -> Rigid {
        let m = self.pose.motion(place, (p.0 / NM, p.1 / NM));
        // The datum sits `base` above z = 0, and turns with the board.
        let t = std::array::from_fn(|k| {
            m.t[k] * NM + if k == 2 { self.base } else { 0.0 } - m.r[k][2] * self.base
        });
        (m.r, t)
    }

    /// How a curved strip turns: the height of its axis over the flat pattern and the radius of
    /// its neutral surface (mm, negative when it turns down), and the direction across its bend
    /// line. `None` where the board is flat.
    pub fn curve(&self, place: Place) -> Option<(f64, f64, (f64, f64))> {
        let (height, rho, across) = self.pose.curve(place)?;
        Some((height * NM + self.base, rho * NM, across))
    }

    /// The place of a footprint: where its origin is.
    pub fn footprint_place(&self, f: &Footprint) -> Place {
        self.pose.place_at(f.at).unwrap_or(Place::Island(0))
    }

    /// The heights a footprint's body stands on: its lands' open faces, with no film or mask
    /// over them, or the local outer face where no foil is open.
    pub fn seat(&self, f: &Footprint) -> Seat {
        let areas = &self.flex.construction.areas;
        let area = self.flex.construction.area_at(f.at).unwrap_or(&areas[0]);
        let face = |side: Side| {
            let layers = &area.stackup.layers;
            let upto = |k: usize| layers[..k].iter().map(|l| l.thickness).sum::<Coord>();
            let depth = match (area.open_foil(side), side) {
                (Some(_), Side::Top) => {
                    upto(layers.iter().position(|l| l.is_copper()).unwrap_or(0))
                }
                (Some(_), Side::Bottom) => upto(
                    layers
                        .iter()
                        .rposition(|l| l.is_copper())
                        .map_or(layers.len(), |k| k + 1),
                ),
                (None, Side::Top) => 0,
                (None, Side::Bottom) => upto(layers.len()),
            };
            self.base - to_mm(area.depth + depth)
        };
        Seat {
            top: face(Side::Top),
            bottom: face(Side::Bottom),
        }
    }

    /// The foil whose lands are open on `side` of a cell.
    pub fn open_foil(&self, c: &Cell, side: Side) -> Option<CopperIndex> {
        self.flex.construction.areas[c.area].open_foil(side)
    }

    /// Each fitted component's body, flat, with the place it stands on and the motion there.
    pub fn bodies(&self) -> Vec<(SolidBody, Place, Rigid)> {
        let n = self.board.copper_count();
        self.board
            .footprints
            .values()
            .filter(|f| f.fitted)
            .filter_map(|f| {
                let body = solid_body(f, n, &self.seat(f))?;
                let at = (to_mm(f.at.x), to_mm(f.at.y));
                let place = self.footprint_place(f);
                Some((body, place, self.frame(place, at)))
            })
            .collect()
    }

    /// Where the middle of a footprint's lands goes, and the way its face points: what a
    /// connector mates to. `None` for a designator the board doesn't have.
    pub fn connector(&self, designator: &str) -> Option<([f64; 3], [f64; 3])> {
        let f = self.board.footprint_by_ref(designator)?;
        let place = self.footprint_place(f);
        let seat = self.seat(f);
        let (z, out) = match f.side {
            Side::Top => (seat.top, 1.0),
            Side::Bottom => (seat.bottom, -1.0),
        };
        let at = (to_mm(f.at.x), to_mm(f.at.y));
        let (r, _) = self.frame(place, at);
        Some((
            self.apply(place, [at.0, at.1, z]),
            [0, 1, 2].map(|k| r[k][2] * out),
        ))
    }
}

/// `area` divided by where each side's film is. A side with no coverlay in its stackup isn't
/// divided.
fn split(area: &PolySet, films: &[PolySet; 2], covers: [bool; 2]) -> Vec<([bool; 2], PolySet)> {
    let mut parts = vec![([false; 2], area.clone())];
    for k in 0..2 {
        if !covers[k] {
            continue;
        }
        parts = parts
            .into_iter()
            .flat_map(|(film, p)| {
                let mut on = film;
                on[k] = true;
                [
                    (on, p.intersection(&films[k])),
                    (film, p.difference(&films[k])),
                ]
            })
            .filter(|(_, p)| !p.is_empty())
            .collect();
    }
    parts
}

/// The slabs of one stiffener: a flat plate over the highest face under it, with adhesive
/// filling down to each cell.
fn backing(k: usize, s: &Stiffener, cells: &[Cell]) -> Vec<Backing> {
    let whole = s.area();
    let glue = s.attach.area(&whole);
    let up = s.side == Side::Top;
    let under: Vec<(&Cell, PolySet)> = cells
        .iter()
        .map(|c| (c, c.outline.intersection(&whole)))
        .filter(|(_, p)| crate::flex::construction::wider_than(p, SLIVER))
        .collect();
    let faces = under.iter().map(|(c, _)| if up { c.z1 } else { -c.z0 });
    let face = faces.fold(f64::NEG_INFINITY, f64::max) + to_mm(s.attach.thickness);
    let plate = s.plate.as_ref().map_or(0.0, |p| to_mm(p.thickness));
    let slab = |place, adhesive, outline, from: f64, to: f64| Backing {
        place,
        stiffener: k,
        adhesive,
        outline,
        z0: if up { from } else { -to },
        z1: if up { to } else { -from },
    };
    under
        .iter()
        .flat_map(|(c, p)| {
            let low = if up { c.z1 } else { -c.z0 };
            // Tape follows the face it is on; a plate stays flat.
            let top = if s.plate.is_some() {
                face
            } else {
                low + to_mm(s.attach.thickness)
            };
            let mut out = Vec::new();
            let under = p.intersection(&glue);
            if !under.is_empty() && top > low {
                out.push(slab(c.place, true, under, low, top));
            }
            if plate > 0.0 {
                out.push(slab(c.place, false, p.clone(), face, face + plate));
            }
            out
        })
        .collect()
}

/// A ring of the flat pattern in millimetres.
pub fn flat_ring(r: &[Point]) -> Vec<(f64, f64)> {
    super::ring_mm(r)
}
