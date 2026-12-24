//! The physical construction at every point of the flat pattern.
//!
//! - **Areas:** each region clipped to the board, then the rest of the board with the primary
//!   stackup. Areas never overlap. A point on a seam belongs to the region; where two regions
//!   meet, to the one written first.
//! - **Foils:** a copper layer's name is its identity. The primary stackup lists every foil,
//!   and a foil named in two stackups is one sheet of copper that runs through both, so its
//!   material, process and base thickness agree and foils keep their order. Plating may
//!   differ: a foil can be plated on the rigid islands and bare in the tail.
//! - **Height:** a shared foil lies in one plane, so it fixes how far each area's faces sit
//!   from the primary stackup's top face.
//!
//! [`Construction::issues`] holds what is wrong with the construction itself.

use super::{Issue, Subject};
use crate::geom::poly::{deflate, open, PolySet, Polygon, Ring};
use crate::geom::shape::interior_point;
use crate::geom::{mm, Coord, Point, ARC_TOL};
use crate::layer_set::CopperIndex;
use crate::layout::{Board, Side, StackRegion, Via, ViaKind};
use crate::stack::{DielectricRole, StackLayer, Stackup};
use std::collections::BTreeMap;

/// Seams that miss each other by no more than this count as meeting.
pub const SEAM_TOL: Coord = 1_000;
/// Primary-stackup strips narrower than this between a region and its neighbour or the board
/// edge are a seam drawn short.
pub const MIN_STRIP: Coord = 100_000;

/// One construction and where it applies.
#[derive(Clone, Debug)]
pub struct Area {
    /// The region's place in [`Board::regions`]; `None` for the rest of the board.
    pub region: Option<u32>,
    pub name: String,
    pub stackup: Stackup,
    pub outline: PolySet,
    /// Depth of this area's top face below the primary stackup's top face (negative above).
    pub depth: Coord,
    /// The board's index of each local copper layer, top to bottom.
    pub foils: Vec<CopperIndex>,
}

impl Area {
    /// Depths of the two outer faces below the primary stackup's top face.
    pub fn faces(&self) -> (Coord, Coord) {
        (self.depth, self.depth + self.stackup.thickness())
    }
    /// The foil nearest `side`.
    pub fn outer_foil(&self, side: Side) -> Option<CopperIndex> {
        match side {
            Side::Top => self.foils.first().copied(),
            Side::Bottom => self.foils.last().copied(),
        }
    }
    /// The outer foil of `side` when no base film lies over it. The one foil of a one-sided
    /// flex has its base film behind it, so its lands are open on the other side only.
    pub fn open_foil(&self, side: Side) -> Option<CopperIndex> {
        let foil = self.outer_foil(side)?;
        let is_copper = |l: &StackLayer| l.is_copper();
        let layers = &self.stackup.layers;
        let over = match side {
            Side::Top => &layers[..layers.iter().position(is_copper)?],
            Side::Bottom => &layers[layers.iter().rposition(is_copper)? + 1..],
        };
        let film = over.iter().any(|l| l.role() == Some(DielectricRole::Core));
        (!film).then_some(foil)
    }
}

#[derive(Clone, Debug)]
pub struct Construction {
    pub areas: Vec<Area>,
    /// Where each foil the board lists does not exist. Only foils some area lacks.
    pub missing: BTreeMap<CopperIndex, PolySet>,
    pub issues: Vec<Issue>,
    from: Inputs,
}

/// What the construction depends on, to tell when it is out of date.
#[derive(Clone, Debug, PartialEq)]
struct Inputs {
    outline: Polygon,
    stackup: Stackup,
    stackups: BTreeMap<String, Stackup>,
    regions: Vec<StackRegion>,
}

impl Inputs {
    fn of(b: &Board) -> Inputs {
        Inputs {
            outline: b.outline.clone(),
            stackup: b.stackup.clone(),
            stackups: b.stackups.clone(),
            regions: b.regions.clone(),
        }
    }
}

/// The board's outline as a filled set.
pub fn board_area(board: &Board) -> PolySet {
    polygon_set(&board.outline)
}

/// A drawn polygon as a filled set, whichever way its rings were drawn.
pub fn polygon_set(p: &Polygon) -> PolySet {
    let outer = PolySet::from_rings(vec![p.outer.clone()]);
    if p.holes.is_empty() {
        return outer;
    }
    outer.difference(&PolySet::from_rings(p.holes.clone()))
}

/// Whether a set has a part wider than `tol`.
pub fn wider_than(set: &PolySet, tol: Coord) -> bool {
    !set.is_empty() && !deflate(set, (tol / 2).max(1), ARC_TOL).is_empty()
}

/// A point inside the set.
pub fn inside(set: &PolySet) -> Point {
    interior_point(&set.rings()).unwrap_or_else(|| set.bbox().center())
}

impl Construction {
    pub fn of(board: &Board) -> Construction {
        let mut issues = Vec::new();
        let names = board.stackup.copper_names();
        let whole = board_area(board);
        // A region may run over a cutout: there is no board there to construct.
        let within = polygon_set(&Polygon::from_ring(board.outline.outer.clone()));
        let mut rest = whole.clone();
        let mut areas: Vec<Area> = Vec::new();
        let stack_subject = |name: &str| {
            let k = std::iter::once(&board.stackup.name)
                .chain(board.stackups.keys())
                .position(|n| n == name)
                .unwrap_or(0);
            Subject::Stackup(k as u32)
        };
        let mut lined_up: BTreeMap<&str, Option<Coord>> = BTreeMap::new();
        for (k, r) in board.regions.iter().enumerate() {
            let subject = Subject::Region(k as u32);
            let own = polygon_set(&r.outline);
            if own.is_empty() {
                let at = r.outline.outer.first().copied().unwrap_or_default();
                issues.push(Issue::error(
                    "region-outline",
                    subject,
                    at,
                    format!("region `{}` encloses no area", r.name),
                ));
                continue;
            }
            let outline = polygon_set(&Polygon::from_ring(r.outline.outer.clone()));
            let outside = outline.difference(&within);
            if wider_than(&outside, SEAM_TOL) {
                issues.push(Issue::error(
                    "region-outline",
                    subject,
                    inside(&outside),
                    format!("region `{}` reaches outside the board", r.name),
                ));
            }
            for a in &areas {
                let both = own.intersection(&a.outline);
                if wider_than(&both, SEAM_TOL) {
                    issues.push(Issue::error(
                        "region-overlap",
                        subject,
                        inside(&both),
                        format!(
                            "regions `{}` and `{}` overlap, so the construction there is ambiguous",
                            a.name, r.name
                        ),
                    ));
                }
            }
            let outline = own.intersection(&rest);
            rest = rest.difference(&own);
            let Some(stack) = board.stackup_named(&r.stackup) else {
                continue; // reported by `names`
            };
            let depth = *lined_up.entry(r.stackup.as_str()).or_insert_with(|| {
                match line_up(&board.stackup, stack) {
                    Ok(d) => Some(d),
                    Err(faults) => {
                        let at = inside(&own);
                        issues.extend(faults.into_iter().map(|(code, m)| {
                            Issue::error(code, stack_subject(&stack.name), at, m)
                        }));
                        None
                    }
                }
            });
            if !outline.is_empty() {
                areas.push(Area {
                    region: Some(k as u32),
                    name: r.name.clone(),
                    foils: foils(&names, stack),
                    stackup: stack.clone(),
                    outline,
                    depth: depth.unwrap_or(0),
                });
            }
        }
        if !areas.is_empty() {
            let strips = rest.difference(&open(&rest, MIN_STRIP / 2, ARC_TOL));
            for p in &strips.polys {
                let b = p.bbox();
                if (b.width() as f64).hypot(b.height() as f64) < mm(1.0) as f64 {
                    continue; // what opening rounds off a corner
                }
                let strip = PolySet {
                    polys: vec![p.clone()],
                };
                let near = areas.iter().find(|a| {
                    let grown = crate::geom::poly::inflate(&strip.rings(), SEAM_TOL, ARC_TOL);
                    !grown.intersection(&a.outline).is_empty()
                });
                if let Some(a) = near {
                    issues.push(Issue::error(
                        "region-seam",
                        Subject::Region(a.region.unwrap_or(0)),
                        inside(&strip),
                        format!(
                            "a strip of `{}` narrower than {} mm runs beside region `{}`; draw the seam to its neighbour or the board edge",
                            board.stackup.name,
                            crate::geom::to_mm(MIN_STRIP),
                            a.name
                        ),
                    ));
                }
            }
        }
        if !rest.is_empty() || areas.is_empty() {
            areas.push(Area {
                region: None,
                name: board.stackup.name.clone(),
                foils: (0..names.len() as CopperIndex).collect(),
                stackup: board.stackup.clone(),
                outline: rest,
                depth: 0,
            });
        }
        let mut missing = BTreeMap::new();
        for l in 0..names.len() as CopperIndex {
            let gone: Vec<Ring> = areas
                .iter()
                .filter(|a| !a.foils.contains(&l))
                .flat_map(|a| a.outline.rings())
                .collect();
            if !gone.is_empty() {
                missing.insert(l, PolySet::from_rings(gone));
            }
        }
        Construction {
            areas,
            missing,
            issues,
            from: Inputs::of(board),
        }
    }

    /// Whether the board's outline, stackups and regions are still the ones this was built from.
    pub fn is_current(&self, b: &Board) -> bool {
        self.from.outline == b.outline
            && self.from.stackup == b.stackup
            && self.from.stackups == b.stackups
            && self.from.regions == b.regions
    }

    /// Whether the board has more than one construction.
    pub fn is_regional(&self) -> bool {
        self.areas.len() > 1
    }

    /// The area at `p`, or `None` off the board. On a seam, the region written first.
    pub fn area_at(&self, p: Point) -> Option<&Area> {
        self.areas
            .iter()
            .find(|a| a.outline.contains(p) != Some(false))
    }

    /// The board area foil `l` exists on.
    pub fn foil_area(&self, l: CopperIndex) -> PolySet {
        PolySet::from_rings(
            self.areas
                .iter()
                .filter(|a| a.foils.contains(&l))
                .flat_map(|a| a.outline.rings())
                .collect(),
        )
    }

    /// The kind of via `v` is where it is drilled. A hole through every foil of a thin tail is
    /// a through via there, though the rigid stack has foils outside it.
    pub fn via_kind(&self, v: &Via, copper_count: CopperIndex) -> ViaKind {
        let foils = self.area_at(v.at).map(|a| a.foils.as_slice());
        match foils {
            Some([first, .., last]) | Some([first @ last]) if !v.micro => {
                match (v.from <= *first, v.to >= *last) {
                    (true, true) => ViaKind::Through,
                    (false, false) => ViaKind::Buried,
                    _ => ViaKind::Blind,
                }
            }
            _ => v.kind(copper_count),
        }
    }

    /// The seams of flexible construction with rigid: for each flexible area, the rigid
    /// board outside it.
    pub fn rigid(&self) -> PolySet {
        PolySet::from_rings(
            self.areas
                .iter()
                .filter(|a| !a.stackup.flexible)
                .flat_map(|a| a.outline.rings())
                .collect(),
        )
    }
    pub fn flexible(&self) -> PolySet {
        PolySet::from_rings(
            self.areas
                .iter()
                .filter(|a| a.stackup.flexible)
                .flat_map(|a| a.outline.rings())
                .collect(),
        )
    }
}

/// The board index of each of `stack`'s copper layers the primary stackup lists.
fn foils(names: &[String], stack: &Stackup) -> Vec<CopperIndex> {
    stack
        .copper_names()
        .iter()
        .filter_map(|n| names.iter().position(|x| x == n))
        .map(|i| i as CopperIndex)
        .collect()
}

type Fault = (&'static str, String);

/// How deep `stack`'s top face sits below `main`'s, from the layers they share.
fn line_up(main: &Stackup, stack: &Stackup) -> Result<Coord, Vec<Fault>> {
    if stack.name == main.name {
        return Ok(0);
    }
    let mut faults: Vec<Fault> = Vec::new();
    let index = |s: &Stackup, name: &str| s.layers.iter().position(|l| l.name == name);
    // Shared foils, as (place in main, place here).
    let shared: Vec<(usize, usize)> = stack
        .layers
        .iter()
        .enumerate()
        .filter(|(_, l)| l.is_copper())
        .filter_map(|(k, l)| Some((index(main, &l.name)?, k)))
        .collect();
    if let Some(w) = shared.windows(2).find(|w| w[0].0 > w[1].0) {
        faults.push((
            "foil-order",
            format!(
                "stackup `{}` has foil `{}` above `{}`; `{}` has them the other way",
                stack.name, stack.layers[w[0].1].name, stack.layers[w[1].1].name, main.name
            ),
        ));
    }
    for &(m, k) in &shared {
        let (a, b) = (&main.layers[m], &stack.layers[k]);
        let what = if a.base_thickness() != b.base_thickness() {
            Some(format!(
                "a base thickness of {} mm and {} mm",
                crate::geom::to_mm(a.base_thickness()),
                crate::geom::to_mm(b.base_thickness())
            ))
        } else if a.material != b.material {
            Some("different materials".to_owned())
        } else if a.foil.process != b.foil.process
            || a.foil.temper != b.foil.temper
            || a.foil.grain != b.foil.grain
        {
            Some("different foil types".to_owned())
        } else {
            None
        };
        if let Some(what) = what {
            faults.push((
                "foil-mismatch",
                format!(
                    "foil `{}` is one sheet of copper, but stackups `{}` and `{}` give it {what}",
                    a.name, main.name, stack.name
                ),
            ));
        }
    }
    let depth = |&(m, k): &(usize, usize)| main.base_span(m).0 - stack.base_span(k).0;
    let datum = match shared.first() {
        Some(first) => {
            let d = depth(first);
            // Foils of different thickness are already reported; the step follows from them.
            let alike = faults.iter().all(|(code, _)| *code != "foil-mismatch");
            if let Some(other) = shared
                .iter()
                .find(|s| (depth(s) - d).abs() > SEAM_TOL)
                .filter(|_| alike)
            {
                faults.push((
                    "stack-step",
                    format!(
                        "foils `{}` and `{}` are {} mm closer together in stackup `{}` than in `{}`; a foil that runs through both stays at one height",
                        main.layers[first.0].name,
                        main.layers[other.0].name,
                        crate::geom::to_mm(depth(other) - d),
                        stack.name,
                        main.name
                    ),
                ));
            }
            Some(d)
        }
        // A tail with no copper lines up by a film it shares.
        None => stack.layers.iter().enumerate().find_map(|(k, l)| {
            let m = main.layers.iter().position(|x| x == l)?;
            let top =
                |s: &Stackup, k: usize| s.layers[..k].iter().map(|l| l.thickness).sum::<Coord>();
            Some(top(main, m) - top(stack, k))
        }),
    };
    if datum.is_none() {
        faults.push((
            "stack-step",
            format!(
                "stackups `{}` and `{}` share no layer, so nothing joins them",
                main.name, stack.name
            ),
        ));
    }
    match (datum, faults.is_empty()) {
        (Some(d), true) => Ok(d),
        _ => Err(faults),
    }
}
