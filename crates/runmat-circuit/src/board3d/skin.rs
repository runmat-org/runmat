//! The outer layers of a flex board as their own solids: copper, coverlay and solder mask.
//!
//! A slab of [`LocalBoard`] is the whole stack at its place. When a STEP file asks for the
//! copper, the slab is divided at the layers' own heights: each outer foil gives way to the
//! copper on it, and the coverlay over the foil becomes its own piece. So nothing overlaps, and
//! the pieces add up to the board's true thickness. The solder mask is divided the same way
//! where the stackup lists it. Where no stackup does, it lies `MASK_T` thick on the rigid
//! faces. Its openings are the ones the mask's Gerber file has.

use super::flex::filled;
use super::{colors, Cell, LocalBoard, MASK_T, TOL};
use crate::fab::flex::{mask_openings, masked};
use crate::geom::poly::{circle_ring, PolySet, Ring};
use crate::geom::shape::Prim;
use crate::geom::to_mm;
use crate::layer_set::CopperIndex;
use crate::layout::{Board, Side, StackKind};
use std::collections::BTreeMap;

/// Which outer layers are written apart from the board.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SkinLayers {
    pub copper: bool,
    pub mask: bool,
}

/// A slab of one layer at one place: its reference, color, outline and heights (mm).
pub(super) struct Slab {
    pub reference: String,
    pub color: [f64; 4],
    pub outline: PolySet,
    pub z0: f64,
    pub z1: f64,
}

pub(super) struct Skin {
    layers: SkinLayers,
    names: Vec<String>,
    copper: BTreeMap<CopperIndex, PolySet>,
    /// Per side: where the mask is.
    mask: [PolySet; 2],
}

const SIDES: [Side; 2] = [Side::Top, Side::Bottom];

fn side_word(k: usize) -> &'static str {
    ["top", "bottom"][k]
}

/// The copper of foil `l`: pours, tracks, via rings and pads, with the holes drilled out.
fn foil_copper(board: &Board, l: CopperIndex) -> PolySet {
    let n = board.copper_count();
    let mut prims: Vec<Prim> = Vec::new();
    let mut holes: Vec<Ring> = Vec::new();
    for t in board.tracks.values().filter(|t| t.layer == l) {
        prims.extend(t.prims());
    }
    for v in board.vias.values().filter(|v| v.layers().any(|x| x == l)) {
        prims.push(Prim::circle(v.at, v.diameter / 2));
        holes.push(circle_ring(v.at, v.drill / 2, TOL));
    }
    for f in board.footprints.values() {
        for p in f.pads(n) {
            if p.layers.contains(&l) {
                prims.push(p.prim.clone());
            }
        }
    }
    holes.extend(super::solid::hole_rings(board));
    let mut set = filled(&prims);
    for z in board.zones.values() {
        if let Some(fill) = z.fill.get(&l) {
            set = set.union(fill);
        }
    }
    set.difference(&PolySet::from_rings(holes))
}

impl Skin {
    pub fn of(local: &LocalBoard, layers: SkinLayers) -> Skin {
        let board = local.board;
        let mut copper = BTreeMap::new();
        if layers.copper {
            for a in &local.flex.construction.areas {
                for l in SIDES.into_iter().filter_map(|s| a.outer_foil(s)) {
                    copper.entry(l).or_insert_with(|| foil_copper(board, l));
                }
            }
        }
        let mask = SIDES.map(|side| {
            if !layers.mask {
                return PolySet::new();
            }
            let backed = PolySet::from_rings(
                board
                    .flex
                    .stiffeners
                    .iter()
                    .filter(|s| s.side == side)
                    .flat_map(|s| s.area().rings())
                    .collect(),
            );
            masked(board, local.flex, side)
                .difference(&mask_openings(board, side))
                .difference(&backed)
        });
        Skin {
            layers,
            names: board.stackup.copper_names(),
            copper,
            mask,
        }
    }

    /// The slabs of a cell, whose own colour is `base`.
    pub fn slabs(&self, local: &LocalBoard, c: &Cell, base: [f64; 4]) -> Vec<Slab> {
        let area = &local.flex.construction.areas[c.area];
        let section = local.flex.cover.section_with(area, c.film[0], c.film[1]);
        let layers = &area.stackup.layers;
        let outer = |s| match s {
            Side::Top => layers.iter().position(|l| l.is_copper()),
            Side::Bottom => layers.iter().rposition(|l| l.is_copper()),
        };
        let (first, last) = (outer(Side::Top), outer(Side::Bottom));
        let covers = SIDES.map(|s| area.stackup.cover(s));
        let mut out: Vec<Slab> = Vec::new();
        let mut z = c.z1;
        for k in section.layers.clone() {
            let l = &layers[k];
            let z1 = z;
            z -= to_mm(l.thickness);
            let above = first.is_some_and(|f| k < f);
            let below = last.is_some_and(|f| k > f);
            let side = usize::from(!above);
            let foil = [(first, Side::Top), (last, Side::Bottom)]
                .into_iter()
                .find(|(at, _)| *at == Some(k))
                .and_then(|(_, s)| area.outer_foil(s));
            let (reference, color, outline) = match foil {
                Some(foil) if self.layers.copper => {
                    let name = self.names.get(foil as usize).cloned().unwrap_or_default();
                    let art = self.copper.get(&foil).map(|a| a.intersection(&c.outline));
                    (
                        format!("copper {name}"),
                        colors::FINISH,
                        art.unwrap_or_default(),
                    )
                }
                _ if self.layers.mask && l.kind == StackKind::SolderMask && (above || below) => (
                    format!("solder mask {}", side_word(side)),
                    colors::MASK,
                    self.mask[side].intersection(&c.outline),
                ),
                _ if self.layers.copper && covers[side].contains(&k) && (above || below) => (
                    format!("coverlay {}", side_word(side)),
                    colors::COVERLAY,
                    c.outline.clone(),
                ),
                _ => ("board".to_owned(), base, c.outline.clone()),
            };
            match out.last_mut() {
                // Neighbouring layers of one body are one solid.
                Some(s) if s.reference == reference => s.z0 = z,
                _ => out.push(Slab {
                    reference,
                    color,
                    outline,
                    z0: z,
                    z1,
                }),
            }
        }
        if self.layers.mask {
            for (k, side) in SIDES.into_iter().enumerate() {
                let listed = layers.iter().any(|l| l.kind == StackKind::SolderMask);
                if listed {
                    continue;
                }
                let (z0, z1) = match side {
                    Side::Top => (c.z1, c.z1 + MASK_T),
                    Side::Bottom => (c.z0 - MASK_T, c.z0),
                };
                out.push(Slab {
                    reference: format!("solder mask {}", side_word(k)),
                    color: colors::MASK,
                    outline: self.mask[k].intersection(&c.outline),
                    z0,
                    z1,
                });
            }
        }
        out.retain(|s| !s.outline.is_empty() && s.z1 > s.z0);
        out
    }
}
