//! The mass properties of a board with regions or flex statements, flat or folded.
//!
//! Every slab of [`LocalBoard`] weighs its own layers: the tail has only the tail's foils and
//! films, a coverlay window has no film, and a stiffener adds its plate and adhesive. Each slab
//! moves with the pose. Round a bend it is taken in bands of at most [`BAND`] degrees, each at
//! its own place on the curve.

use super::{
    area_centroid, box_inertia, combine, component_items, BoardMass, MassItem, MassSource,
};
use super::{pcb_source, COPPER_DENSITY};
use crate::board3d::LocalBoard;
use crate::elab::Netlist;
use crate::flex::fold::band;
use crate::flex::pose::{Place, PoseRequest};
use crate::flex::FlexModel;
use crate::geom::poly::PolySet;
use crate::layout::{Board, Side, StackKind};
use crate::library::Pool;
use std::collections::BTreeMap;

/// The most a strip turns in one band, degrees.
const BAND: f64 = 5.0;

type Turn = [[f64; 3]; 3];

/// `r · i · rᵀ`.
fn turned(r: &Turn, i: &Turn) -> Turn {
    std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            (0..3)
                .flat_map(|k| (0..3).map(move |l| (k, l)))
                .map(|(k, l)| r[a][k] * i[k][l] * r[b][l])
                .sum()
        })
    })
}

fn moved(item: MassItem, r: &Turn, t_mm: &[f64; 3]) -> MassItem {
    let c = item.center;
    MassItem {
        center: std::array::from_fn(|k| {
            (0..3).map(|j| r[k][j] * c[j]).sum::<f64>() + t_mm[k] * 1e-3
        }),
        inertia: turned(r, &item.inertia),
        ..item
    }
}

struct Weigher<'a> {
    local: LocalBoard<'a>,
    items: Vec<MassItem>,
}

impl Weigher<'_> {
    /// Adds `shape` of the flat pattern on `place`, from height `z0` to `z1` (m).
    fn add(&mut self, name: &str, place: Place, shape: &PolySet, z: (f64, f64), density: f64) {
        let bands: Vec<PolySet> = match place {
            Place::Strip { bend, .. } if self.local.curve(place).is_some() => {
                let length = self.local.flex.folds.strips[bend]
                    .as_ref()
                    .map_or(0.0, |s| s.length);
                let n = (self.local.pose.angle(bend).abs() / BAND).ceil().max(1.0) as usize;
                let edge = |i: usize| length * (i as f64 / n as f64 - 0.5);
                let line = &self.local.board.flex.bends[bend];
                (0..n)
                    .map(|i| {
                        let b = PolySet::from_rings(vec![band(line, edge(i), edge(i + 1))]);
                        shape.intersection(&b)
                    })
                    .collect()
            }
            _ => vec![shape.clone()],
        };
        for part in bands.iter().filter(|p| !p.is_empty()) {
            let rings = part.rings();
            let (area, c) = area_centroid(rings.iter());
            let mass = area * (z.1 - z.0) * density;
            if mass <= 0.0 {
                continue;
            }
            let bb = part.bbox();
            let size = [
                (bb.max.x - bb.min.x) as f64 * 1e-9,
                (bb.max.y - bb.min.y) as f64 * 1e-9,
                z.1 - z.0,
            ];
            let (r, t) = self.local.frame(place, (c[0] * 1e3, c[1] * 1e3));
            self.items.push(moved(
                MassItem {
                    name: name.to_owned(),
                    mass,
                    center: [c[0], c[1], (z.0 + z.1) / 2.0],
                    inertia: box_inertia(mass, size),
                    source: MassSource::Stackup,
                },
                &r,
                &t,
            ));
        }
    }
}

/// The board's mass properties in a pose, or why it can't fold into it.
pub fn posed_mass(
    board: &Board,
    netlist: Option<&Netlist>,
    pool: Option<&Pool>,
    pose: &PoseRequest,
) -> Result<BoardMass, String> {
    if !board.has_flex() {
        if let PoseRequest::State { name } = pose {
            return Err(format!("the layout has no fold state `{name}`"));
        }
        return Ok(super::board_mass(board, netlist, pool));
    }
    let flex = FlexModel::of(board);
    let mut w = Weigher {
        local: LocalBoard::of(board, &flex, pose)?,
        items: Vec::new(),
    };
    let names = board.stackup.copper_names();
    let source = pcb_source(board, netlist, pool, &BTreeMap::new());
    let mut copper: BTreeMap<&str, PolySet> = BTreeMap::new();
    for r in &source.copper {
        let foil = copper.entry(r.layer.as_str()).or_default();
        *foil = foil.union(&r.area);
    }
    let top = crate::geom::to_mm(board.stackup.thickness());
    let height = |depth: crate::geom::Coord| (top - crate::geom::to_mm(depth)) * 1e-3;
    for c in w.local.cells.clone() {
        let area = &flex.construction.areas[c.area];
        let section = flex.cover.section_with(area, c.film[0], c.film[1]);
        let layers = &area.stackup.layers;
        let mut foils = area.foils[layers[..section.layers.start]
            .iter()
            .filter(|l| l.is_copper())
            .count()..]
            .iter();
        let mut depth = section.top;
        for l in &layers[section.layers] {
            let z = (height(depth + l.thickness), height(depth));
            depth += l.thickness;
            match l.kind {
                StackKind::Copper { .. } => {
                    let name = foils.next().and_then(|f| names.get(*f as usize));
                    let Some((name, drawn)) = name.and_then(|n| Some((n, copper.get(n.as_str())?)))
                    else {
                        continue;
                    };
                    let here = drawn.intersection(&c.outline);
                    w.add(&format!("copper/{name}"), c.place, &here, z, COPPER_DENSITY);
                }
                // Art and process layers, not laminate.
                StackKind::Silkscreen | StackKind::Paste => {}
                StackKind::SolderMask | StackKind::Coverlay => {
                    let name = format!("mask/{}", l.name);
                    w.add(&name, c.place, &c.outline, z, l.material.density);
                }
                _ => {
                    let name = format!("dielectric/{}", l.name);
                    w.add(&name, c.place, &c.outline, z, l.material.density);
                }
            }
        }
    }
    for b in w.local.backings.clone() {
        let s = &board.flex.stiffeners[b.stiffener];
        let material = match &s.plate {
            Some(p) if !b.adhesive => &p.material,
            _ => &s.attach.material,
        };
        let name = format!("stiffener/{}", s.name);
        let z = (b.z0 * 1e-3, b.z1 * 1e-3);
        w.add(&name, b.place, &b.outline, z, material.density);
    }
    let Weigher { local, mut items } = w;
    let parts = component_items(board, netlist, pool, |f| {
        let seat = local.seat(f);
        1e-3 * match f.side {
            Side::Top => seat.top,
            Side::Bottom => seat.bottom,
        }
    });
    for item in parts {
        let f = item
            .name
            .strip_prefix("component/")
            .and_then(|d| board.footprint_by_ref(d));
        let Some(f) = f else { continue };
        let at = (crate::geom::to_mm(f.at.x), crate::geom::to_mm(f.at.y));
        let (r, t) = local.frame(local.footprint_place(f), at);
        items.push(moved(item, &r, &t));
    }
    Ok(combine(items))
}
