//! The board's regions, bends, films and stiffeners as the views draw them. Lengths are mm.

use crate::display::{xy, Xy};
use crate::flex::construction::polygon_set;
use crate::flex::fold::band;
use crate::flex::{Duty, FixedAt, FlexModel};
use crate::geom::poly::PolySet;
use crate::geom::{to_mm, Point};
use crate::layout::{Board, Side};
use serde::{Deserialize, Serialize};

/// Everything a board says about flexing. Absent on a board with one rigid construction.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FlexIndex {
    pub stackups: Vec<StackupRow>,
    pub regions: Vec<RegionRow>,
    pub bends: Vec<BendRow>,
    pub coverlays: Vec<CoverlayRow>,
    pub stiffeners: Vec<StiffenerRow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub folding: Option<FoldingRow>,
    pub states: Vec<FoldStateRow>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StackupRow {
    pub name: String,
    /// The stackup of the board outside its regions.
    pub main: bool,
    pub flexible: bool,
    pub thickness_mm: f64,
    /// Its layers from the top: name, kind and thickness.
    pub layers: Vec<(String, String, f64)>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RegionRow {
    pub name: String,
    pub stackup: String,
    pub flexible: bool,
    pub thickness_mm: f64,
    pub rings: Vec<Vec<Xy>>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BendRow {
    pub name: String,
    pub a: Xy,
    pub b: Xy,
    pub radius_mm: f64,
    pub angle: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duty: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cycles: Option<u64>,
    pub keepout_mm: f64,
    /// How much of the flat board it curves, across its line.
    pub length_mm: f64,
    /// Finished thickness there.
    pub thickness_mm: f64,
    /// The part of the board it curves, and that part with its setback on each side.
    pub strip: Vec<Vec<Xy>>,
    pub keep_clear: Vec<Vec<Xy>>,
    /// From the line toward the side that moves; `None` when nothing is fixed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moves: Option<Xy>,
    /// Its step in the folding order, from 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CoverlayRow {
    pub name: String,
    pub side: String,
    /// The film's edge as written; empty when it follows the flexible regions.
    pub written: Vec<Vec<Xy>>,
    pub film: Vec<Vec<Xy>>,
    pub windows: Vec<Vec<Xy>>,
    pub overlap_mm: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pad_windows_mm: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StiffenerRow {
    pub name: String,
    /// Adhesive tape, with no plate.
    pub tape: bool,
    pub side: String,
    pub rings: Vec<Vec<Xy>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material: Option<String>,
    /// The plate's thickness; 0 for tape.
    pub thickness_mm: f64,
    pub adhesive_mm: f64,
    pub pressure_sensitive: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_mm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_tolerance_mm: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FoldingRow {
    /// The reference of what stays still: `component:J1` or `point:3,2`.
    pub fixed: String,
    /// The bends of each step, in order.
    pub steps: Vec<Vec<String>>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FoldStateRow {
    pub name: String,
    pub kind: String,
    /// The bends it writes an angle for, degrees.
    pub angles: Vec<(String, f64)>,
}

fn rings(set: &PolySet) -> Vec<Vec<Xy>> {
    let ring = |r: Vec<Point>| r.into_iter().map(xy).collect();
    set.rings().into_iter().map(ring).collect()
}

fn side(s: Side) -> String {
    if s == Side::Top { "top" } else { "bottom" }.to_owned()
}

/// The board's flex rows, or `None` for a board with none.
pub fn flex(board: &Board) -> Option<FlexIndex> {
    // A stackup made for a region shows before the region is drawn.
    if !board.has_flex() && board.stackups.is_empty() {
        return None;
    }
    let m = FlexModel::of(board);
    let f = &board.flex;
    let stackup = |s: &crate::layout::Stackup, main: bool| StackupRow {
        name: s.name.clone(),
        main,
        flexible: s.flexible,
        thickness_mm: to_mm(s.thickness()),
        layers: s
            .layers
            .iter()
            .map(|l| {
                let kind = l.role().map_or_else(
                    || if l.is_copper() { "copper" } else { "film" }.to_owned(),
                    |r| r.word().to_owned(),
                );
                (l.name.clone(), kind, to_mm(l.thickness))
            })
            .collect(),
    };
    let setback = f.limits.length("bend_setback");
    let bends = f.bends.iter().zip(&m.folds.strips).enumerate();
    let step = |k: usize| m.folds.steps.iter().position(|s| s.contains(&k));
    Some(FlexIndex {
        stackups: std::iter::once(stackup(&board.stackup, true))
            .chain(board.stackups.values().map(|s| stackup(s, false)))
            .collect(),
        regions: board
            .regions
            .iter()
            .map(|r| {
                let s = board.stackup_named(&r.stackup);
                RegionRow {
                    name: r.name.clone(),
                    stackup: r.stackup.clone(),
                    flexible: s.is_some_and(|s| s.flexible),
                    thickness_mm: s.map_or(0.0, |s| to_mm(s.thickness())),
                    rings: rings(&polygon_set(&r.outline)),
                }
            })
            .collect(),
        bends: bends
            .map(|(k, (b, s))| {
                let half = s.as_ref().map_or(0, |s| s.half());
                let clear = (half + setback).max(b.keepout) as f64;
                let wide = PolySet::from_rings(match s {
                    Some(_) => vec![band(b, -clear, clear)],
                    None => Vec::new(),
                });
                BendRow {
                    name: b.name.clone(),
                    a: xy(b.a),
                    b: xy(b.b),
                    radius_mm: to_mm(b.radius),
                    angle: b.angle,
                    duty: b.duty.as_ref().map(|d| {
                        match d {
                            Duty::Install => "install",
                            Duty::Repeated(_) => "repeated",
                        }
                        .to_owned()
                    }),
                    cycles: match &b.duty {
                        Some(Duty::Repeated(m)) => Some(m.cycles),
                        _ => None,
                    },
                    keepout_mm: to_mm(b.keepout),
                    length_mm: s.as_ref().map_or(0.0, |s| s.length * 1e-6),
                    thickness_mm: s.as_ref().map_or(0.0, |s| to_mm(s.thickness)),
                    strip: s.as_ref().map_or_else(Vec::new, |s| rings(&s.area)),
                    keep_clear: rings(
                        &wide.intersection(&crate::flex::construction::board_area(board)),
                    ),
                    moves: s.as_ref().and_then(|s| {
                        let (_, sign) = m.folds.near_island(k, 0)?;
                        Some([s.across.0 * sign, s.across.1 * sign])
                    }),
                    step: step(k).map(|n| n + 1),
                }
            })
            .collect(),
        coverlays: f
            .coverlays
            .iter()
            .enumerate()
            .map(|(k, v)| CoverlayRow {
                name: v.name.clone(),
                side: side(v.side),
                written: v
                    .outline
                    .as_ref()
                    .map_or_else(Vec::new, |o| rings(&polygon_set(o))),
                film: rings(m.cover.extent(v.side)),
                windows: m
                    .cover
                    .openings(v.side)
                    .iter()
                    .filter(|o| o.coverlay as usize == k)
                    .flat_map(|o| rings(&o.area))
                    .collect(),
                overlap_mm: to_mm(v.overlap),
                pad_windows_mm: v.pad_windows.map(to_mm),
            })
            .collect(),
        stiffeners: f
            .stiffeners
            .iter()
            .map(|s| StiffenerRow {
                name: s.name.clone(),
                tape: s.plate.is_none(),
                side: side(s.side),
                rings: rings(&s.area()),
                material: s
                    .plate
                    .as_ref()
                    .map(|p| crate::runtime::flex_edit::material_word(&p.material)),
                thickness_mm: s.plate.as_ref().map_or(0.0, |p| to_mm(p.thickness)),
                adhesive_mm: to_mm(s.attach.thickness),
                pressure_sensitive: s.attach.pressure_sensitive,
                finished_mm: s.finished.map(|f| to_mm(f.thickness)),
                finished_tolerance_mm: s.finished.map(|f| to_mm(f.tolerance)),
            })
            .collect(),
        folding: f.folding.as_ref().map(|g| FoldingRow {
            fixed: match &g.fixed {
                FixedAt::Footprint(r) => crate::item_ref::ItemRef::Component(r.clone()),
                FixedAt::Point(p) => crate::item_ref::ItemRef::point(to_mm(p.x), to_mm(p.y)),
            }
            .to_string(),
            steps: g.steps.iter().map(|s| s.bends.clone()).collect(),
        }),
        states: f
            .states
            .iter()
            .map(|s| FoldStateRow {
                name: s.name.clone(),
                kind: s.kind.word().to_owned(),
                angles: s.angles.clone(),
            })
            .collect(),
    })
}
