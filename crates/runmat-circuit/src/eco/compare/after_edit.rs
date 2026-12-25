//! Pending changes after an edit that moved copper or parts and left every part's identity, nets
//! and room as they were. The same changes are pending: what one can differ in is the copper it
//! touches and the place it offers, so only the changes near the edit are compared again.

use super::*;
use crate::geom::{mm, Rect};
use crate::layout::ItemId;
use std::collections::{BTreeSet, HashMap, HashSet};

/// What an edit touched.
#[derive(Clone, Debug, Default)]
pub struct Edited {
    /// Names of the nets of the items it changed, before and after.
    pub nets: BTreeSet<String>,
    /// Boxes of the parts, tracks and vias among them, before and after.
    pub boxes: Vec<Rect>,
    /// Whether a part is among them: the free places may be others now.
    pub parts: bool,
}

impl Edited {
    /// The footprints of `of` with copper that may have changed.
    fn near(&self, board: &Board, of: impl Iterator<Item = ItemId>) -> BTreeSet<ItemId> {
        let boxes: Vec<Rect> = self.boxes.iter().map(|r| r.inflate(mm(0.1))).collect();
        let near = |id: &ItemId| {
            let own = board.footprints[id].bbox();
            boxes.iter().any(|r| r.intersects(&own))
        };
        of.filter(near).collect()
    }
}

/// Both directions' plans after `edited`.
pub fn after_edit(
    s: &Schematic,
    board: &Board,
    (forward, back): (EcoPlan, EcoPlan),
    edited: &Edited,
) -> (EcoPlan, EcoPlan) {
    (
        forward_after(s, board, forward, edited),
        back_after(s, board, back, edited),
    )
}

fn forward_after(s: &Schematic, board: &Board, mut plan: EcoPlan, edited: &Edited) -> EcoPlan {
    let o = plan.options.clone();
    let mut nets = Nets {
        renamed: BTreeMap::new(),
        new: Vec::new(),
    };
    let mut touched: HashSet<&str> = HashSet::new();
    let mut new_rooms: BTreeSet<&str> = BTreeSet::new();
    let mut places = false;
    for c in &plan.changes {
        match &c.op {
            Op::RenameNet { from, to } => {
                nets.renamed.insert(from.clone(), to.clone());
                nets.new.push(to.clone());
            }
            Op::AddNet { name, .. } => nets.new.push(name.clone()),
            Op::RemoveComponent { reference }
            | Op::SetFootprint { reference, .. }
            | Op::SetPadNet { reference, .. } => {
                touched.insert(reference);
            }
            Op::AddComponent { .. } => places = edited.parts,
            Op::SetRoom { name, .. } if c.kind == ChangeKind::AddRoom => {
                places = edited.parts;
                new_rooms.insert(name);
            }
            _ => {}
        }
    }
    let with_copper = board.footprints.values();
    let with_copper = with_copper.filter(|f| touched.contains(f.reference.as_str()));
    let near = edited.near(board, with_copper.map(|f| f.id));
    let any_part = places || !near.is_empty();
    let links = if any_part {
        link(s, board, &o)
    } else {
        Links {
            by_comp: BTreeMap::new(),
            unlinked: Vec::new(),
        }
    };
    let x = Inputs {
        s,
        nl: s.netlist,
        board,
        o: &o,
        root: &s.design.root,
        links: &links,
        base: &board.sync,
    };
    let mut b = Builder {
        changes: Vec::new(),
        direction: Direction::Forward,
    };
    for c in &plan.changes {
        match &c.op {
            Op::RenameNet { from, to } if edited.nets.contains(from) => {
                nets::renamed_net(&x, from, to, &mut b)
            }
            Op::RemoveNet { name } if edited.nets.contains(name) => {
                nets::dropped_net(&x, name, &mut b)
            }
            _ => {}
        }
    }
    if places {
        let staged = parts::new_parts(&x, &nets, &mut b);
        channels::new_rooms(&x, &staged, &new_rooms, &mut b);
    }
    if !near.is_empty() {
        for fid in links.unlinked.iter().filter(|f| near.contains(f)) {
            parts::dropped_part(&x, *fid, &mut b);
        }
        for (ci, fid) in links.by_comp.iter().filter(|(_, f)| near.contains(f)) {
            parts::linked_part(&x, &nets, *ci, *fid, &mut b);
        }
    }
    if replace(&mut plan, b.changes) {
        plan
    } else {
        compare(s, board, &o)
    }
}

fn back_after(s: &Schematic, board: &Board, mut plan: EcoPlan, edited: &Edited) -> EcoPlan {
    let swapped = plan.changes.iter().filter_map(|c| match &c.op {
        Op::SchSwapPins { path, .. } | Op::SchSwapGates { path, .. } => Some(path.as_str()),
        _ => None,
    });
    let swapped: HashSet<&str> = swapped.collect();
    if swapped.is_empty() {
        return plan;
    }
    let o = plan.options.clone();
    let links = link(s, board, &o);
    let is_swapped =
        |ci: &usize| swapped.contains(s.netlist.components[*ci].path.to_string().as_str());
    let parts = links.by_comp.iter().filter(|(ci, _)| is_swapped(ci));
    let near = edited.near(board, parts.map(|(_, f)| *f));
    let mut b = Builder {
        changes: Vec::new(),
        direction: Direction::Back,
    };
    for (ci, fid) in links.by_comp.iter().filter(|(_, f)| near.contains(f)) {
        back::linked_part_back(s, board, &o, *ci, *fid, &mut b);
    }
    if replace(&mut plan, b.changes) {
        plan
    } else {
        back_annotate(s, board, &o)
    }
}

/// Puts each change of `now` in the place of the plan's change with its id; `false` when the plan
/// lacks one.
fn replace(plan: &mut EcoPlan, now: Vec<Change>) -> bool {
    let shown = now.into_iter().filter(|c| !plan.options.hides(c.kind));
    let mut now: HashMap<String, Change> = shown.map(|c| (c.id.clone(), c)).collect();
    for old in &mut plan.changes {
        if now.is_empty() {
            break;
        }
        if let Some(mut new) = now.remove(&old.id) {
            // The same changes are pending, so it needs the ones it needed.
            new.requires = std::mem::take(&mut old.requires);
            *old = new;
        }
    }
    now.is_empty()
}
