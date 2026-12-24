//! A recompile after an edit of a few items: the board's rules, fills, checks and projection are
//! brought up to date around them, and the rest is kept.

use super::*;

/// The copper layers an item is on (all of them for footprints, whose pads may be through).
pub(super) fn item_layers(board: &Board, item: &BoardItem) -> Vec<CopperIndex> {
    let n = board.copper_count();
    match item {
        BoardItem::Track(t) => vec![t.layer],
        BoardItem::Via(v) => (v.from..=v.to).collect(),
        BoardItem::Footprint(_) | BoardItem::Zone(_) | BoardItem::Keepout(_) => (0..n).collect(),
        _ => Vec::new(),
    }
}

pub(super) fn item_bbox(board: &Board, item: &BoardItem) -> crate::geom::Rect {
    use crate::geom::Rect;
    match item {
        BoardItem::Track(t) => t.prims().iter().fold(Rect::EMPTY, |r, p| r.union(p.bbox())),
        BoardItem::Via(v) => Rect::new(v.at, v.at).inflate(v.diameter / 2),
        BoardItem::Footprint(f) => {
            let n = board.copper_count();
            f.pads(n)
                .iter()
                .fold(f.bbox(), |r, p| r.union(p.prim.bbox()))
        }
        BoardItem::Keepout(k) => k.outline.bbox(),
        BoardItem::Zone(z) => z.outline.bbox(),
        _ => Rect::EMPTY,
    }
}

/// The DRC and rules items of a board item: a footprint with its pads.
fn bitems(board: &Board, item: &BoardItem, out: &mut Vec<BItem>) {
    match item {
        BoardItem::Footprint(f) => {
            out.push(BItem::Footprint(f.id));
            let n = board.copper_count();
            out.extend(f.pads(n).iter().map(|p| BItem::Pad(f.id, p.index as u32)));
        }
        BoardItem::Track(t) => out.push(BItem::Track(t.id)),
        BoardItem::Via(v) => out.push(BItem::Via(v.id)),
        BoardItem::Zone(z) => out.push(BItem::Zone(z.id)),
        _ => {}
    }
}

impl Session {
    pub(super) fn patch(
        &mut self,
        text: &str,
        state: BoardState,
        delta: BoardDelta,
        options: &CompileOptions,
    ) {
        let BoardState {
            path,
            mut parsed,
            mut rules,
            rule_errors,
            mut fills,
            mut drc,
            eco,
            mut plans,
            mut designators,
            mut index,
            ..
        } = state;
        let board = parsed.board.as_mut().expect("read");
        // The items the change touched, old and new.
        let mut changed: Vec<BItem> = Vec::new();
        let mut removed: Vec<BItem> = Vec::new();
        let mut dirty = FillDirty::default();
        let reach = rules.max_clearance() + crate::geom::mm(1.0);
        // ECO compares footprints' identity, values and nets, and which room holds each.
        let rooms_of = |b: &Board, f: &crate::layout::Footprint| -> Vec<bool> {
            b.rooms
                .iter()
                .map(|r| r.outline.contains(f.at) == Some(true))
                .collect()
        };
        let eco_view = |b: &Board, f: &crate::layout::Footprint| {
            (
                f.reference.clone(),
                f.component.clone(),
                f.value.clone(),
                f.pad_nets.clone(),
                f.fitted,
                f.properties.clone(),
                f.package.name.clone(),
                rooms_of(b, f),
            )
        };
        let mut footprints_changed = false;
        let mut nets: BTreeSet<crate::layout::NetId> = BTreeSet::new();
        let item_nets = |item: &BoardItem, nets: &mut BTreeSet<crate::layout::NetId>| match item {
            BoardItem::Track(t) => nets.extend(t.net),
            BoardItem::Via(v) => nets.extend(v.net),
            BoardItem::Zone(z) => nets.extend(z.net),
            BoardItem::Footprint(f) => nets.extend(f.pad_nets.values().copied()),
            _ => {}
        };
        for old in &delta.replaced {
            item_nets(old, &mut nets);
            if let BoardItem::Footprint(f) = old {
                let same = board
                    .footprints
                    .get(&f.id)
                    .is_some_and(|now| eco_view(board, now) == eco_view(board, f));
                footprints_changed |= !same;
            }
        }
        for old in &delta.replaced {
            let r = item_bbox(board, old).inflate(reach);
            for l in item_layers(board, old) {
                dirty.add(l, r);
            }
            if delta.removed.contains(&old.id()) {
                bitems(board, old, &mut removed);
            }
        }
        for id in &delta.changed {
            if let Some(item) = crate::syntax::board::item_of(board, *id) {
                let r = item_bbox(board, &item).inflate(reach);
                for l in item_layers(board, &item) {
                    dirty.add(l, r);
                }
                if let BoardItem::Footprint(f) = &item {
                    footprints_changed |= !delta.replaced.iter().any(|o| o.id() == f.id);
                }
                item_nets(&item, &mut nets);
                bitems(board, &item, &mut changed);
            }
        }
        // A footprint whose pads went away: its old pads are removed items.
        for old in &delta.replaced {
            if let BoardItem::Footprint(f) = old {
                if let Some(now) = board.footprints.get(&f.id) {
                    let n = board.copper_count();
                    let have = now.pads(n).len() as u32;
                    for p in f.pads(n) {
                        if p.index as u32 >= have {
                            removed.push(BItem::Pad(f.id, p.index as u32));
                        }
                    }
                }
            }
        }
        let t = now();
        // The pairs the whole run took: a board edit doesn't change the circuit's pairs.
        let pairs = drc.diff_pairs().to_vec();
        let g = BoardGraph::new(board, &pairs);
        rules.single.items_changed(&g, &changed, &removed);
        rules.pair.items_changed(&g, &changed, &removed);
        drop(g);
        self.timings.rules = t.elapsed();
        let t = now();
        let (reports, fill_change) = fill_zones_cached(board, &rules, &pairs, &mut fills, &dirty);
        self.timings.fill = t.elapsed();
        let t = now();
        let mut drc_changed = changed.clone();
        for (z, _) in &fill_change.merged {
            drc_changed.push(BItem::Zone(*z));
        }
        drc_changed.sort();
        drc_changed.dedup();
        drc.update(board, &rules, &drc_changed, &removed, Some(&reports));
        self.timings.drc = t.elapsed();
        let s = self.schematic.as_ref().expect("synced");
        let t = now();
        // Unchanged plans have unchanged rows, set aside from the comparison below.
        let mut eco_rows = None;
        if footprints_changed || options.eco != eco {
            plans = super::super::plans(&s.project, board, options.eco.as_ref());
        } else {
            let rows = (&mut index.eco, &mut index.back_annotation);
            eco_rows = Some((std::mem::take(rows.0), std::mem::take(rows.1)));
        }
        self.timings.eco = t.elapsed();
        let t = now();
        let mut items: BTreeSet<ItemId> = delta.changed.iter().copied().collect();
        items.extend(delta.removed.iter().copied());
        for (z, _) in &fill_change.merged {
            items.insert(*z);
            nets.extend(board.zones.get(z).and_then(|z| z.net));
        }
        // A part that moved may push the designators beside it elsewhere: those parts' rows change too.
        let is_part = |item: &BoardItem| matches!(item, BoardItem::Footprint(_));
        let parts_changed = delta.replaced.iter().any(is_part)
            || delta
                .changed
                .iter()
                .any(|id| board.footprints.contains_key(id));
        if parts_changed {
            let now = crate::designators::designators(board);
            items.extend(
                now.iter()
                    .filter(|(id, d)| designators.get(id) != Some(d))
                    .map(|(id, _)| *id),
            );
            designators = now;
        }
        // What the delta compares: the old rows of the items rebuilt below, and the fields
        // rebuilt whole. Every other row moves over unchanged.
        let refs: HashSet<&str> = items
            .iter()
            .filter_map(|id| board.footprints.get(id))
            .map(|f| f.reference.as_str())
            .collect();
        let base = super::super::delta::PatchBase::take(
            &mut index,
            |id| items.contains(&ItemId(id)),
            |r| refs.contains(r),
        );
        drop(refs);
        let reuse = index.board.take().map(|old| crate::index::Reuse {
            old,
            items: &items,
            nets: &nets,
        });
        add_board_reusing(&mut index, board, &rules, &drc, &designators, reuse);
        if eco_rows.is_none() {
            add_eco(&mut index, &plans.0, &plans.1, board);
        }
        self.change = Some(base.map(|b| super::super::delta::patched_delta(&b, &index)));
        if let Some((forward, back)) = eco_rows {
            index.eco = forward;
            index.back_annotation = back;
        }
        let parts = items.iter().filter_map(|id| board.footprints.get(id));
        let parts = parts.map(|f| f.reference.clone()).collect();
        self.rebuilt = Some(crate::index::Rebuilt { items, parts });
        self.timings.index = t.elapsed();
        self.board = Some(BoardState {
            path,
            text: text.to_owned(),
            parsed,
            rules,
            rule_errors,
            fills,
            drc,
            eco: options.eco.clone(),
            plans,
            designators,
            index,
        });
    }
}
