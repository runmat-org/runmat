//! The drawing as it is kept between edits: its items, and the shapes made from them.
//!
//! The shapes are kept in cells: the items of one batch in one tile, or one large outline cut into
//! pieces. An edit makes again only the cells it takes items from or adds them to, so its cost
//! follows what it changes. Within a cell and a batch everything stays in the drawing's order, so an
//! edited drawing paints and picks the same as one sent whole.

use super::batch::{alike, is_finding, look_hash, Batch};
use super::buffers::{Buffers, Shapes, Spans};
use super::pick::PickIndex;
use super::shape;
use super::text::font::PlaneFont;
use super::tiles::{reach, Tile, Tiles};
use runmat_types::plane::{Bounds, Item, ScenePart};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

/// Cells made again leave gaps in the buffers, and each gap can be one more draw. The buffers are
/// packed when there are more than this and one for every [`GAPS`] cells, or much of them is unused.
const FEW_GAPS: usize = 64;
const GAPS: usize = 8;

/// An item and where its shapes are.
struct Held {
    item: Arc<Item>,
    /// Its batch; a finding is in none.
    group: Option<u32>,
    tile: Tile,
    number: u32,
    cut: bool,
}

#[derive(Default)]
struct Cell {
    /// Its items' slots, in the drawing's order.
    slots: Vec<u32>,
    spans: Spans,
    hosted: Vec<Arc<Item>>,
    stale: bool,
}

/// The items that draw alike.
struct Group {
    batch: Batch,
    cells: BTreeMap<Tile, Cell>,
    /// The pieces of its cut items, by slot.
    cut: HashMap<u32, Vec<(Tile, Spans)>>,
    /// The slot of its first item in the drawing's order.
    first: u32,
    stale: bool,
}

#[derive(Default)]
pub struct Drawing {
    /// An item keeps its slot for as long as edits keep it.
    slots: Vec<Option<Held>>,
    free: Vec<u32>,
    /// The slots in the drawing's order, and each slot's place in it.
    order: Vec<u32>,
    places: Vec<u32>,
    /// By slot: the hashes of the item's ID and net.
    names: Vec<[u64; 2]>,
    findings: Vec<u32>,
    /// `None` where a batch has lost its last item.
    groups: Vec<Option<Group>>,
    looks: HashMap<u64, Vec<u32>>,
    pub tiles: Tiles,
    pub buffers: Buffers,
    gaps: usize,
    /// Made at the first pick.
    index: Option<PickIndex>,
}

/// What an item can be asked for by.
#[derive(Clone, Copy)]
pub enum Name {
    Id,
    Net,
}

fn name_hash(name: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    name.hash(&mut hasher);
    hasher.finish()
}

/// What an edit has touched so far.
#[derive(Default)]
struct Touched {
    cells: Vec<(u32, Tile)>,
    groups: Vec<u32>,
    /// Cut items to be cut.
    cut: Vec<u32>,
    /// Slots that are free once the edit is done.
    gone: Vec<u32>,
}

impl Drawing {
    /// Takes an edit; the buffers are then in the state numbered `state`. True when every tile is a
    /// new one, so that a number held before means nothing now.
    pub fn edit(
        &mut self,
        parts: Vec<ScenePart>,
        bounds: &Bounds,
        font: &mut PlaneFont,
        state: u64,
    ) -> bool {
        let least = Tiles::least(bounds);
        let mut fresh: Vec<Vec<Arc<Item>>> = Vec::new();
        // Where each part's items were, and how many there are.
        let mut spans: Vec<(Option<usize>, usize)> = Vec::new();
        for part in parts {
            match part {
                ScenePart::Keep(first, count) => {
                    let first = first.min(self.order.len());
                    spans.push((Some(first), count.min(self.order.len() - first)));
                }
                ScenePart::New(new) => {
                    spans.push((None, new.len()));
                    fresh.push(new.into_iter().map(Arc::new).collect());
                }
            }
        }
        if !self.tiles.is(least) {
            // The drawing has doubled or halved: every item goes in other tiles.
            let mut fresh = fresh.into_iter();
            let mut all = Vec::new();
            for (kept, count) in &spans {
                match kept {
                    Some(first) => {
                        let slots = &self.order[*first..first + count];
                        all.extend(slots.iter().map(|slot| self.held(*slot).item.clone()));
                    }
                    None => all.extend(fresh.next().unwrap_or_default()),
                }
            }
            let before = std::mem::take(&mut self.buffers).state;
            *self = Self {
                tiles: Tiles::new(least),
                ..Self::default()
            };
            self.buffers.state = before;
            spans = vec![(None, all.len())];
            self.splice(&spans, vec![all], font, state);
            return true;
        }
        self.splice(&spans, fresh, font, state);
        false
    }

    fn splice(
        &mut self,
        spans: &[(Option<usize>, usize)],
        fresh: Vec<Vec<Arc<Item>>>,
        font: &mut PlaneFont,
        state: u64,
    ) {
        self.buffers.begin(state);
        if self.order.is_empty() {
            // Everything is written, so no copy has the rest.
            self.buffers.from = None;
        }
        let mut touched = Touched::default();
        let again = self.drop_unkept(spans, &mut touched);
        let last = std::mem::take(&mut self.order);
        self.order
            .reserve(spans.iter().map(|(_, count)| count).sum());
        let mut fresh = fresh.into_iter();
        for (kept, count) in spans {
            let start = self.order.len();
            match kept {
                Some(first) => self.order.extend(&last[*first..first + count]),
                None => {
                    for item in fresh.next().unwrap_or_default() {
                        let slot = self.add(item, &mut touched);
                        self.order.push(slot);
                    }
                }
            }
            if *kept != Some(start) {
                for (place, slot) in self.order.iter().enumerate().skip(start) {
                    self.places[*slot as usize] = place as u32;
                }
            }
        }
        if !again.is_empty() {
            for place in again {
                let item = self.held(self.order[place]).item.clone();
                self.order[place] = self.add(item, &mut touched);
            }
            for (place, slot) in self.order.iter().enumerate() {
                self.places[*slot as usize] = place as u32;
            }
        }
        self.make(&mut touched, font);
        let places = &self.places;
        let slots = &self.slots;
        self.findings.retain(|slot| slots[*slot as usize].is_some());
        self.findings.sort_by_key(|slot| places[*slot as usize]);
        self.free.append(&mut touched.gone);
        if last.is_empty() {
            // Made in the order they draw in, so there is nothing to close.
            self.gaps = 0;
        }
        self.pack();
    }

    /// Takes out what no part keeps, and marks what a part keeps in another order than before. Gives
    /// the new places that repeat an item another part already keeps.
    fn drop_unkept(
        &mut self,
        spans: &[(Option<usize>, usize)],
        touched: &mut Touched,
    ) -> Vec<usize> {
        let mut kept = Vec::new();
        let (mut start, mut furthest) = (0, 0);
        for (first, count) in spans {
            if let Some(first) = *first {
                if first < furthest {
                    for place in first..first + count {
                        self.mark(self.order[place], touched);
                    }
                }
                furthest = furthest.max(first + count);
                kept.push((first, *count, start));
            }
            start += count;
        }
        kept.sort_unstable();
        let mut again = Vec::new();
        let mut next = 0;
        for (first, count, start) in kept {
            for place in next..first {
                self.remove(self.order[place], touched);
            }
            again.extend((first..next.min(first + count)).map(|place| start + place - first));
            next = next.max(first + count);
        }
        for place in next..self.order.len() {
            self.remove(self.order[place], touched);
        }
        again
    }

    fn held(&self, slot: u32) -> &Held {
        self.slots[slot as usize]
            .as_ref()
            .expect("the order names only items held")
    }

    /// Marks what has to be made again when the item comes, goes or changes places.
    fn mark(&mut self, slot: u32, touched: &mut Touched) {
        let held = self.held(slot);
        let (tile, cut) = (held.tile, held.cut);
        let Some(id) = held.group else {
            return;
        };
        let group = self.groups[id as usize].as_mut().expect("held by an item");
        if !std::mem::replace(&mut group.stale, true) {
            touched.groups.push(id);
        }
        if !cut {
            let cell = group.cells.entry(tile).or_default();
            if !std::mem::replace(&mut cell.stale, true) {
                touched.cells.push((id, tile));
            }
        }
    }

    fn remove(&mut self, slot: u32, touched: &mut Touched) {
        self.mark(slot, touched);
        let held = self.slots[slot as usize].take().expect("marked");
        self.tiles.release(held.number);
        if let Some(index) = &mut self.index {
            index.remove(slot, &held.item);
        }
        if let (Some(id), true) = (held.group, held.cut) {
            let group = self.groups[id as usize].as_mut().expect("marked");
            for (_, spans) in group.cut.remove(&slot).into_iter().flatten() {
                self.buffers.drop(&spans);
            }
        }
        touched.gone.push(slot);
    }

    /// Gives the item a slot. Its shapes are made at the end of the edit.
    fn add(&mut self, item: Arc<Item>, touched: &mut Touched) -> u32 {
        let slot = self.free.pop().unwrap_or(self.slots.len() as u32);
        if slot as usize == self.slots.len() {
            self.slots.push(None);
            self.names.push([0; 2]);
            self.places.push(0);
        }
        self.names[slot as usize] = [
            name_hash(&item.id),
            item.net.as_deref().map_or(0, name_hash),
        ];
        if let Some(index) = &mut self.index {
            index.add(slot, &item);
        }
        let tile = self.tiles.of(reach(&item));
        let number = self.tiles.hold(tile);
        let cut = shape::is_cut(&item, &tile, &self.tiles);
        let group = if is_finding(&item) {
            self.findings.push(slot);
            None
        } else {
            let id = self.group(&item, slot);
            if cut {
                touched.cut.push(slot);
            } else {
                let group = self.groups[id as usize].as_mut().expect("just found");
                group.cells.entry(tile).or_default().slots.push(slot);
            }
            Some(id)
        };
        self.slots[slot as usize] = Some(Held {
            item,
            group,
            tile,
            number,
            cut,
        });
        self.mark(slot, touched);
        slot
    }

    /// The batch the item draws in.
    fn group(&mut self, item: &Arc<Item>, slot: u32) -> u32 {
        let ids = self.looks.entry(look_hash(item)).or_default();
        let known = ids.iter().find(|id| {
            let group = self.groups[**id as usize].as_ref();
            group.is_some_and(|g| alike(&g.batch.like, item))
        });
        if let Some(id) = known {
            return *id;
        }
        let group = Group {
            batch: Batch::new(item.clone()),
            cells: BTreeMap::new(),
            cut: HashMap::new(),
            first: slot,
            stale: false,
        };
        let empty = self.groups.iter().position(Option::is_none);
        let id = empty.unwrap_or(self.groups.len());
        if id == self.groups.len() {
            self.groups.push(None);
        }
        self.groups[id] = Some(group);
        ids.push(id as u32);
        id as u32
    }

    /// Makes the shapes of every cell and cut item touched, then lists each touched batch's again.
    fn make(&mut self, touched: &mut Touched, font: &mut PlaneFont) {
        let (places, slots) = (&self.places, &self.slots);
        let place = |slot: &u32| places[*slot as usize];
        let held = |slot: u32| slots[slot as usize].as_ref();
        let mut made = Shapes::default();
        touched.cells.sort_unstable();
        for (id, tile) in &touched.cells {
            let group = self.groups[*id as usize].as_mut().expect("touched");
            let cell = group.cells.get_mut(tile).expect("touched");
            cell.stale = false;
            cell.slots.retain(|slot| held(*slot).is_some());
            cell.slots.sort_unstable_by_key(place);
            made.clear();
            for held in cell.slots.iter().filter_map(|slot| held(*slot)) {
                shape::add(&held.item, (tile, held.number), font, false, &mut made);
            }
            let spans = self.buffers.put(&cell.spans, &made);
            self.gaps += usize::from(spans != cell.spans);
            cell.spans = spans;
            cell.hosted.clone_from(&made.hosted);
            if cell.slots.is_empty() {
                group.cells.remove(tile);
            }
        }
        touched
            .cut
            .sort_by_key(|slot| (held(*slot).and_then(|h| h.group), place(slot)));
        for slot in &touched.cut {
            let item = held(*slot).expect("just added");
            let home = (&item.tile, item.number);
            let pieces = shape::pieces(&item.item, home, &self.tiles, font);
            let buffers = &mut self.buffers;
            let put = |(tile, shapes)| (tile, buffers.put(&Spans::default(), &shapes));
            let pieces = pieces.into_iter().map(put).collect();
            self.gaps += 1;
            let id = item.group.expect("a cut item is no finding") as usize;
            let group = self.groups[id].as_mut().expect("held by an item");
            group.cut.insert(*slot, pieces);
        }
        for id in touched.groups.drain(..) {
            let group = self.groups[id as usize].as_mut().expect("touched");
            group.stale = false;
            let firsts = group.cells.values().map(|cell| &cell.slots[0]);
            match firsts.chain(group.cut.keys()).min_by_key(|s| place(s)) {
                Some(first) => {
                    group.first = *first;
                    group.list(place);
                }
                None => {
                    let look = look_hash(&group.batch.like);
                    self.groups[id as usize] = None;
                    let ids = self.looks.get_mut(&look).expect("listed by its look");
                    ids.retain(|i| *i != id);
                    if ids.is_empty() {
                        self.looks.remove(&look);
                    }
                }
            }
        }
    }

    /// Closes the gaps edits have left once there are many.
    fn pack(&mut self) {
        let groups = self.groups.iter().flatten();
        let cells: usize = groups.map(|g| g.cells.len() + g.cut.len()).sum();
        if self.gaps <= FEW_GAPS + cells / GAPS && !self.buffers.is_sparse() {
            return;
        }
        self.gaps = 0;
        let places = &self.places;
        let place = |slot: &u32| places[*slot as usize];
        let groups = self.groups.iter_mut().flatten();
        self.buffers.pack(groups.flat_map(|g| {
            let mut cut: Vec<_> = g.cut.iter_mut().collect();
            cut.sort_unstable_by_key(|(slot, _)| place(slot));
            let pieces = cut.into_iter().flat_map(|(_, pieces)| pieces);
            let cells = g.cells.values_mut().map(|cell| &mut cell.spans);
            cells.chain(pieces.map(|(_, spans)| spans))
        }));
        for group in self.groups.iter_mut().flatten() {
            group.list(place);
        }
    }

    /// The batches by number, each with the place of its first item.
    pub fn batches(&self) -> impl Iterator<Item = (u32, &Batch, u32)> {
        let groups = self.groups.iter().zip(0..);
        groups.filter_map(|(group, id)| {
            let group = group.as_ref()?;
            Some((id, &group.batch, self.places[group.first as usize]))
        })
    }

    pub fn batch(&self, id: u32) -> Option<&Batch> {
        Some(&self.groups.get(id as usize)?.as_ref()?.batch)
    }

    pub fn findings(&self) -> impl Iterator<Item = &Arc<Item>> {
        self.findings.iter().map(|slot| &self.held(*slot).item)
    }

    /// The items with one of these IDs or nets, in the drawing's order.
    pub fn named<'a>(&self, by: Name, names: impl Iterator<Item = &'a str>) -> Vec<&Arc<Item>> {
        let names: HashSet<&str> = names.collect();
        if names.is_empty() {
            return Vec::new();
        }
        let own = |item: &Item| match by {
            Name::Id => names.contains(item.id.as_str()),
            Name::Net => item.net.as_deref().is_some_and(|net| names.contains(net)),
        };
        let mut hashes: Vec<u64> = names.iter().map(|name| name_hash(name)).collect();
        hashes.sort_unstable();
        let one = hashes[0];
        let few = hashes.len() == 1;
        let asked = |hash: u64| hash == one || (!few && hashes.binary_search(&hash).is_ok());
        let of = self.names.iter().zip(&self.slots).zip(&self.places);
        let mut found: Vec<(u32, &Arc<Item>)> = of
            .filter(|((hashes, _), _)| asked(hashes[by as usize]))
            .filter_map(|((_, held), place)| Some((*place, &held.as_ref()?.item)))
            .filter(|(_, item)| own(item))
            .collect();
        found.sort_unstable_by_key(|(place, _)| *place);
        found.into_iter().map(|(_, item)| item).collect()
    }

    /// The items at a point, best pick first, as places in the drawing's order.
    pub fn at(&mut self, x: f64, y: f64, slop: f64) -> Vec<u32> {
        let (slots, places) = (&self.slots, &self.places);
        let index = self.index.get_or_insert_with(|| {
            let mut index = PickIndex::default();
            for slot in &self.order {
                let held = slots[*slot as usize].as_ref();
                index.add(*slot, &held.expect("in the order").item);
            }
            index
        });
        index.at([x, y], slop, |slot| {
            let held = slots[slot as usize].as_ref()?;
            Some((&*held.item, places[slot as usize]))
        })
    }
}

impl Group {
    /// Lists the shapes of its cells, then of its cut items in the drawing's order.
    fn list(&mut self, place: impl Fn(&u32) -> u32) {
        self.batch.clear();
        for (tile, cell) in &self.cells {
            self.batch.add(Some(*tile), &cell.spans);
            self.batch.hosted.extend(cell.hosted.iter().cloned());
        }
        let mut cut: Vec<_> = self.cut.iter().collect();
        cut.sort_unstable_by_key(|(slot, _)| place(slot));
        for (tile, spans) in cut.into_iter().flat_map(|(_, pieces)| pieces) {
            self.batch.add(Some(*tile), spans);
        }
    }
}
