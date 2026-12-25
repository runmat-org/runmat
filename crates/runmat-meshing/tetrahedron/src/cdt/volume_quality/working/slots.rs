//! Slot-indexed copy of each live cell's grading dependency. Scoped grading reads caps, raw
//! lengths and adjacency of the accepted graph by topology slot; this index answers those reads
//! in constant time instead of resolving each slot's identity key through the cell map.
//!
//! Every write goes through [`WorkingVolumeQuality::replace`], so trials and rollback keep the
//! index current. A slot holds the last live record written for it. A removal clears the slot
//! only when the slot still holds the removed cell's tag, so a rollback that restores a cell
//! before it removes the later cell at the same slot keeps the restored record. An empty slot is
//! not proof of absence: readers fall back to the cell map, which keeps every answer exact.
use super::*;

#[derive(Clone, Copy, Default)]
pub(super) struct SlotGrading {
    /// Zero marks an empty slot; [`slot_tag`] never returns zero.
    tag: u64,
    pub(super) cap: f64,
    pub(super) raw_length: f64,
    neighbors: [u32; 4],
}

const NO_NEIGHBOR: u32 = u32::MAX;

impl SlotGrading {
    pub(super) fn neighbors(&self) -> impl Iterator<Item = u32> + '_ {
        self.neighbors
            .iter()
            .copied()
            .filter(|neighbor| *neighbor != NO_NEIGHBOR)
    }
    pub(super) fn neighbor_array(&self) -> [Option<u32>; 4] {
        self.neighbors
            .map(|neighbor| (neighbor != NO_NEIGHBOR).then_some(neighbor))
    }
}

fn slot_tag(key: &CellKey) -> u64 {
    let tag = key.iter().fold(0x9e37_79b9_7f4a_7c15_u64, |tag, digest| {
        let mut bytes = [0; 8];
        bytes.copy_from_slice(&digest.0[..8]);
        tag.rotate_left(17) ^ u64::from_le_bytes(bytes)
    });
    tag.max(1)
}

fn record(key: &CellKey, dependency: &grading::Dependency) -> SlotGrading {
    SlotGrading {
        tag: slot_tag(key),
        cap: dependency.cap,
        raw_length: dependency.raw_length,
        neighbors: dependency
            .neighbors
            .map(|neighbor| neighbor.unwrap_or(NO_NEIGHBOR)),
    }
}

impl WorkingVolumeQuality {
    /// The live record at `slot`, when the index holds one.
    pub(super) fn slot_grading(&self, slot: u32) -> Option<&SlotGrading> {
        self.grading_slots
            .get(slot as usize)
            .filter(|record| record.tag != 0)
    }

    pub(super) fn index_grading(&mut self, key: &CellKey, entry: &Entry) {
        let Some(dependency) = entry.grading.as_ref() else {
            return;
        };
        let slot = dependency.slot as usize;
        if self.grading_slots.len() <= slot {
            self.grading_slots.resize(slot + 1, SlotGrading::default());
        }
        self.grading_slots[slot] = record(key, dependency);
    }

    pub(super) fn unindex_grading(&mut self, key: &CellKey, entry: &Entry) {
        let Some(dependency) = entry.grading.as_ref() else {
            return;
        };
        if let Some(record) = self.grading_slots.get_mut(dependency.slot as usize) {
            if record.tag == slot_tag(key) {
                *record = SlotGrading::default();
            }
        }
    }

    /// Rebuild after grading is written in place during scoped preparation.
    pub(super) fn reindex_grading(&mut self) {
        let mut slots = std::mem::take(&mut self.grading_slots);
        slots.clear();
        for (key, entry) in &self.cells {
            let Some(dependency) = entry.grading.as_ref() else {
                continue;
            };
            let slot = dependency.slot as usize;
            if slots.len() <= slot {
                slots.resize(slot + 1, SlotGrading::default());
            }
            slots[slot] = record(key, dependency);
        }
        self.grading_slots = slots;
    }

    pub(super) fn grading_slot_bytes(&self) -> u64 {
        runmat_meshing_core::resident_bytes::vec_bytes::<SlotGrading>(self.grading_slots.capacity())
    }
}
