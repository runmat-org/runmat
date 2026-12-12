//! Reuse of per-triangle acceptance samples across refinement iterations of one face domain.
use std::collections::HashMap;
use std::sync::Mutex;

use runmat_geometry_core::GeometryEvaluationControl;

use crate::{ExactFaceGeometryVertex, ExactFaceTriangleGeometry};

/// Acceptance results of triangles that one refinement already sampled, keyed by the exact bits
/// of every input the triangle's sampling reads.
///
/// Refinement samples the whole face each time it runs out of other candidates, but an insertion
/// changes only the triangles of its cavity. A triangle whose corners, corner evaluations and
/// normals are bit-identical to an earlier one samples the same exact-surface points and
/// observes the same values in the same order, so its stored result equals a fresh sampling. The
/// memo serves one face domain under one parameterization, sizing field and set of quality
/// targets and acceptance options; refinement creates one per domain and drops it on return.
///
/// Refinement uses it only to choose candidates and to decide whether the face is finished.
/// The acceptance that publishes a face and the join's independent resampling never read it.
///
/// The table is charged to the control it was created with before it grows, and released when
/// the memo is dropped. When the control refuses a charge, the memo keeps what it holds and
/// samples every later miss without storing it.
pub(crate) struct TriangleAcceptanceMemo<'a> {
    control: &'a dyn GeometryEvaluationControl,
    state: Mutex<MemoState>,
}

/// Every input of one triangle's sampling: chart coordinates and realized points of the
/// corners, the corners' exact-surface points and unit normals, and the triangle's unit normal.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct TriangleKey([u64; 36]);

impl TriangleKey {
    pub(super) fn new(
        triangle: &ExactFaceTriangleGeometry,
        corners: [&ExactFaceGeometryVertex; 3],
    ) -> Self {
        let mut bits = [0u64; 36];
        let mut slots = bits.iter_mut();
        let mut push = |values: &[f64]| {
            for value in values {
                *slots.next().expect("triangle key has a slot per input") = value.to_bits();
            }
        };
        for corner in corners {
            push(&corner.evaluation.uv);
            push(&corner.point_m);
            push(&corner.evaluation.point_m);
            push(&corner.unit_normal);
        }
        push(&triangle.unit_normal);
        Self(bits)
    }
}

/// One triangle's sampling result: its sample count and the first sample at each maximum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct TriangleSamples {
    pub(super) sample_count: u64,
    pub(super) chordal_m: f64,
    pub(super) chordal_uv: [f64; 2],
    pub(super) normal_rad: f64,
    pub(super) normal_uv: [f64; 2],
}

#[derive(Default)]
struct MemoState {
    triangles: HashMap<TriangleKey, TriangleSamples>,
    charged_bytes: u64,
    refused: bool,
}

/// Bytes one table slot holds: the key, the value and the table's control byte.
const SLOT_BYTES: u64 = (std::mem::size_of::<(TriangleKey, TriangleSamples)>() + 1) as u64;
/// Slots the table first grows to, so small faces charge the ledger once.
const FIRST_SLOTS: usize = 256;

impl<'a> TriangleAcceptanceMemo<'a> {
    pub(crate) fn new(control: &'a dyn GeometryEvaluationControl) -> Self {
        Self {
            control,
            state: Mutex::new(MemoState::default()),
        }
    }

    pub(super) fn get(&self, key: &TriangleKey) -> Option<TriangleSamples> {
        self.state
            .lock()
            .expect("triangle acceptance memo poisoned")
            .triangles
            .get(key)
            .copied()
    }

    /// Stores `samples` when the ledger admits the storage.
    pub(super) fn insert(&self, key: TriangleKey, samples: TriangleSamples) {
        let mut state = self
            .state
            .lock()
            .expect("triangle acceptance memo poisoned");
        if self.admit_one_more(&mut state) {
            state.triangles.insert(key, samples);
        }
    }

    fn admit_one_more(&self, state: &mut MemoState) -> bool {
        if state.triangles.len() < state.triangles.capacity() {
            return true;
        }
        if state.refused {
            return false;
        }
        let target = (state.triangles.capacity() * 2).max(FIRST_SLOTS);
        if !self.charge(state, slot_bytes(target)) {
            return false;
        }
        state.triangles.reserve(target - state.triangles.len());
        // The table rounds its capacity up; charge whatever it allocated beyond the target.
        if !self.charge(state, slot_bytes(state.triangles.capacity())) {
            release_all(self.control, state);
            return false;
        }
        true
    }

    fn charge(&self, state: &mut MemoState, bytes: u64) -> bool {
        let Some(additional) = bytes.checked_sub(state.charged_bytes) else {
            return true;
        };
        if additional == 0 {
            return true;
        }
        if self.control.consume_allocation_bytes(additional).is_err() {
            state.refused = true;
            return false;
        }
        state.charged_bytes = bytes;
        true
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.state
            .lock()
            .expect("triangle acceptance memo poisoned")
            .triangles
            .len()
    }
}

fn release_all(control: &dyn GeometryEvaluationControl, state: &mut MemoState) {
    state.triangles = HashMap::new();
    let charged = std::mem::take(&mut state.charged_bytes);
    if charged > 0 {
        control.release_allocation_bytes(charged);
    }
}

fn slot_bytes(slots: usize) -> u64 {
    (slots as u64).saturating_mul(SLOT_BYTES)
}

impl Drop for TriangleAcceptanceMemo<'_> {
    fn drop(&mut self) {
        let control = self.control;
        let state = self
            .state
            .get_mut()
            .expect("triangle acceptance memo poisoned");
        release_all(control, state);
    }
}
