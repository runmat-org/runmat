//! Reuse of entity-local sizing evaluations at points a face has already evaluated.
use std::collections::HashMap;
use std::sync::Mutex;

use runmat_geometry_core::{GeometryEvaluationControl, PersistentEntityId};
use runmat_meshing_size::metric::MetricTensor3;

/// Entity-local sizing metrics one face has evaluated, keyed by the exact bits of the
/// world-space point.
///
/// Each refinement iteration evaluates every vertex and acceptance sample of the face again,
/// and acceptance samples the finished mesh once more, but an iteration changes only the cavity
/// around the points it inserted. Every other point repeats an earlier evaluation. The resolved
/// sizing field is a pure function of the point, so a stored value equals a fresh evaluation bit
/// for bit, and meshes do not depend on whether a value came from the memo.
///
/// The memo's table is charged to the control it was created with, before the table grows, and
/// released when the memo is dropped. When the control refuses a charge, the memo keeps what it
/// holds and evaluates every later miss without storing it. A memo serves the first face that
/// uses it; points of any other face are evaluated directly.
pub(crate) struct LocalMetricMemo<'a> {
    control: &'a dyn GeometryEvaluationControl,
    state: Mutex<MemoState>,
}

#[derive(Default)]
struct MemoState {
    face: Option<PersistentEntityId>,
    metrics: HashMap<[u64; 3], MetricTensor3>,
    charged_bytes: u64,
    refused: bool,
}

/// Bytes one table slot holds: the key, the value and the table's control byte.
const SLOT_BYTES: u64 = (std::mem::size_of::<([u64; 3], MetricTensor3)>() + 1) as u64;
/// Slots the table first grows to, so small faces charge the ledger once.
const FIRST_SLOTS: usize = 256;

impl<'a> LocalMetricMemo<'a> {
    pub(crate) fn new(control: &'a dyn GeometryEvaluationControl) -> Self {
        Self {
            control,
            state: Mutex::new(MemoState::default()),
        }
    }

    /// The sizing metric of `face` at `point_m`: the stored value when this point was evaluated
    /// before, else `evaluate()`, stored when the ledger admits the storage. Failed evaluations
    /// are never stored.
    pub(crate) fn local_metric<E>(
        &self,
        face: &PersistentEntityId,
        point_m: [f64; 3],
        evaluate: impl FnOnce() -> Result<MetricTensor3, E>,
    ) -> Result<MetricTensor3, E> {
        let key = point_m.map(f64::to_bits);
        {
            let mut state = self.state.lock().expect("metric memo poisoned");
            match &state.face {
                Some(owner) if owner != face => return evaluate(),
                Some(_) => {
                    if let Some(metric) = state.metrics.get(&key) {
                        return Ok(*metric);
                    }
                }
                None => state.face = Some(face.clone()),
            }
        }
        let metric = evaluate()?;
        let mut state = self.state.lock().expect("metric memo poisoned");
        if self.admit_one_more(&mut state) {
            state.metrics.insert(key, metric);
        }
        Ok(metric)
    }

    /// Whether the table can hold one more entry, growing it (and charging the ledger for the
    /// growth first) when it is full.
    fn admit_one_more(&self, state: &mut MemoState) -> bool {
        if state.metrics.len() < state.metrics.capacity() {
            return true;
        }
        if state.refused {
            return false;
        }
        let target = (state.metrics.capacity() * 2).max(FIRST_SLOTS);
        let target_bytes = slot_bytes(target);
        if !self.charge(state, target_bytes) {
            return false;
        }
        state.metrics.reserve(target - state.metrics.len());
        // The table rounds its capacity up; charge whatever it allocated beyond the target.
        if !self.charge(state, slot_bytes(state.metrics.capacity())) {
            release_all(self.control, state);
            return false;
        }
        true
    }

    /// Raise this memo's charge to `bytes`. A refused charge stops the memo growing.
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
            .expect("metric memo poisoned")
            .metrics
            .len()
    }

    #[cfg(test)]
    pub(crate) fn charged_bytes(&self) -> u64 {
        self.state
            .lock()
            .expect("metric memo poisoned")
            .charged_bytes
    }
}

/// Drop the table and release its whole charge.
fn release_all(control: &dyn GeometryEvaluationControl, state: &mut MemoState) {
    state.metrics = HashMap::new();
    let charged = std::mem::take(&mut state.charged_bytes);
    if charged > 0 {
        control.release_allocation_bytes(charged);
    }
}

fn slot_bytes(slots: usize) -> u64 {
    (slots as u64).saturating_mul(SLOT_BYTES)
}

impl Drop for LocalMetricMemo<'_> {
    fn drop(&mut self) {
        let control = self.control;
        let state = self.state.get_mut().expect("metric memo poisoned");
        release_all(control, state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_geometry_core::{GeometryEvaluationError, GeometryEvaluationErrorKind};
    use std::sync::atomic::{AtomicU64, Ordering};

    struct Ledger {
        live: AtomicU64,
        maximum: u64,
    }

    impl GeometryEvaluationControl for Ledger {
        fn checkpoint(&self) -> Result<(), GeometryEvaluationError> {
            Ok(())
        }
        fn consume_iterations(&self, _count: u64) -> Result<(), GeometryEvaluationError> {
            Ok(())
        }
        fn consume_search_work(&self, _count: u64) -> Result<(), GeometryEvaluationError> {
            Ok(())
        }
        fn consume_allocation_bytes(&self, count: u64) -> Result<(), GeometryEvaluationError> {
            self.live
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |live| {
                    live.checked_add(count).filter(|next| *next <= self.maximum)
                })
                .map(|_| ())
                .map_err(|_| {
                    GeometryEvaluationError::new(
                        GeometryEvaluationErrorKind::AllocationBudgetExceeded,
                        "test ledger is full",
                    )
                })
        }
        fn release_allocation_bytes(&self, count: u64) {
            self.live.fetch_sub(count, Ordering::Relaxed);
        }
    }

    fn metric(scale: f64) -> MetricTensor3 {
        MetricTensor3 {
            xx: scale,
            yy: scale,
            zz: scale,
            xy: 0.0,
            xz: 0.0,
            yz: 0.0,
        }
    }

    fn face(name: &str) -> PersistentEntityId {
        PersistentEntityId::new(
            runmat_geometry_core::PersistentEntityKind::Face,
            name.into(),
            vec!["root".into()],
        )
    }

    #[test]
    fn a_repeated_point_reuses_its_evaluation_and_the_table_is_charged() {
        let ledger = Ledger {
            live: AtomicU64::new(0),
            maximum: u64::MAX,
        };
        let face = face("face-a");
        {
            let memo = LocalMetricMemo::new(&ledger);
            let mut evaluations = 0;
            for _ in 0..3 {
                let value = memo
                    .local_metric(&face, [1.0, 2.0, 3.0], || {
                        evaluations += 1;
                        Ok::<_, ()>(metric(4.0))
                    })
                    .unwrap();
                assert_eq!(value, metric(4.0));
            }
            assert_eq!(evaluations, 1);
            // A point differing in its last bit is a different point.
            memo.local_metric(
                &face,
                [1.0, 2.0, f64::from_bits(3.0f64.to_bits() + 1)],
                || {
                    evaluations += 1;
                    Ok::<_, ()>(metric(5.0))
                },
            )
            .unwrap();
            assert_eq!(evaluations, 2);
            assert_eq!(memo.len(), 2);
            assert!(memo.charged_bytes() >= slot_bytes(FIRST_SLOTS));
            assert_eq!(ledger.live.load(Ordering::Relaxed), memo.charged_bytes());
            // Another face is evaluated directly.
            memo.local_metric(&self::face("face-b"), [1.0, 2.0, 3.0], || {
                evaluations += 1;
                Ok::<_, ()>(metric(6.0))
            })
            .unwrap();
            assert_eq!(evaluations, 3);
            // Failures are never stored.
            assert!(memo
                .local_metric(&face, [9.0, 9.0, 9.0], || Err::<MetricTensor3, _>(()))
                .is_err());
            assert_eq!(memo.len(), 2);
        }
        assert_eq!(ledger.live.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn a_refused_charge_stops_storing_without_failing_evaluations() {
        let ledger = Ledger {
            live: AtomicU64::new(0),
            maximum: slot_bytes(FIRST_SLOTS) - 1,
        };
        let face = face("face-a");
        let memo = LocalMetricMemo::new(&ledger);
        let mut evaluations = 0;
        for _ in 0..2 {
            memo.local_metric(&face, [1.0, 2.0, 3.0], || {
                evaluations += 1;
                Ok::<_, ()>(metric(4.0))
            })
            .unwrap();
        }
        assert_eq!(evaluations, 2);
        assert_eq!(memo.len(), 0);
        assert_eq!(ledger.live.load(Ordering::Relaxed), 0);
    }
}
