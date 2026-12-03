use super::*;
use runmat_value::{ExactHostAllocationReservation, ExactHostNumericAllocationError, Value};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

#[derive(Debug)]
struct TestPermit {
    live: Arc<AtomicUsize>,
}

#[derive(Debug)]
struct TestClaim {
    bytes: usize,
    live: Arc<AtomicUsize>,
}

impl Drop for TestClaim {
    fn drop(&mut self) {
        self.live.fetch_sub(self.bytes, Ordering::SeqCst);
    }
}

impl ExactHostAllocationReservation for TestClaim {}

impl ExactHostAllocationPermit for TestPermit {
    fn reserve_exact(
        &self,
        bytes: usize,
    ) -> Result<Arc<dyn ExactHostAllocationReservation>, ExactHostNumericAllocationError> {
        self.live.fetch_add(bytes, Ordering::SeqCst);
        Ok(Arc::new(TestClaim {
            bytes,
            live: Arc::clone(&self.live),
        }))
    }
}

struct Handles(Vec<GcHandle>);
impl Trace for Handles {
    fn trace(&self, tracer: &mut dyn Tracer) {
        for handle in &self.0 {
            tracer.mark(*handle);
        }
    }
}

struct ChangingTrace {
    handle: GcHandle,
    calls: Cell<usize>,
}
impl Trace for ChangingTrace {
    fn trace(&self, tracer: &mut dyn Tracer) {
        let call = self.calls.get();
        self.calls.set(call + 1);
        tracer.mark(self.handle);
        if call != 0 {
            tracer.mark(self.handle);
        }
    }
}

#[test]
fn prepared_lease_is_atomic_deduplicated_and_shared() {
    #[cfg(not(target_arch = "wasm32"))]
    if crate::test_support::run_isolated_gc_test(concat!(
        module_path!(),
        "::prepared_lease_is_atomic_deduplicated_and_shared"
    )) {
        return;
    }
    crate::gc_test_context(|| {
        let source_root = crate::gc_allocate_rooted(Value::Num(7.0)).expect("source root");
        let handle = source_root.handle();
        // Four visits to the same handle force a registry growth quote before
        // deduplication. The final lease still registers the handle only once.
        let source = Handles(vec![handle; 4]);
        let plan = PreparedRootPlan::for_traced(&source).expect("root plan");
        assert!(plan.quote().retained_claims >= 1);
        let live = Arc::new(AtomicUsize::new(0));
        let permit = TestPermit {
            live: Arc::clone(&live),
        };
        let lease = plan.prepare(&source, &permit).expect("prepared roots");
        assert_eq!(lease.handles(), &[handle]);
        assert_eq!(crate::GC.root_ptrs.lock().get(&handle), Some(&2));
        let alias = lease.clone();
        drop(lease);
        assert_eq!(crate::GC.root_ptrs.lock().get(&handle), Some(&2));
        drop(alias);
        assert_eq!(crate::GC.root_ptrs.lock().get(&handle), Some(&1));
        // The remaining explicit root still needs the admitted generation.
        assert!(live.load(Ordering::SeqCst) > 0);
        let other = crate::gc_allocate_rooted(Value::Num(9.)).expect("distinct active root");
        drop(source_root);
        assert!(!crate::GC.root_ptrs.lock().contains_key(&handle));
        // A distinct active entry retains the same physical map allocation.
        assert_eq!(crate::GC.root_ptrs.lock().get(&other.handle()), Some(&1));
        assert!(live.load(Ordering::SeqCst) > 0);
        drop(other);
        assert_eq!(crate::GC.root_ptrs.lock().capacity(), 0);
        assert_eq!(live.load(Ordering::SeqCst), 0);

        // Reacquisition uses the ordinary generation planner, and releasing
        // the final entry invalidates plans prepared against that generation.
        for _ in 0..3 {
            let root = crate::gc_allocate_rooted(Value::Num(8.)).expect("new explicit root");
            let source = Handles(vec![root.handle(); 4]);
            let plan = PreparedRootPlan::for_traced(&source).expect("reacquired root plan");
            let lease = plan
                .prepare(&source, &permit)
                .expect("reacquired root lease");
            drop(root);
            assert!(live.load(Ordering::SeqCst) > 0);
            let stale = PreparedRootPlan::for_traced(&source).expect("plan before final release");
            drop(lease);
            assert_eq!(crate::GC.root_ptrs.lock().capacity(), 0);
            assert_eq!(live.load(Ordering::SeqCst), 0);
            assert!(matches!(
                stale.prepare(&source, &permit),
                Err(RootAdmissionError::StalePlan)
            ));
            assert_eq!(live.load(Ordering::SeqCst), 0);
        }
    });
}

#[test]
fn changed_second_trace_fails_before_registry_publication() {
    crate::gc_test_context(|| {
        let source_root = crate::gc_allocate_rooted(Value::Num(11.0)).expect("source root");
        let handle = source_root.handle();
        let source = ChangingTrace {
            handle,
            calls: Cell::new(0),
        };
        let plan = PreparedRootPlan::for_traced(&source).expect("root plan");
        let live = Arc::new(AtomicUsize::new(0));
        let permit = TestPermit {
            live: Arc::clone(&live),
        };
        assert_eq!(
            plan.prepare(&source, &permit).unwrap_err(),
            RootAdmissionError::TraceChanged
        );
        assert_eq!(crate::GC.root_ptrs.lock().get(&handle), Some(&1));
        assert_eq!(live.load(Ordering::SeqCst), 0);
        let changed = ChangingTrace {
            handle,
            calls: Cell::new(0),
        };
        assert_eq!(
            PreparedRootLease::for_traced_unbounded(&changed).unwrap_err(),
            RootAdmissionError::TraceChanged
        );
        assert_eq!(crate::GC.root_ptrs.lock().get(&handle), Some(&1));
    });
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn unbounded_publication_accepts_intervening_root_activity_without_retracing() {
    if crate::test_support::run_isolated_gc_test(concat!(
        module_path!(),
        "::unbounded_publication_accepts_intervening_root_activity_without_retracing"
    )) {
        return;
    }
    crate::gc_test_context(|| {
        struct PausedTrace<'a> {
            handle: GcHandle,
            calls: Cell<usize>,
            barrier: &'a std::sync::Barrier,
        }
        impl Trace for PausedTrace<'_> {
            fn trace(&self, tracer: &mut dyn Tracer) {
                let call = self.calls.get();
                self.calls.set(call + 1);
                if call == 1 {
                    self.barrier.wait();
                    self.barrier.wait();
                }
                tracer.mark(self.handle);
                tracer.mark(self.handle);
            }
        }
        let root = crate::gc_allocate_rooted(Value::Num(31.)).unwrap();
        let handle = root.handle();
        let barrier = std::sync::Barrier::new(2);
        let source = PausedTrace {
            handle,
            calls: Cell::new(0),
            barrier: &barrier,
        };
        let lease = std::thread::scope(|scope| {
            let intervening = scope.spawn(|| {
                barrier.wait();
                // Allocate and retire an unrelated root on its owning
                // thread. Runtime GC handles are intentionally not Send.
                let result = crate::gc_allocate_rooted(Value::Num(32.0))
                    .map(drop)
                    .map_err(|error| error.to_string());
                barrier.wait();
                result
            });
            let lease = PreparedRootLease::for_traced_unbounded(&source).unwrap();
            intervening.join().unwrap().unwrap();
            lease
        });
        assert_eq!(source.calls.get(), 2);
        assert_eq!(lease.handles(), &[handle]);
        assert_eq!(crate::GC.root_ptrs.lock().get(&handle), Some(&2));
        drop(lease);
        assert_eq!(crate::GC.root_ptrs.lock().get(&handle), Some(&1));
    });
}

#[test]
fn unbounded_publication_grows_registry_for_the_protected_provisional_handle() {
    #[cfg(not(target_arch = "wasm32"))]
    if crate::test_support::run_isolated_gc_test(concat!(
        module_path!(),
        "::unbounded_publication_grows_registry_for_the_protected_provisional_handle"
    )) {
        return;
    }
    crate::gc_test_context(|| {
        assert_eq!(crate::GC.root_ptrs.lock().capacity(), 0);
        let root = crate::gc_allocate_prepared_rooted(Value::Num(37.), |handle| {
            PreparedRootLease::for_traced_unbounded(&Handles(vec![handle]))
        })
        .unwrap();
        let handle = root.handle();
        assert_eq!(crate::GC.root_ptrs.lock().get(&handle), Some(&1));
        assert_eq!(crate::gc_clone_value(&handle).unwrap(), Value::Num(37.));
        drop(root);
        assert_eq!(crate::GC.root_ptrs.lock().capacity(), 0);
        crate::gc_collect_major().unwrap();
        assert_eq!(
            PreparedRootLease::for_traced_unbounded(&Handles(vec![handle])).unwrap_err(),
            RootAdmissionError::InvalidHandle
        );
        assert_eq!(crate::GC.root_ptrs.lock().capacity(), 0);
    });
}

#[test]
fn source_failure_preserves_its_type_and_rolls_back_before_root_publication() {
    #[derive(Debug, PartialEq, Eq)]
    enum SourceFailure {
        ScratchDenied,
    }

    crate::gc_test_context(|| {
        let source_root = crate::gc_allocate_rooted(Value::Num(17.0)).expect("source root");
        let handle = source_root.handle();
        let failed_plan = PreparedRootPlan::try_for_traced(|tracer| {
            tracer.mark(handle);
            Err(SourceFailure::ScratchDenied)
        });
        assert_eq!(
            failed_plan.unwrap_err(),
            RootTraceFailure::Source(SourceFailure::ScratchDenied)
        );
        let source = Handles(vec![handle]);
        let plan = PreparedRootPlan::for_traced(&source).expect("root plan");
        let live = Arc::new(AtomicUsize::new(0));
        let permit = TestPermit {
            live: Arc::clone(&live),
        };
        let failed_lease = plan.try_prepare(
            |tracer| {
                tracer.mark(handle);
                Err(SourceFailure::ScratchDenied)
            },
            &permit,
        );
        assert_eq!(
            failed_lease.unwrap_err(),
            RootTraceFailure::Source(SourceFailure::ScratchDenied)
        );
        assert_eq!(crate::GC.root_ptrs.lock().get(&handle), Some(&1));
        assert_eq!(live.load(Ordering::SeqCst), 0);
        // The failed traversal did not change the registry generation either.
        let lease = plan
            .prepare(&source, &permit)
            .expect("same plan remains live");
        drop(lease);
        assert_eq!(crate::GC.root_ptrs.lock().get(&handle), Some(&1));
        assert_eq!(live.load(Ordering::SeqCst), 0);
    });
}

#[test]
fn intervening_root_mutation_publishes_while_the_planned_table_still_fits() {
    // Another thread's root add or release between plan and publish moves
    // the registry revision. The plan still publishes when the current table
    // holds every new handle without growth; a plan whose table was retired
    // (the final release takes the map) is stale, as the reacquisition test
    // above checks.
    crate::gc_test_context(|| {
        let source_root = crate::gc_allocate_rooted(Value::Num(13.0)).expect("source root");
        let handle = source_root.handle();
        let source = Handles(vec![handle]);
        let plan = PreparedRootPlan::for_traced(&source).expect("root plan");
        let empty = Handles(Vec::new());
        let empty_plan = PreparedRootPlan::for_traced(&empty).expect("empty root plan");
        crate::gc_add_root(handle).expect("intervening compatibility root");
        assert!(empty_plan
            .prepare_unbounded(&empty)
            .expect("empty plan has no registry dependency")
            .handles()
            .is_empty());
        let live = Arc::new(AtomicUsize::new(0));
        let permit = TestPermit {
            live: Arc::clone(&live),
        };
        let lease = plan
            .prepare(&source, &permit)
            .expect("the planned table still holds the handle");
        assert_eq!(crate::GC.root_ptrs.lock().get(&handle), Some(&3));
        drop(lease);
        assert_eq!(crate::GC.root_ptrs.lock().get(&handle), Some(&2));
        crate::gc_remove_root(handle).expect("remove intervening root");
        assert_eq!(live.load(Ordering::SeqCst), 0);
    });
}
