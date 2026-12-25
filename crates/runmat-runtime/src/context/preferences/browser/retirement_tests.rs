use super::*;
use runmat_execution::profiling::{CommandProfilingRoot, DeferredWorkCounts};
use std::cell::Cell;
use std::rc::Rc;
use wasm_bindgen_test::wasm_bindgen_test;

struct Subject(Rc<Cell<bool>>);

impl Drop for Subject {
    fn drop(&mut self) {
        self.0.set(true);
    }
}

#[wasm_bindgen_test]
fn observer_requires_a_real_terminal_event() {
    let missing = CommandProfilingRoot::new();
    let released = Rc::new(Cell::new(false));
    Observer::new(
        Subject(Rc::clone(&released)),
        missing.receipt().begin_deferred_work(),
    )
    .finish(false);
    assert!(released.get());
    assert_eq!(
        missing.seal().deferred_work,
        Some(DeferredWorkCounts {
            admitted: 1,
            missing: 1,
            ..DeferredWorkCounts::default()
        })
    );

    let completed = CommandProfilingRoot::new();
    let released = Rc::new(Cell::new(false));
    Observer::new(
        Subject(Rc::clone(&released)),
        completed.receipt().begin_deferred_work(),
    )
    .finish(true);
    assert!(released.get());
    assert_eq!(
        completed.seal().deferred_work,
        Some(DeferredWorkCounts {
            admitted: 1,
            completed: 1,
            ..DeferredWorkCounts::default()
        })
    );
}
