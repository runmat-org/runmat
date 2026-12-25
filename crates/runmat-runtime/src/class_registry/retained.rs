//! Retained values owned by the existing class registry, for GC and residency.
use super::*;

/// Complete current-thread registry roots unless another thread or an active
/// borrow makes alias visibility unavailable. `None` never means no roots.
pub fn visit_static_property_retained_values(
    visitor: &mut dyn FnMut(&Value) -> Option<()>,
) -> Option<()> {
    if runmat_gc::gc_other_threads_hold_roots() {
        return None;
    }
    let mut result = Some(());
    visit_values(&mut |value| {
        if result.is_some() {
            result = visitor(value);
        }
    })?;
    result
}

pub(super) fn visit_values(visitor: &mut impl FnMut(&Value)) -> Option<()> {
    FALLBACK_STATE.with(|state| {
        let state = state.try_borrow().ok()?;
        visit_state(&state, visitor);
        Some(())
    })?;
    CONTEXT_STATES.with(|states| {
        let mut states = states.try_borrow_mut().ok()?;
        states.retain(|state| state.strong_count() > 0);
        for state in states.iter().filter_map(std::rc::Weak::upgrade) {
            let classes = state.classes.try_borrow().ok()?;
            visit_state(&classes, visitor);
        }
        Some(())
    })
}

fn visit_state(state: &RuntimeClassState, visitor: &mut impl FnMut(&Value)) {
    for value in state.static_values.values() {
        visitor(value);
    }
    for class in state.classes.values() {
        for value in class
            .properties
            .values()
            .filter_map(|property| property.default_value.as_ref())
        {
            visitor(value);
        }
    }
}

pub(super) fn note_default_roots<P>(class: &RuntimeClass<P>) {
    struct GcPresence(bool);
    impl Tracer for GcPresence {
        fn mark(&mut self, _: GcHandle) {
            self.0 = true;
        }
    }
    for value in class
        .properties
        .values()
        .filter_map(|property| property.default_value.as_ref())
    {
        let mut gc = GcPresence(false);
        value.trace(&mut gc);
        // A GC-owned default may acquire resident children later. Reuse the
        // registry's existing thread-presence guard for those identities too.
        if gc.0 || crate::dispatcher::value_contains_gpu(value) {
            ensure_gc_root_provider();
            mark_static_values_thread_active();
            break;
        }
    }
}

#[cfg(test)]
mod tests;
