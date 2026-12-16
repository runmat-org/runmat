use std::cell::RefCell;

#[derive(Clone, Debug)]
pub struct RuntimeWarning {
    pub identifier: String,
    pub message: String,
}

thread_local! {
    static WARNINGS: RefCell<Vec<RuntimeWarning>> = const { RefCell::new(Vec::new()) };
}

pub fn push(identifier: &str, message: &str) {
    if let Some(context) = crate::context::legacy::active() {
        context.state().warnings.borrow_mut().push(RuntimeWarning {
            identifier: identifier.to_string(),
            message: message.to_string(),
        });
        return;
    }
    WARNINGS.with(|warnings| {
        warnings.borrow_mut().push(RuntimeWarning {
            identifier: identifier.to_string(),
            message: message.to_string(),
        })
    });
}

/// Inspect warnings emitted since a callback started without draining the host log.
pub(crate) fn position() -> usize {
    if let Some(context) = crate::context::legacy::active() {
        return context.state().warnings.borrow().len();
    }
    WARNINGS.with(|warnings| warnings.borrow().len())
}

pub(crate) fn observed_since(start: usize, identifier: &str) -> bool {
    let matches =
        |log: &[RuntimeWarning]| log.iter().skip(start).any(|w| w.identifier == identifier);
    if let Some(context) = crate::context::legacy::active() {
        return matches(&context.state().warnings.borrow());
    }
    WARNINGS.with(|warnings| matches(&warnings.borrow()))
}

pub fn take_all() -> Vec<RuntimeWarning> {
    if let Some(context) = crate::context::legacy::active() {
        return context.state().warnings.borrow_mut().drain(..).collect();
    }
    WARNINGS.with(|warnings| warnings.borrow_mut().drain(..).collect())
}

pub fn extend(warnings: impl IntoIterator<Item = RuntimeWarning>) {
    if let Some(context) = crate::context::legacy::active() {
        context.state().warnings.borrow_mut().extend(warnings);
        return;
    }
    WARNINGS.with(|slot| slot.borrow_mut().extend(warnings));
}

pub fn reset() {
    if let Some(context) = crate::context::legacy::active() {
        context.state().warnings.borrow_mut().clear();
        return;
    }
    WARNINGS.with(|warnings| warnings.borrow_mut().clear());
}
