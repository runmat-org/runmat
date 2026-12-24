//! An outer frame's name candidates, handed to that frame's own resolver.
//!
//! A frame installs two ports over the same candidates: the list, and a resolver that takes the
//! first of them. A lookup in an inner frame asks both. Without this the resolver would find the
//! candidates again, and so would the one below it, twice as often in every frame.

use runmat_runtime::user_functions::{SemanticNameCandidate, SemanticNameCandidates};
use std::cell::Cell;
use std::sync::Arc;

/// The candidates asked, the name asked for, and the function they put first.
type Answer = (*const (), *const str, Option<usize>);

thread_local! {
    static ANSWER: Cell<Option<Answer>> = const { Cell::new(None) };
}

fn identity(candidates: &Arc<SemanticNameCandidates>) -> *const () {
    Arc::as_ptr(candidates).cast()
}

/// Holds the answer for the resolver over `port`, until it is dropped.
#[must_use]
pub(super) struct Provided(Option<Answer>);

impl Drop for Provided {
    fn drop(&mut self) {
        ANSWER.set(self.0);
    }
}

pub(super) fn provide(
    port: Option<&Arc<SemanticNameCandidates>>,
    name: &str,
    found: Option<&[SemanticNameCandidate]>,
) -> Provided {
    let answer = port.zip(found).map(|(port, found)| {
        let first = found.first().map(|first| first.function);
        (identity(port), std::ptr::from_ref(name), first)
    });
    Provided(ANSWER.replace(answer))
}

/// The answer held for the resolver over `port`, if it was asked for this very name.
pub(super) fn provided(port: &Arc<SemanticNameCandidates>, name: &str) -> Option<Option<usize>> {
    let answer = ANSWER
        .get()
        .filter(|(held, asked, _)| *held == identity(port) && std::ptr::eq(*asked, name))
        .map(|(_, _, answer)| answer);
    #[cfg(test)]
    let answer = tests::observe(port, name, answer);
    answer
}

#[cfg(test)]
#[path = "resolver_answer_tests.rs"]
mod tests;
