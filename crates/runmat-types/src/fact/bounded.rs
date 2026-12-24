//! A limit on how much one fact says about the containers inside a container.
//!
//! A container's fact holds its elements' facts more than once, so one put in itself again and
//! again (`c = {c, c};`) grows its fact severalfold each time, in memory and in time. A host that
//! compiles text nobody has looked at asks for the limit. A fact beyond it becomes unknown, which
//! is always a correct answer.

use super::{ValueFact, ValueKindFact};
use crate::DynamicReason;
use std::cell::Cell;

/// The most facts one element or field keeps about its own contents.
const NESTED_FACTS: usize = 1024;

thread_local! {
    static LIMITED: Cell<usize> = const { Cell::new(0) };
}

/// Limits the facts this thread makes until it is dropped.
#[must_use]
pub struct LimitedFacts(());

pub fn limit_facts() -> LimitedFacts {
    LIMITED.set(LIMITED.get() + 1);
    LimitedFacts(())
}

impl Drop for LimitedFacts {
    fn drop(&mut self) {
        LIMITED.set(LIMITED.get().saturating_sub(1));
    }
}

impl ValueFact {
    /// This fact, within the limit when one is asked for ([`limit_facts`]).
    pub fn within_limit(mut self) -> Self {
        if LIMITED.get() == 0 {
            return self;
        }
        self.contents_mut(&mut |fact| {
            if !fact.fits(&mut NESTED_FACTS.clone()) {
                *fact = ValueFact::unknown(DynamicReason::RuntimeValue);
            }
        });
        self
    }

    fn contents_mut(&mut self, visit: &mut impl FnMut(&mut ValueFact)) {
        match &mut self.kind {
            ValueKindFact::Cell(cell) => {
                visit(&mut cell.element);
                cell.elements.iter_mut().for_each(visit);
            }
            ValueKindFact::Struct(value) => {
                value.fields.values_mut().for_each(&mut *visit);
                value
                    .elements
                    .iter_mut()
                    .flat_map(|fields| fields.values_mut())
                    .for_each(visit);
            }
            _ => {}
        }
    }

    /// Whether this fact and those inside it number at most `left`.
    fn fits(&self, left: &mut usize) -> bool {
        let Some(rest) = left.checked_sub(1) else {
            return false;
        };
        *left = rest;
        match &self.kind {
            ValueKindFact::Cell(cell) => {
                cell.element.fits(left) && cell.elements.iter().all(|fact| fact.fits(left))
            }
            ValueKindFact::Struct(value) => {
                value.fields.values().all(|fact| fact.fits(left))
                    && value
                        .elements
                        .iter()
                        .flat_map(|fields| fields.values())
                        .all(|fact| fact.fits(left))
            }
            _ => true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nested(levels: usize) -> ValueFact {
        let one = ValueFact::scalar(ValueKindFact::Logical);
        (0..levels).fold(one, |fact, _| {
            crate::infer_cell_aggregate(&[vec![fact.clone(), fact]])
                .fact
                .within_limit()
        })
    }

    #[test]
    fn a_fact_changes_only_when_a_limit_is_asked_for() {
        let free = nested(8);
        let limit = limit_facts();
        assert_eq!(nested(4), {
            drop(limit);
            nested(4)
        });
        let _limit = limit_facts();
        assert_ne!(nested(8), free);
        assert!(nested(200).fits(&mut 10_000));
    }
}
