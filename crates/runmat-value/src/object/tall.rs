//! Typed, session-fenced deferred operations over retained host sources.

use std::sync::Weak;

use runmat_types::{standard, StaticClassIdentity};

use crate::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Operation {
    Identity,
    IsTabular,
}

#[derive(Clone, Debug)]
enum Source {
    InMemory(Value),
    WholeRowArrayDatastore(Value),
}

impl Source {
    fn retained_value(&self) -> &Value {
        match self {
            Self::InMemory(value) | Self::WholeRowArrayDatastore(value) => value,
        }
    }

    fn gathered_value(&self) -> Option<&Value> {
        match self {
            Self::InMemory(value) => Some(value),
            // Concatenating all same-class partitions along dimension one
            // yields the original source, regardless of ReadSize. This
            // immutable descriptor has no cursor or callbacks to replay.
            Self::WholeRowArrayDatastore(Value::Object(datastore)) => datastore.property("Data"),
            Self::WholeRowArrayDatastore(_) => None,
        }
    }
}

#[derive(Debug)]
pub struct DeferredTallPlan {
    session: Weak<()>,
    source: Source,
    source_class: StaticClassIdentity,
    operation: Operation,
}

impl DeferredTallPlan {
    pub fn in_memory(session: Weak<()>, source: Value, source_class: StaticClassIdentity) -> Self {
        Self {
            session,
            source: Source::InMemory(source),
            source_class,
            operation: Operation::Identity,
        }
    }

    /// The caller must first authenticate the built-in row-wise descriptor and
    /// its same-class source. The stored descriptor is its captured value
    /// generation, independent of subsequent property replacement.
    pub fn whole_row_array_datastore(
        session: Weak<()>,
        source: Value,
        source_class: StaticClassIdentity,
    ) -> Self {
        Self {
            session,
            source: Source::WholeRowArrayDatastore(source),
            source_class,
            operation: Operation::Identity,
        }
    }

    /// Internal planning operation. Public dispatch still needs a pinned
    /// reference result for the carrier and evaluation boundary.
    pub fn is_tabular_plan(&self) -> Self {
        Self {
            session: self.session.clone(),
            source: self.source.clone(),
            source_class: self.underlying_class(),
            operation: Operation::IsTabular,
        }
    }

    pub fn underlying_class(&self) -> StaticClassIdentity {
        match self.operation {
            Operation::Identity => self.source_class,
            Operation::IsTabular => standard::LOGICAL,
        }
    }

    pub fn evaluate_in(&self, session: &Weak<()>) -> Option<Value> {
        if self.session.strong_count() == 0 || !self.session.ptr_eq(session) {
            return None;
        }
        Some(match self.operation {
            Operation::Identity => self.source.gathered_value()?.clone(),
            Operation::IsTabular => Value::Bool(
                self.source_class == standard::TABLE || self.source_class == standard::TIMETABLE,
            ),
        })
    }

    pub(super) fn source(&self) -> &Value {
        self.source.retained_value()
    }
}

impl PartialEq for DeferredTallPlan {
    fn eq(&self, other: &Self) -> bool {
        // A plan is an execution owner. Comparing plans must not evaluate or
        // traverse their source arrays.
        std::ptr::eq(self, other)
    }
}
