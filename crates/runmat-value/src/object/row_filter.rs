//! Immutable language data for a tabular import predicate. Postfix order makes
//! evaluation iterative, including for long chains of composed predicates.
use crate::NumericScalar;
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq)]
pub enum RowFilter {
    Variables(Arc<[Arc<str>]>),
    Column(Arc<str>),
    Predicate(Arc<[RowFilterInstruction]>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum RowFilterInstruction {
    Compare {
        column: Arc<str>,
        operator: RowFilterComparison,
        scalar: RowFilterScalar,
    },
    And,
    Or,
    Not,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowFilterComparison {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl RowFilterComparison {
    pub fn reversed(self) -> Self {
        use Self::*;
        match self {
            Eq | Ne => self,
            Lt => Gt,
            Le => Ge,
            Gt => Lt,
            Ge => Le,
        }
    }

    pub fn matches(self, order: Option<std::cmp::Ordering>) -> bool {
        use std::cmp::Ordering::*;
        use Self::*;
        match self {
            Eq => order == Some(Equal),
            Ne => order != Some(Equal),
            Lt => order == Some(Less),
            Le => matches!(order, Some(Less | Equal)),
            Gt => order == Some(Greater),
            Ge => matches!(order, Some(Greater | Equal)),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum RowFilterScalar {
    Real(NumericScalar),
    Text(Arc<str>),
    Logical(bool),
    CivilDateTime(f64),
    ZonedDateTime(crate::zoned_datetime::PosixInstant),
    DurationDays(f64),
}
