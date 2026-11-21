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
        use RowFilterComparison::*;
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
        use RowFilterComparison::*;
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

/// Validate once and share the predicate plan without borrowing a data source.
#[derive(Clone)]
pub struct RowFilterProgram {
    instructions: Arc<[RowFilterInstruction]>,
    capacity: usize,
}

impl RowFilterProgram {
    pub fn new(instructions: Arc<[RowFilterInstruction]>) -> Option<Self> {
        let mut depth = 0usize;
        let mut capacity = 0;
        for instruction in instructions.iter() {
            match instruction {
                RowFilterInstruction::Compare { .. } => depth = depth.checked_add(1)?,
                RowFilterInstruction::And | RowFilterInstruction::Or if depth > 1 => depth -= 1,
                RowFilterInstruction::Not if depth > 0 => {}
                _ => return None,
            }
            capacity = capacity.max(depth);
        }
        (depth == 1).then_some(Self {
            instructions,
            capacity,
        })
    }

    pub fn instructions(&self) -> &[RowFilterInstruction] {
        &self.instructions
    }

    pub fn start(&self) -> RowFilterEvaluation<'_> {
        RowFilterEvaluation {
            program: self,
            next: 0,
            values: Vec::with_capacity(self.capacity),
        }
    }
}

pub struct RowFilterEvaluation<'a> {
    program: &'a RowFilterProgram,
    next: usize,
    values: Vec<Option<bool>>,
}

impl RowFilterEvaluation<'_> {
    /// The outer option distinguishes null from a non-null unordered
    /// comparison (for example a floating NaN).
    pub fn step<E>(
        &mut self,
        compare: impl FnOnce(&RowFilterScalar) -> Result<Option<Option<std::cmp::Ordering>>, E>,
    ) -> Result<Option<bool>, E> {
        use RowFilterInstruction::*;
        let instruction = &self.program.instructions[self.next];
        let result = match instruction {
            Compare {
                operator, scalar, ..
            } => compare(scalar)?.map(|ord| operator.matches(ord)),
            Not => self
                .values
                .pop()
                .expect("validated operand")
                .map(|flag| !flag),
            And | Or => {
                let right = self.values.pop().expect("validated right operand");
                let left = self.values.pop().expect("validated left operand");
                match (instruction, left, right) {
                    (And, Some(false), _) | (And, _, Some(false)) => Some(false),
                    (Or, Some(true), _) | (Or, _, Some(true)) => Some(true),
                    (_, Some(left), Some(_)) => Some(left),
                    _ => None,
                }
            }
        };
        self.next += 1;
        if self.next == self.program.instructions.len() {
            self.next = 0;
            debug_assert!(self.values.is_empty());
            Ok(Some(result == Some(true)))
        } else {
            self.values.push(result);
            Ok(None)
        }
    }
}
