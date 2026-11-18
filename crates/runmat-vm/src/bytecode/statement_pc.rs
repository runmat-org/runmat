//! Exact MIR statement boundaries in one function-local bytecode stream.
//!
//! The compiler's resume points are authoritative: position `n` precedes
//! statement `n`, and position `n + 1` follows it. Terminators are emitted
//! after the block-end point and therefore cannot enter a statement range.

use std::collections::BTreeMap;

use runmat_types::ProgramPointId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StatementPcRange {
    pub statement: ProgramPointId,
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatementPcProjectionError {
    MissingBlockEntry(ProgramPointId),
    MissingStatementBoundary(ProgramPointId),
    PcOutsideInstructions(ProgramPointId),
    NonMonotonicPc(ProgramPointId),
    MixedFunctions(ProgramPointId),
}

impl std::fmt::Display for StatementPcProjectionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "invalid MIR statement PC authority: {self:?}")
    }
}
impl std::error::Error for StatementPcProjectionError {}

/// Validated immutable statement authority without an ordinary Vec allocation.
#[derive(Clone, Copy)]
pub struct StatementPcProjection<'a> {
    points: &'a BTreeMap<ProgramPointId, usize>,
    instruction_count: usize,
}
impl<'a> StatementPcProjection<'a> {
    pub fn new(
        points: &'a BTreeMap<ProgramPointId, usize>,
        instruction_count: usize,
    ) -> Result<Self, StatementPcProjectionError> {
        let projection = Self {
            points,
            instruction_count,
        };
        for range in projection.checked_iter() {
            range?;
        }
        Ok(projection)
    }
    fn checked_iter(self) -> CheckedRanges<'a> {
        CheckedRanges {
            points: self.points.iter(),
            instruction_count: self.instruction_count,
            previous: None,
            selected_function: None,
            failed: false,
        }
    }
    pub fn iter(self) -> StatementPcRanges<'a> {
        StatementPcRanges {
            inner: self.checked_iter(),
        }
    }
}

pub struct StatementPcRanges<'a> {
    inner: CheckedRanges<'a>,
}
impl Iterator for StatementPcRanges<'_> {
    type Item = StatementPcRange;
    fn next(&mut self) -> Option<Self::Item> {
        self.inner
            .next()
            .map(|range| range.expect("validated immutable statement projection"))
    }
}
struct CheckedRanges<'a> {
    points: std::collections::btree_map::Iter<'a, ProgramPointId, usize>,
    instruction_count: usize,
    previous: Option<(ProgramPointId, usize)>,
    selected_function: Option<runmat_types::ProgramFunctionId>,
    failed: bool,
}
impl Iterator for CheckedRanges<'_> {
    type Item = Result<StatementPcRange, StatementPcProjectionError>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        for (&point, &pc) in self.points.by_ref() {
            let error = if self
                .selected_function
                .is_some_and(|function| function != point.function)
            {
                Some(StatementPcProjectionError::MixedFunctions(point))
            } else if pc > self.instruction_count {
                Some(StatementPcProjectionError::PcOutsideInstructions(point))
            } else {
                match self.previous {
                    Some((start, _))
                        if start.block == point.block
                            && start.position.checked_add(1) != Some(point.position) =>
                    {
                        Some(StatementPcProjectionError::MissingStatementBoundary(point))
                    }
                    Some((_, start_pc)) if start_pc > pc => {
                        Some(StatementPcProjectionError::NonMonotonicPc(point))
                    }
                    previous
                        if previous.is_none_or(|(start, _)| start.block != point.block)
                            && point.position != 0 =>
                    {
                        Some(StatementPcProjectionError::MissingBlockEntry(point))
                    }
                    _ => None,
                }
            };
            if let Some(error) = error {
                self.failed = true;
                return Some(Err(error));
            }
            self.selected_function = Some(point.function);
            let previous = self.previous.replace((point, pc));
            if let Some((start, start_pc)) =
                previous.filter(|(start, _)| start.block == point.block)
            {
                return Some(Ok(StatementPcRange {
                    statement: start,
                    start: start_pc,
                    end: pc,
                }));
            }
        }
        None
    }
}

pub(super) fn project_statement_pcs(
    resume_points: &BTreeMap<ProgramPointId, usize>,
    instruction_count: usize,
) -> Result<Vec<StatementPcRange>, StatementPcProjectionError> {
    let projection = StatementPcProjection::new(resume_points, instruction_count)?;
    let mut ranges = Vec::with_capacity(resume_points.len());
    ranges.extend(projection.iter());
    Ok(ranges)
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_types::ProgramFunctionId;

    fn point(function: u32, block: u32, position: u32) -> ProgramPointId {
        ProgramPointId {
            function: ProgramFunctionId(function),
            block,
            position,
        }
    }

    #[test]
    fn preserves_empty_statements_and_excludes_block_terminators() {
        let points = BTreeMap::from([
            (point(2, 0, 0), 3),
            (point(2, 0, 1), 3),
            (point(2, 0, 2), 7),
            (point(2, 1, 0), 9),
            (point(2, 1, 1), 11),
        ]);
        assert_eq!(
            project_statement_pcs(&points, 12).unwrap(),
            vec![
                StatementPcRange {
                    statement: point(2, 0, 0),
                    start: 3,
                    end: 3,
                },
                StatementPcRange {
                    statement: point(2, 0, 1),
                    start: 3,
                    end: 7,
                },
                StatementPcRange {
                    statement: point(2, 1, 0),
                    start: 9,
                    end: 11,
                },
            ]
        );
        let ranges = project_statement_pcs(&points, 12).unwrap();
        assert_eq!(
            StatementPcProjection::new(&points, 12)
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            ranges
        );
        assert_eq!(ranges[0].start, ranges[0].end);
    }

    #[test]
    fn rejects_incomplete_or_foreign_resume_authority() {
        for (points, expected) in [
            (
                BTreeMap::from([(point(2, 0, 1), 0)]),
                StatementPcProjectionError::MissingBlockEntry(point(2, 0, 1)),
            ),
            (
                BTreeMap::from([(point(2, 0, 0), 0), (point(2, 0, 2), 1)]),
                StatementPcProjectionError::MissingStatementBoundary(point(2, 0, 2)),
            ),
            (
                BTreeMap::from([(point(2, 0, 0), 2), (point(2, 0, 1), 1)]),
                StatementPcProjectionError::NonMonotonicPc(point(2, 0, 1)),
            ),
            (
                BTreeMap::from([(point(2, 0, 0), 0), (point(3, 0, 0), 1)]),
                StatementPcProjectionError::MixedFunctions(point(3, 0, 0)),
            ),
            (
                BTreeMap::from([(point(2, 0, 0), 2), (point(2, 1, 0), 1)]),
                StatementPcProjectionError::NonMonotonicPc(point(2, 1, 0)),
            ),
            (
                BTreeMap::from([(point(2, 0, 0), 4)]),
                StatementPcProjectionError::PcOutsideInstructions(point(2, 0, 0)),
            ),
        ] {
            assert_eq!(project_statement_pcs(&points, 3), Err(expected));
            assert_eq!(StatementPcProjection::new(&points, 3).err(), Some(expected));
        }
    }
}
