//! The assembled matrix of one frequency. The first frequency builds its sparsity pattern
//! from triplets; later ones add their entries straight into that pattern, which saves the
//! sort and the triplets, several times the memory of the matrix.
use super::{c64, FullWaveError};
use crate::solve::sparse_direct::{complex_operator, ComplexEntry};
use runmat_sparse_solvers::CsrRef;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub(super) struct Pattern {
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
}

impl Pattern {
    fn rows(&self) -> usize {
        self.row_ptr.len() - 1
    }
}

pub(super) struct Operator {
    pub pattern: Arc<Pattern>,
    values: Vec<c64>,
}

impl Operator {
    pub fn view(&self) -> CsrRef<'_, c64> {
        let Pattern { row_ptr, col_idx } = &*self.pattern;
        CsrRef::new_unchecked(
            self.pattern.rows(),
            self.pattern.rows(),
            row_ptr,
            col_idx,
            &self.values,
        )
    }

    pub fn value_bytes(&self) -> u64 {
        std::mem::size_of_val(&self.values[..]) as u64
    }
}

/// Collects matrix entries. Entries of one position are summed in the order they are added,
/// whatever the thread count, and in both forms alike.
pub(super) enum Accumulator {
    Triplets(Vec<ComplexEntry>),
    Kept {
        pattern: Arc<Pattern>,
        values: Vec<c64>,
        /// An entry had no place in the pattern.
        outside: AtomicBool,
    },
}

impl Accumulator {
    pub fn new(pattern: Option<&Arc<Pattern>>) -> Self {
        match pattern {
            None => Self::Triplets(Vec::new()),
            Some(pattern) => Self::Kept {
                pattern: pattern.clone(),
                values: vec![c64::new(0.0, 0.0); pattern.col_idx.len()],
                outside: AtomicBool::new(false),
            },
        }
    }

    /// Number of row blocks the caller should sort entries into, and the block of each row.
    pub fn blocks(&self) -> RowBlocks {
        match self {
            Self::Triplets(_) => RowBlocks {
                count: 1,
                rows: usize::MAX,
            },
            Self::Kept { pattern, .. } => {
                let threads = runmat_cpu_execution::current_threads();
                let count = if threads == 1 { 1 } else { 4 * threads };
                RowBlocks {
                    count,
                    rows: pattern.rows().div_ceil(count).max(1),
                }
            }
        }
    }

    /// Adds batches of entries sorted into `blocks`, in batch order.
    pub fn add(&mut self, blocks: RowBlocks, batches: Vec<Vec<Vec<ComplexEntry>>>) {
        match self {
            Self::Triplets(entries) => {
                let incoming = batches.iter().flatten().map(Vec::len).sum();
                entries.reserve(incoming);
                entries.extend(batches.into_iter().flatten().flatten());
            }
            Self::Kept {
                pattern,
                values,
                outside,
            } => {
                let mut rest = &mut values[..];
                let mut parts = Vec::with_capacity(blocks.count);
                for block in 0..blocks.count {
                    let bound = |b: usize| pattern.row_ptr[(b * blocks.rows).min(pattern.rows())];
                    let (start, end) = (bound(block), bound(block + 1));
                    let (part, after) = std::mem::take(&mut rest).split_at_mut(end - start);
                    rest = after;
                    parts.push((start, part));
                }
                runmat_cpu_execution::for_each_mut_indexed(&mut parts, |block, (start, part)| {
                    for entry in batches.iter().flat_map(|batch| &batch[block]) {
                        let row = pattern.row_ptr[entry.row]..pattern.row_ptr[entry.row + 1];
                        match pattern.col_idx[row.clone()].binary_search(&entry.column) {
                            Ok(at) => {
                                part[row.start + at - *start] +=
                                    c64::new(entry.real, entry.imaginary);
                            }
                            Err(_) => outside.store(true, Ordering::Relaxed),
                        }
                    }
                });
            }
        }
    }

    /// The matrix of `dimension` unknowns with `last` entries added, or `None` when an entry
    /// fell outside the kept pattern.
    pub fn finish(
        mut self,
        dimension: usize,
        last: Vec<ComplexEntry>,
    ) -> Result<Option<Operator>, FullWaveError> {
        if let Self::Kept { pattern, .. } = &self {
            if pattern.rows() != dimension {
                return Ok(None);
            }
        }
        let blocks = self.blocks();
        let mut sorted = vec![Vec::new(); blocks.count];
        for entry in last {
            sorted[blocks.of(entry.row)].push(entry);
        }
        self.add(blocks, vec![sorted]);
        match self {
            Self::Triplets(entries) => {
                let matrix = complex_operator(dimension, &entries)
                    .map_err(|error| FullWaveError::Solve(error.to_string()))?;
                let (_, _, row_ptr, col_idx, values) = matrix.into_parts();
                Ok(Some(Operator {
                    pattern: Arc::new(Pattern { row_ptr, col_idx }),
                    values,
                }))
            }
            Self::Kept {
                pattern,
                values,
                outside,
            } => Ok((!outside.into_inner()).then_some(Operator { pattern, values })),
        }
    }
}

/// Consecutive rows whose values one task owns.
#[derive(Clone, Copy)]
pub(super) struct RowBlocks {
    pub count: usize,
    rows: usize,
}

impl RowBlocks {
    pub fn of(self, row: usize) -> usize {
        row / self.rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(row: usize, column: usize, real: f64) -> ComplexEntry {
        ComplexEntry {
            row,
            column,
            real,
            imaginary: -0.1 * real,
        }
    }

    #[test]
    fn a_kept_pattern_gives_the_same_matrix_and_reports_entries_outside_it() {
        let n = 50;
        let entries: Vec<ComplexEntry> = (0..400)
            .map(|k| entry(k * 7 % n, k * 11 % n, 0.1 * k as f64 + 0.3))
            .collect();
        let build = |pattern: Option<&Arc<Pattern>>, entries: &[ComplexEntry]| {
            let mut sum = Accumulator::new(pattern);
            let blocks = sum.blocks();
            for part in entries.chunks(90) {
                let mut sorted = vec![Vec::new(); blocks.count];
                for e in part {
                    sorted[blocks.of(e.row)].push(*e);
                }
                sum.add(blocks, vec![sorted]);
            }
            sum.finish(n + 1, vec![entry(n, n, 2.0)]).unwrap()
        };
        let first = build(None, &entries).unwrap();
        runmat_cpu_execution::with_cpu_pool(3, || {
            let again = build(Some(&first.pattern), &entries).unwrap();
            assert_eq!(again.values, first.values);
            assert!(build(Some(&first.pattern), &[entry(0, 1, 1.0)]).is_none());
        })
        .unwrap();
    }
}
