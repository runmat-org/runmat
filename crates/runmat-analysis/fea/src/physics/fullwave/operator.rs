//! The assembled matrix of one frequency. The first frequency builds its sparsity pattern
//! from triplets; later ones add their entries straight into that pattern, which saves the
//! sort and the triplets, several times the memory of the matrix.
use super::{c64, FullWaveError};
use crate::solve::sparse_direct::ComplexEntry;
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
pub(super) struct Accumulator {
    blocks: RowBlocks,
    entries: Entries,
}

enum Entries {
    /// By row block.
    Triplets(Vec<Vec<ComplexEntry>>),
    Kept {
        pattern: Arc<Pattern>,
        values: Vec<c64>,
        /// An entry had no place in the pattern.
        outside: AtomicBool,
    },
}

impl Accumulator {
    /// For a matrix of `rows` rows, to which `finish` may add a few more.
    pub fn new(rows: usize, pattern: Option<&Arc<Pattern>>) -> Self {
        let threads = runmat_cpu_execution::current_threads();
        let count = if threads == 1 { 1 } else { 4 * threads };
        Self {
            blocks: RowBlocks {
                count,
                rows: rows.div_ceil(count).max(1),
            },
            entries: match pattern {
                None => Entries::Triplets(vec![Vec::new(); count]),
                Some(pattern) => Entries::Kept {
                    pattern: pattern.clone(),
                    values: vec![c64::new(0.0, 0.0); pattern.col_idx.len()],
                    outside: AtomicBool::new(false),
                },
            },
        }
    }

    /// The row blocks that `add` expects entries to be sorted into.
    pub fn blocks(&self) -> RowBlocks {
        self.blocks
    }

    /// Adds batches of entries sorted into `blocks`, in batch order.
    pub fn add(&mut self, batches: &[Vec<Vec<ComplexEntry>>]) {
        match &mut self.entries {
            Entries::Triplets(kept) => {
                runmat_cpu_execution::for_each_mut_indexed(kept, |block, kept| {
                    kept.reserve(batches.iter().map(|batch| batch[block].len()).sum());
                    for batch in batches {
                        kept.extend_from_slice(&batch[block]);
                    }
                });
            }
            Entries::Kept {
                pattern,
                values,
                outside,
            } => {
                let mut rest = &mut values[..];
                let mut parts = Vec::with_capacity(self.blocks.count);
                for block in 0..self.blocks.count {
                    let rows = self.blocks.range(block, pattern.rows());
                    let (start, end) = (pattern.row_ptr[rows.start], pattern.row_ptr[rows.end]);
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
        last: &[ComplexEntry],
    ) -> Result<Option<Operator>, FullWaveError> {
        if let Entries::Kept { pattern, .. } = &self.entries {
            if pattern.rows() != dimension {
                return Ok(None);
            }
        }
        if last.iter().any(|e| e.row.max(e.column) >= dimension) {
            return Err(FullWaveError::Solve("matrix entry out of range".into()));
        }
        let mut sorted = vec![Vec::new(); self.blocks.count];
        for entry in last {
            sorted[self.blocks.of(entry.row)].push(*entry);
        }
        self.add(&[sorted]);
        let operator = match self.entries {
            Entries::Triplets(entries) => Some(compress(dimension, self.blocks, entries)),
            Entries::Kept {
                pattern,
                values,
                outside,
            } => (!outside.into_inner()).then_some(Operator { pattern, values }),
        };
        match operator {
            Some(operator) if operator.values.iter().any(|v| !v.is_finite()) => {
                Err(FullWaveError::Solve("non-finite matrix entry".into()))
            }
            operator => Ok(operator),
        }
    }
}

/// Rows of one block in compressed form.
#[derive(Default)]
struct BlockRows {
    entries: Vec<ComplexEntry>,
    lengths: Vec<usize>,
    columns: Vec<usize>,
    values: Vec<c64>,
}

fn compress(dimension: usize, blocks: RowBlocks, entries: Vec<Vec<ComplexEntry>>) -> Operator {
    let mut parts: Vec<BlockRows> = entries
        .into_iter()
        .map(|entries| BlockRows {
            entries,
            ..BlockRows::default()
        })
        .collect();
    runmat_cpu_execution::for_each_mut_indexed(&mut parts, |block, part| {
        let rows = blocks.range(block, dimension);
        let entries = std::mem::take(&mut part.entries);
        let mut start = vec![0; rows.len() + 1];
        for entry in &entries {
            start[entry.row - rows.start + 1] += 1;
        }
        for row in 0..rows.len() {
            start[row + 1] += start[row];
        }
        let mut next = start.clone();
        let mut sorted = vec![(0, c64::new(0.0, 0.0)); entries.len()];
        for entry in &entries {
            let at = &mut next[entry.row - rows.start];
            sorted[*at] = (entry.column, c64::new(entry.real, entry.imaginary));
            *at += 1;
        }
        drop(entries);
        for row in start.windows(2) {
            let row = &mut sorted[row[0]..row[1]];
            // Stable, so that equal positions keep the order they were added in.
            row.sort_by_key(|(column, _)| *column);
            let before = part.columns.len();
            for &(column, value) in row.iter() {
                if part.columns.len() > before && part.columns.last() == Some(&column) {
                    if let Some(last) = part.values.last_mut() {
                        *last += value;
                    }
                } else {
                    part.columns.push(column);
                    part.values.push(value);
                }
            }
            part.lengths.push(part.columns.len() - before);
        }
    });
    let stored = parts.iter().map(|part| part.columns.len()).sum();
    let mut row_ptr = Vec::with_capacity(dimension + 1);
    let mut col_idx = Vec::with_capacity(stored);
    let mut values = Vec::with_capacity(stored);
    let mut end = 0;
    row_ptr.push(end);
    for part in parts {
        row_ptr.extend(part.lengths.iter().map(|length| {
            end += length;
            end
        }));
        col_idx.extend_from_slice(&part.columns);
        values.extend_from_slice(&part.values);
    }
    Operator {
        pattern: Arc::new(Pattern { row_ptr, col_idx }),
        values,
    }
}

/// Consecutive rows that one task owns. The last block also takes any rows beyond.
#[derive(Clone, Copy)]
pub(super) struct RowBlocks {
    pub count: usize,
    rows: usize,
}

impl RowBlocks {
    pub fn of(self, row: usize) -> usize {
        (row / self.rows).min(self.count - 1)
    }

    fn range(self, block: usize, dimension: usize) -> std::ops::Range<usize> {
        let start = (block * self.rows).min(dimension);
        if block + 1 == self.count {
            start..dimension
        } else {
            start..((block + 1) * self.rows).min(dimension)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solve::sparse_direct::complex_operator;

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
        let last = entry(n, n, 2.0);
        let build = |pattern: Option<&Arc<Pattern>>, entries: &[ComplexEntry]| {
            let mut sum = Accumulator::new(n, pattern);
            let blocks = sum.blocks();
            for part in entries.chunks(90) {
                let mut sorted = vec![Vec::new(); blocks.count];
                for e in part {
                    sorted[blocks.of(e.row)].push(*e);
                }
                sum.add(&[sorted]);
            }
            sum.finish(n + 1, &[last]).unwrap()
        };
        let all: Vec<ComplexEntry> = entries.iter().copied().chain([last]).collect();
        let reference = complex_operator(n + 1, &all).unwrap();
        for threads in [1, 3] {
            runmat_cpu_execution::with_cpu_pool(threads, || {
                let first = build(None, &entries).unwrap();
                assert_eq!(first.values, reference.as_ref().values());
                assert_eq!(first.pattern.row_ptr, reference.as_ref().row_ptr());
                assert_eq!(first.pattern.col_idx, reference.as_ref().col_idx());
                let again = build(Some(&first.pattern), &entries).unwrap();
                assert_eq!(again.values, first.values);
                assert!(build(Some(&first.pattern), &[entry(0, 1, 1.0)]).is_none());
                let mut sum = Accumulator::new(n, None);
                let mut batch = vec![Vec::new(); sum.blocks().count];
                batch[0].push(entry(0, 0, f64::NAN));
                sum.add(&[batch]);
                assert!(sum.finish(n, &[]).is_err());
            })
            .unwrap();
        }
    }
}
