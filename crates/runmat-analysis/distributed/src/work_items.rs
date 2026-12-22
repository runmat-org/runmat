//! Independent work items spread across ranks: frequency sweeps, load cases, modal or
//! Monte Carlo batches, port excitations. Each rank solves a deterministic contiguous block
//! of items, packs each result as `f64` values, and every rank receives every result in
//! item order through one `allgather`. Packing is the caller's concern; this module knows
//! only item indices and buffers.
//!
//! A rank whose item fails still joins the gather, so no rank deadlocks. The failure
//! travels as a marker and is reported on every rank with the failing item's index.
use crate::{Communicator, DistributedError, DistributedResult};
use std::ops::Range;

/// Items `[start, end)` owned by `rank` when `count` items are split over `size` ranks.
/// The first `count % size` ranks take one extra item, so blocks differ by at most one.
pub fn work_item_range(count: usize, rank: usize, size: usize) -> Range<usize> {
    let size = size.max(1);
    let base = count / size;
    let extra = count % size;
    let start = rank * base + rank.min(extra);
    let length = base + usize::from(rank < extra);
    start.min(count)..(start + length).min(count)
}

const FAILED: f64 = -1.0;

/// Solve `count` independent items across the communicator's ranks and return all packed
/// results, in item order, on every rank. `solve` receives the global item index.
pub fn run_independent_items<C, E>(
    comm: &mut C,
    count: usize,
    mut solve: impl FnMut(usize) -> Result<Vec<f64>, E>,
) -> DistributedResult<Vec<Vec<f64>>>
where
    C: Communicator + ?Sized,
    E: std::fmt::Display,
{
    let range = work_item_range(count, comm.rank(), comm.size());
    // Layout per item: [index, length or FAILED, values...]
    let mut local = Vec::new();
    let mut first_error = None;
    for item in range {
        local.push(item as f64);
        match solve(item) {
            Ok(values) => {
                local.push(values.len() as f64);
                local.extend(values);
            }
            Err(error) => {
                local.push(FAILED);
                first_error.get_or_insert_with(|| format!("item {item}: {error}"));
            }
        }
    }
    let gathered = comm.allgather(&local)?;
    if let Some(error) = first_error {
        return Err(DistributedError::Kernel(error));
    }
    let mut results: Vec<Option<Vec<f64>>> = vec![None; count];
    for (rank, buffer) in gathered.iter().enumerate() {
        let mut cursor = 0;
        while cursor < buffer.len() {
            let header = buffer.get(cursor..cursor + 2).ok_or_else(|| {
                DistributedError::Communication(format!("truncated work item from rank {rank}"))
            })?;
            let (item, length) = (header[0] as usize, header[1]);
            cursor += 2;
            if length == FAILED {
                return Err(DistributedError::Kernel(format!(
                    "item {item} failed on rank {rank}"
                )));
            }
            let length = length as usize;
            let values = buffer.get(cursor..cursor + length).ok_or_else(|| {
                DistributedError::Communication(format!("truncated item {item} from rank {rank}"))
            })?;
            cursor += length;
            match results.get_mut(item) {
                Some(slot @ None) => *slot = Some(values.to_vec()),
                _ => {
                    return Err(DistributedError::Communication(format!(
                        "rank {rank} returned unexpected or duplicate item {item}"
                    )))
                }
            }
        }
    }
    results
        .into_iter()
        .enumerate()
        .map(|(item, result)| {
            result.ok_or_else(|| {
                DistributedError::Communication(format!("no rank returned item {item}"))
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ThreadCommunicator;

    #[test]
    fn ranges_cover_every_item_once() {
        for count in 0..23 {
            for size in 1..7 {
                let covered: Vec<usize> = (0..size)
                    .flat_map(|rank| work_item_range(count, rank, size))
                    .collect();
                assert_eq!(covered, (0..count).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn results_arrive_in_item_order_on_every_rank() {
        let solve = |item: usize| Ok::<_, String>(vec![item as f64; item % 3 + 1]);
        let expected: Vec<Vec<f64>> = (0..7).map(|item| solve(item).unwrap()).collect();
        let handles: Vec<_> = ThreadCommunicator::group(3)
            .into_iter()
            .map(|mut comm| std::thread::spawn(move || run_independent_items(&mut comm, 7, solve)))
            .collect();
        for handle in handles {
            assert_eq!(handle.join().unwrap().unwrap(), expected);
        }
    }

    #[test]
    fn a_failed_item_fails_every_rank_without_deadlock() {
        let handles: Vec<_> = ThreadCommunicator::group(2)
            .into_iter()
            .map(|mut comm| {
                std::thread::spawn(move || {
                    run_independent_items(&mut comm, 4, |item| {
                        if item == 3 {
                            Err("singular".to_string())
                        } else {
                            Ok(vec![1.0])
                        }
                    })
                })
            })
            .collect();
        for handle in handles {
            assert!(handle.join().unwrap().is_err());
        }
    }
}
