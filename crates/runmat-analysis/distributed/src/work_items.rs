//! Independent work items spread across ranks: frequency sweeps, load cases, modal or
//! Monte Carlo batches, port excitations. Each rank solves a deterministic contiguous block
//! of items, packs each result as `f64` values, and every rank receives every result in
//! item order through one `allgather`. Packing is the caller's concern; this module knows
//! only item indices and buffers.
//!
//! A rank whose item fails still joins the gather, so no rank deadlocks. The failure
//! travels with its message and is reported on every rank with the failing item's index.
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

const SOLVED: f64 = 0.0;
const FAILED: f64 = 1.0;

/// Solve `count` independent items across the communicator's ranks and return all packed
/// results, in item order, on every rank. `solve` receives the global item index. The first
/// failed item fails the call; [`run_item_blocks`] keeps the others.
pub fn run_independent_items<C, E>(
    comm: &mut C,
    count: usize,
    mut solve: impl FnMut(usize) -> Result<Vec<f64>, E>,
) -> DistributedResult<Vec<Vec<f64>>>
where
    C: Communicator + ?Sized,
    E: std::fmt::Display,
{
    run_item_blocks(comm, count, |range| range.map(&mut solve).collect())?
        .into_iter()
        .enumerate()
        .map(|(item, result)| {
            result.map_err(|error| DistributedError::Kernel(format!("item {item}: {error}")))
        })
        .collect()
}

/// Solve `count` independent items across the communicator's ranks. `solve` receives the
/// block of global item indices this rank owns and returns one result per item, so a rank can
/// run its items side by side. Every rank receives every result in item order, and a failed
/// item carries its message.
pub fn run_item_blocks<C, E>(
    comm: &mut C,
    count: usize,
    solve: impl FnOnce(Range<usize>) -> Vec<Result<Vec<f64>, E>>,
) -> DistributedResult<Vec<Result<Vec<f64>, String>>>
where
    C: Communicator + ?Sized,
    E: std::fmt::Display,
{
    let range = work_item_range(count, comm.rank(), comm.size());
    let solved = solve(range.clone());
    // Layout per item: [index, status, length, values or message bytes...]
    let mut local = Vec::new();
    for (item, result) in range.zip(solved) {
        let (status, body) = match result {
            Ok(values) => (SOLVED, values),
            Err(error) => {
                let message = error.to_string();
                (FAILED, message.bytes().map(f64::from).collect())
            }
        };
        local.extend([item as f64, status, body.len() as f64]);
        local.extend(body);
    }
    let gathered = comm.allgather(&local)?;
    let mut results: Vec<Option<Result<Vec<f64>, String>>> = vec![None; count];
    for (rank, buffer) in gathered.iter().enumerate() {
        let truncated =
            || DistributedError::Communication(format!("truncated work item from rank {rank}"));
        let mut cursor = 0;
        while cursor < buffer.len() {
            let header = buffer.get(cursor..cursor + 3).ok_or_else(truncated)?;
            let (item, status, length) = (header[0] as usize, header[1], header[2] as usize);
            cursor += 3;
            let body = buffer.get(cursor..cursor + length).ok_or_else(truncated)?;
            cursor += length;
            let result = if status == FAILED {
                let bytes: Vec<u8> = body.iter().map(|&b| b as u8).collect();
                Err(String::from_utf8_lossy(&bytes).into_owned())
            } else {
                Ok(body.to_vec())
            };
            match results.get_mut(item) {
                Some(slot @ None) => *slot = Some(result),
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

    #[test]
    fn a_failed_item_keeps_the_others_on_every_rank() {
        let handles: Vec<_> = ThreadCommunicator::group(3)
            .into_iter()
            .map(|mut comm| {
                std::thread::spawn(move || {
                    run_item_blocks(&mut comm, 5, |range| {
                        range
                            .map(|item| match item {
                                3 => Err("no pivot at 3 Ω".to_string()),
                                _ => Ok(vec![item as f64]),
                            })
                            .collect()
                    })
                })
            })
            .collect();
        for handle in handles {
            let results = handle.join().unwrap().unwrap();
            for (item, result) in results.into_iter().enumerate() {
                match item {
                    3 => assert_eq!(result, Err("no pivot at 3 Ω".to_string())),
                    _ => assert_eq!(result, Ok(vec![item as f64])),
                }
            }
        }
    }
}
