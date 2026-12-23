//! Frequency sweeps.
//!
//! The first frequency runs alone on every core and leaves behind what the others reuse: the
//! sparsity pattern, the elimination orders, the preconditioner's blocks, and the memory one
//! frequency needs. The others then run side by side in lanes, each with its own share of the
//! cores. A factorization or an iteration gains less from each further core than the sweep
//! gains from a further lane, so `lanes` weighs the two within the memory budget.
//!
//! Every frequency is solved to the same certified residual as a single solve, and one that
//! fails leaves the others untouched.
use super::linear::Reuse;
use super::space::WaveSpace;
use super::{on_cpu_pool, solve_on_space};
use super::{FullWaveError, FullWaveProblem, FullWaveSolution, FullWaveSweepPoint, LinearMethod};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// One result per frequency, in input order.
pub type PerFrequency<T> = Vec<Result<T, FullWaveError>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SweepOptions {
    pub method: LinearMethod,
    /// Bytes this process may hold during the sweep. The default is the share of the
    /// machine's memory that a local run is admitted
    /// (`runmat_cpu_execution::machine_memory::admissible_memory_bytes`).
    pub memory_bytes: Option<u64>,
}

/// Share of a single solve that more cores do not shorten. On a patch antenna with 0.5
/// million unknowns one solve took 124 s on one core and 69, 39, 24 and 19 s on 2, 4, 8 and
/// 16, which fits 0.08 up to 8. It only decides how lanes and cores are weighed.
const SERIAL_SHARE: f64 = 0.08;

/// Cores of each lane for `points` equal solves, given what one of them holds and the memory
/// left for all. The split has the shortest estimated time: the lanes work through the points
/// in rounds, and a round on k cores takes s + (1 − s)/k of the time on one core.
fn lanes(points: usize, cores: usize, free_bytes: u64, point_bytes: u64) -> Vec<usize> {
    let fit = usize::try_from(free_bytes / point_bytes.max(1)).unwrap_or(usize::MAX);
    let most = points.min(cores).min(fit).max(1);
    let time = |count: usize| {
        let each = (cores / count) as f64;
        points.div_ceil(count) as f64 * (SERIAL_SHARE + (1.0 - SERIAL_SHARE) / each)
    };
    let count = (1..=most)
        .min_by(|&a, &b| time(a).total_cmp(&time(b)))
        .unwrap_or(1);
    (0..count)
        .map(|lane| cores / count + usize::from(lane < cores % count))
        .collect()
}

/// Solves frequencies of one problem and keeps what they share between calls.
pub struct FrequencySolver<'a> {
    problem: &'a FullWaveProblem,
    space: WaveSpace,
    options: SweepOptions,
    reuse: Reuse,
    /// Most bytes a solved frequency has held so far.
    point_bytes: u64,
}

impl<'a> FrequencySolver<'a> {
    pub fn new(problem: &'a FullWaveProblem, options: SweepOptions) -> Result<Self, FullWaveError> {
        Ok(Self {
            problem,
            space: WaveSpace::build(problem)?,
            options,
            reuse: Reuse::default(),
            point_bytes: 0,
        })
    }

    /// Bound of the bytes one frequency holds while it is solved, from the solves so far.
    pub fn point_bytes(&self) -> u64 {
        self.point_bytes
    }

    pub fn solve(&mut self, frequencies_hz: &[f64]) -> PerFrequency<FullWaveSolution> {
        self.solve_each(frequencies_hz, |solution| solution)
    }

    /// Solves every frequency and passes each solution through `finish` as soon as it is
    /// there, for callers that keep only part of it.
    pub fn solve_each<T: Send>(
        &mut self,
        frequencies_hz: &[f64],
        finish: impl Fn(FullWaveSolution) -> T + Sync,
    ) -> PerFrequency<T> {
        let solved = on_cpu_pool(|| Ok(self.solve_on_pool(frequencies_hz, &finish)));
        solved.unwrap_or_else(|error| {
            let failed = |_| Err(FullWaveError::Solve(error.to_string()));
            frequencies_hz.iter().map(failed).collect()
        })
    }

    fn solve_on_pool<T: Send>(
        &mut self,
        frequencies_hz: &[f64],
        finish: &(impl Fn(FullWaveSolution) -> T + Sync),
    ) -> PerFrequency<T> {
        // The lowest frequency goes first: single precision fails there first, so its blocks
        // need the most memory.
        let mut order: Vec<usize> = (0..frequencies_hz.len()).collect();
        order.sort_by(|&a, &b| frequencies_hz[a].total_cmp(&frequencies_hz[b]));
        let mut results: Vec<Option<Result<T, FullWaveError>>> =
            frequencies_hz.iter().map(|_| None).collect();
        let mut next = 0;
        while self.point_bytes == 0 && next < order.len() {
            let item = order[next];
            next += 1;
            results[item] = Some(self.point(frequencies_hz[item]).map(|(solution, bytes)| {
                self.point_bytes = bytes;
                finish(solution)
            }));
        }
        let rest = &order[next..];
        if !rest.is_empty() {
            let cores = runmat_cpu_execution::current_threads();
            let lanes = lanes(rest.len(), cores, self.free_bytes(), self.point_bytes);
            let taken = AtomicUsize::new(0);
            let slots = Mutex::new(&mut results);
            let largest = AtomicUsize::new(0);
            let work = || {
                while let Some(&item) = rest.get(taken.fetch_add(1, Ordering::Relaxed)) {
                    let result = self
                        .point(frequencies_hz[item])
                        .map(|(mut solution, bytes)| {
                            largest.fetch_max(bytes as usize, Ordering::Relaxed);
                            solution.diagnostics.lanes = lanes.len();
                            finish(solution)
                        });
                    if let Ok(mut slots) = slots.lock() {
                        slots[item] = Some(result);
                    }
                }
            };
            let failure = if lanes.len() == 1 {
                work();
                None
            } else {
                let context = crate::progress::capture_fea_progress_context();
                let usage = runmat_simulation_usage::UsageContext::capture();
                runmat_cpu_execution::with_lanes(&lanes, |_| {
                    let _context = crate::progress::replace_fea_progress_context(context.clone());
                    let _usage = usage
                        .as_ref()
                        .map(runmat_simulation_usage::UsageContext::enter);
                    work();
                })
                .err()
            };
            self.point_bytes = self.point_bytes.max(largest.into_inner() as u64);
            if let Some(error) = failure {
                let message = format!("CPU lanes unavailable: {error}");
                for &item in rest {
                    results[item].get_or_insert_with(|| Err(FullWaveError::Solve(message.clone())));
                }
            }
        }
        results
            .into_iter()
            .map(|result| {
                result.unwrap_or_else(|| Err(FullWaveError::Solve("the solve stopped".into())))
            })
            .collect()
    }

    fn point(&self, frequency_hz: f64) -> Result<(FullWaveSolution, u64), FullWaveError> {
        let method = self.options.method;
        solve_on_space(self.problem, &self.space, frequency_hz, method, &self.reuse)
    }

    /// The budget less what the process holds between solves. Zero, which gives one lane,
    /// when the machine's memory cannot be read.
    #[cfg(not(target_arch = "wasm32"))]
    fn free_bytes(&self) -> u64 {
        use runmat_cpu_execution::machine_memory::{
            admissible_memory_bytes, process_footprint_bytes,
        };
        let budget = self.options.memory_bytes;
        let budget = budget.or_else(|| admissible_memory_bytes().ok());
        budget
            .unwrap_or(0)
            .saturating_sub(process_footprint_bytes().unwrap_or(0))
    }

    /// The browser build has one thread and so one lane, whatever the memory.
    #[cfg(target_arch = "wasm32")]
    fn free_bytes(&self) -> u64 {
        0
    }

    #[cfg(test)]
    pub(super) fn reuse(&self) -> &Reuse {
        &self.reuse
    }
}

/// Solve a list of frequencies on this machine. The outer error means that the problem
/// itself is invalid.
pub fn sweep(
    problem: &FullWaveProblem,
    frequencies_hz: &[f64],
    options: SweepOptions,
) -> Result<PerFrequency<FullWaveSolution>, FullWaveError> {
    Ok(FrequencySolver::new(problem, options)?.solve(frequencies_hz))
}

/// Distributed sweep: every frequency is an independent item of
/// `runmat_analysis_distributed::run_item_blocks`. Each rank runs its block like a local
/// sweep, within `options` for its own machine, and receives the summaries of all points in
/// input order. Field coefficients stay on the rank that solved them. The outer error means
/// that the ranks lost contact or the problem is invalid.
pub fn sweep_on_communicator<C: runmat_analysis_distributed::Communicator + ?Sized>(
    problem: &FullWaveProblem,
    frequencies_hz: &[f64],
    options: SweepOptions,
    comm: &mut C,
) -> Result<PerFrequency<FullWaveSweepPoint>, FullWaveError> {
    let ranks = comm.size();
    let mut solver = FrequencySolver::new(problem, options)?;
    let packed =
        runmat_analysis_distributed::run_item_blocks(comm, frequencies_hz.len(), |block| {
            solver.solve_each(&frequencies_hz[block], |solution| {
                let mut point = solution.summary();
                point.diagnostics.ranks = ranks;
                point.pack()
            })
        })
        .map_err(|error| FullWaveError::Solve(error.to_string()))?;
    Ok(packed
        .into_iter()
        .map(|values| {
            let values = values.map_err(FullWaveError::Solve)?;
            FullWaveSweepPoint::unpack(problem, &values)
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;

    #[test]
    fn the_split_uses_every_core_within_the_memory() {
        for (points, cores) in [(20, 32), (3, 32), (100, 7), (1, 16), (5, 1)] {
            for free in [0, 10 * GB, 35 * GB, 4000 * GB] {
                let split = lanes(points, cores, free, 10 * GB);
                assert_eq!(split.iter().sum::<usize>(), cores);
                assert!(split.iter().all(|&n| n > 0) && split.len() <= points);
                assert!(split.len() == 1 || split.len() as u64 * 10 * GB <= free);
            }
        }
        // Memory for three of them: three lanes, not a fixed count.
        assert_eq!(lanes(20, 32, 35 * GB, 10 * GB), vec![11, 11, 10]);
        assert_eq!(lanes(20, 32, 9 * GB, 10 * GB), vec![32]);
        // Ten lanes finish twenty points in two rounds; eleven to nineteen need two as well.
        assert_eq!(lanes(20, 32, 4000 * GB, 10 * GB).len() % 10, 0);
    }
}
